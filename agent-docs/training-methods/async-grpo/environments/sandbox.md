# Code Execution Sandboxes

`SandboxExecutor` (`halo/environments/sandbox/`) runs a complete untrusted program in Python, bash, C or C++ against stdin in a subprocess. It backs:

- code-contests grading and its scratchpad test tool;
- the `swe` environment's `run_code`, `run_bash_command` and file tools;
- checker verification in `scripts/environments/preparation/prepare_code_dataset.py`.

`calculate` runs in the in-process restricted REPL (`inprocess.py`), which has restricted builtins but no imports and no OS isolation. So does a standalone `python` or `python_repl` tool with no `sandbox=` executor while `HALO_SANDBOX_REPL` is off. A call that exceeds its timeout returns the timeout error, and its program stops at its next loop iteration or function call, whatever its `try` blocks catch. A C call in flight runs to completion first, holding the GIL, so the reply waits for that too. Size guards bound big-int arithmetic, sequence repetition and `range`, but a builtin that drains a list the same call grows (`x = [1]; any(map(x.append, x))`) is unbounded and runs until memory is exhausted. `HALO_SANDBOX_REPL=1` runs the `python` tool in a subprocess that its timeout kills.

If the code prints nothing, the in-process `python` tool returns the value of the last line when that is an expression (`total`) or sets a variable (`x = 5`). Any other last line, or a value of `None`, gives `Code executed successfully (no output)`. In a subprocess the tool returns only what was printed.

## Choosing a backend

| Backend | Isolation | Languages | Needs |
|---|---|---|---|
| `local` (default) | rlimits, throwaway working dir, stripped child env, own process group; no namespaces | python, bash, cpp, c | `pidfd_open` (Linux 5.3+, checked at construction); `gcc` / `g++` for C/C++ |
| `bubblewrap` | `local` inside a `bwrap` jail: own user, mount, PID, IPC, UTS and cgroup namespaces and, without `allow_network`, network; read-only system, only the working dir writable, no capabilities, no keyring calls, jail root a subordinate uid | python, bash, cpp, c | What `local` needs, plus root, `bwrap`, util-linux `unshare`, `uidmap` and namespace rights ([Bubblewrap setup](#bubblewrap-setup)) |
| `remote` | In the service, behind a SandboxFusion-compatible `/run_code` endpoint | Whatever it exposes | Network to it |
| `modal` | In a [Modal Sandbox](https://modal.com/docs/guide/sandbox) (gVisor, network blocked) under `local`'s rlimits, each session as its own user | python, bash, cpp, c (default image) | The `modal` extra (`pip install 'halo[modal]'`) and Modal credentials ([Modal](#modal)) |
| `baseten` | A Baseten Sandboxes microVM per session, created on first use and deleted on close, under `local`'s rlimits | python, bash, plus cpp and c when the image has `gcc` / `g++` | `BASETEN_API_KEY`, network to `api.baseten.co` ([Baseten Sandboxes](#baseten-sandboxes)) |
| `daytona` | A Daytona sandbox per session (network blocked by default), created on first use and deleted on close, under `local`'s rlimits | python, bash, plus cpp and c when the snapshot has `gcc` / `g++` | `DAYTONA_API_KEY`, network to `app.daytona.io` ([Daytona Sandboxes](#daytona-sandboxes)) |

Coding environments select it in `environment_kwargs`:

```yaml
environment_kwargs:
  sandbox_backend: remote                 # local (default) | bubblewrap | remote | modal | baseten | daytona
  sandbox_url: http://sandbox-host:8080   # remote only
  # sandbox_options: {cpu: 8, memory_mb: 16384}   # the backend's constructor arguments
```

The resolution order is the explicit argument, then `HALO_SANDBOX_BACKEND` / `HALO_SANDBOX_URL`, then `local` (`build_sandbox()` in `factory.py`). `remote` raises without a URL, and a URL raises with any other backend.

### Confinement

A confined program cannot write the host filesystem or reach the network, but can read what the backend exposes (`bubblewrap`'s read-only system paths and `extra_ro_binds`).

- `remote` and `modal` confine, `bubblewrap` confines unless `allow_network` is set, and `daytona` confines unless `network_block_all: false` is set. `local` and `baseten` do not (`SandboxExecutor.isolated`).
- On `local` the program can rewrite what grades it, fetch a solution, and read the trainer's `--env-file` secrets from `/proc/<pid>/environ`.
- `swe` and `code_contests` log a warning when built on an executor that does not confine.

Use `bubblewrap` without network, `remote`, `modal`, or `daytona` with `network_block_all` on, to run RL on untrusted code or whenever the trainer's environment has secrets.

Only `bubblewrap` can surface a compile error under code contests' `verdict_detail: outcome` (`COMPILES_WITHOUT_TEST_INPUT`), because its build happens before any test and its program cannot force a rebuild ([Grading rules](tasks/code-contests/grading.md#grading-rules)).

### Bubblewrap setup

The training image ships the `bwrap` binary, util-linux `unshare`, `uidmap`'s `newuidmap` / `newgidmap` and a subordinate id range for root in `/etc/subuid` and `/etc/subgid`; a custom image must add them.

The container needs permission to create namespaces, which Docker's default seccomp profile denies, so run it `--privileged` or with the narrower set below. Either way, mount a clean proc beside the container's own before the trainer starts. The kernel only grants the jail a fresh `/proc` while a proc mount in the container is fully visible, which the container's own is not. Docker masks parts of it under the narrower set, and in a GPU container the NVIDIA runtime mounts over parts of `/proc/driver/nvidia` under both.

```bash
docker run --gpus all --init --cap-add SYS_ADMIN --security-opt seccomp=unconfined \
    --security-opt apparmor=unconfined ... halo:blackwell \
    bash -lc "mkdir -p /run/fullproc && mount -t proc proc /run/fullproc && exec torchrun ..."
```

- Without the clean mount the jail fails with `Can't mount proc on /newroot/proc`. Without `SYS_ADMIN` it fails with `loopback: Failed RTM_NEWADDR`.
- The constructor probes once, so a blocked jail fails at construction.
- On several nodes, every container that hosts environment actors needs the same setup.

### Inside the jail

- The jail's root is root's first subordinate uid, so the trainer must run as root. A [batch jail](#batch-jails) also maps the next one, so root's range in `/etc/subuid` and `/etc/subgid` must have at least two ids.
- The program owns its working directory, which is mounted at `/sandbox`, and no other
  host file. In a [batch jail](#batch-jails) the init owns that directory.
- `RLIMIT_NPROC` binds per run on Linux 5.14+; an older kernel counts every jail against one uid.
- Every directory above a bound path, `TMPDIR` included, must be searchable by other users, as `/tmp` is.
- Keep `--init`, so the container's PID 1 reaps the processes of an actor that dies mid-run.
- A program that exits with code `128 + n` is reported as killed by signal `n`.
- The host process is a child subreaper while a jailed run is in flight, and for the whole life of a [batch jail](#batch-jails), including while its iterator is suspended between tests. An orphan of anything else it started meanwhile is reparented to it, and only a jail's init is reaped.
- The seccomp filter bwrap applies makes `add_key`, `request_key` and `keyctl` fail with `ENOSYS` under every ABI the kernel runs (x86_64, x32 and i386; aarch64 and arm), since every jail inherits this process's session keyring, which a key call would reach whatever its uid. Construction raises on a machine without a syscall table, which is any other than x86_64 and aarch64.

### Batch jails

A `bubblewrap` session's `run_batch` runs every stdin in one jail (`BubblewrapSession`), so a code-contests grade costs one jail, plus one for a compiled build, instead of one per test. Jail setup serializes host-wide ([Concurrency and sizing](#concurrency-and-sizing)), so with a jail per test, a grade's latency grows with the number of other grades running on the host.

The jail's init, its PID 1, is `jail_supervisor.py`. It uses only the standard library (with `limits.py` inlined beside it), and the jail's interpreter runs it as the jail's root with `CAP_SETUID` and `CAP_SETGID` as its only capabilities. For each run it:

- runs the program as the jail's uid and gid 1 (the host's next subordinate ids), which holds no capability, in a session of its own;
- applies the run's rlimits (`apply_limits`, the values the `ulimit` shell sets on a one-shot run) and starts its time limit at the exec;
- SIGKILLs and reaps every process of that uid once the program exits or times out;
- removes the System V IPC objects and POSIX message queues left in the jail's IPC namespace.

Before each run, the host empties `/sandbox`, `/tmp` and `/dev/shm`, three host directories under `TMPDIR`, and copies the session's working directory into `/sandbox` as the program's. It then sets back the access and modification times of the three directories, but their change time still records the reset. The directories are owned by the init and are sticky and world-writable, so the program can add entries to them but not change their mode, ACLs or extended attributes. `/` and `/dev` are read-only. Each run gets fresh stdin, stdout and stderr files, which are passed to the init over a socket.

- Running as another uid, the program cannot signal, `prlimit`, reprioritize or trace the init, nor open its descriptors or memory.
- If the init cannot clean up after a run (a process is still alive 5 s after the kill, or there is an object it cannot remove), the jail is ended and the next run opens another. A program that is itself still alive at that point, such as one in uninterruptible sleep, is reported as a time limit.
- If the host loses a batch jail, the current test and the session's remaining tests each run in a jail of their own, as the default `run_batch` runs them, so a failing batch path costs no verdict. The host loses a jail when the init dies, the program cannot be exec'd, a jail directory cannot be emptied between runs, or an answer is still missing 35 s past the time limit. A fault writing or building the source is the test's infra error, as on a one-shot run.
- The init re-arms its parent-death signal (set by `--die-with-parent`) after each change of its effective uid, which clears it, and exits if that fails. It also exits when the host closes its socket, at the latest after the run in progress.
- Construction probes a batch jail and raises if it cannot run, because the init needs bwrap's `--as-pid-1`, `--mqueue` and `--remount-ro`, and the kernel's System V IPC calls.

A program in a batch run sees the same things as one in a one-shot run (environment, rlimits, the program's own files, exit and signal statuses, the time limit), except:

- it runs as the jail's uid and gid 1, not 0, and its working directory belongs to the init, so `chmod` or `utime` on `/sandbox` itself fails with `EPERM`;
- `/tmp` and `/dev/shm` are host directories under `TMPDIR`, not tmpfs;
- its inheritable capability set holds `CAP_SETUID` and `CAP_SETGID`, which grant nothing under `no_new_privs`.

A jail's tests share some state that a jail per test would not, and a program can use this to pass a little information from one of its tests to the next:

- the network namespace: a loopback connection's `TIME_WAIT` entry outlives its test and shows in `/proc/net/tcp`;
- the PID and System V id counters, which a test can advance;
- the init: its start time in `/proc/1/stat` gives the jail's age, the sum of the earlier tests' durations, and its context switches in `/proc/1/status` count them;
- the change times of `/sandbox`, `/tmp` and `/dev/shm`, which record when the host reset them.

### Modal

One flag sends every code execution of an async-GRPO run to Modal:

```bash
pip install 'halo[modal]'
export MODAL_TOKEN_ID=ak-...  MODAL_TOKEN_SECRET=as-...   # or ~/.modal.toml (modal token new)
halo launch grpo/environmental <config> --nproc 4 --halo-rollout-backend modal
```

The flag works on `halo launch` and `halo run`. It sets `HALO_SANDBOX_BACKEND=modal` and `HALO_SANDBOX_REPL=1`, so code-contests grading and its test tool, the `swe` tools and the Python REPL tools all run in Modal. An explicit `sandbox_backend` in `environment_kwargs` takes precedence over the flag, so remove it, or set it to `modal`, before running untrusted code.

On a shared Ray cluster (`ray_address`), the two variables are sent to the actors with the job. Modal's credentials are not, so they need to be on every node of the cluster.

**Credentials in Docker**

Modal reads `MODAL_TOKEN_ID` and `MODAL_TOKEN_SECRET`, falling back to `~/.modal.toml` when one of them is not set. A container can get them in one of two ways:

- Set both variables in `.env`, which the standard launch passes with `--env-file`.
- Mount the file at the container user's home: `-v ~/.modal.toml:/root/.modal.toml:ro`. The standard launch and the `make` targets do not mount it.

A variable set to an empty value (`MODAL_TOKEN_ID=` in `.env`) takes precedence over the file, and authentication fails. Leave the two lines commented out, as in `.env.example`, to use the file.

**How it runs**

- Each executor (one per environment actor) keeps one sandbox, created on first use.
- A session is a directory in that sandbox. `run()` is a throwaway session.
- Each call is one remote exec and takes about 90 ms warm. The first call also starts the sandbox, which takes about 0.6
  s once the image is built.
- At most `max_concurrency` runs execute at once. The rest wait, and their time limit starts only when they run.
- The limits and verdicts are the same as `local`'s. The program's clock starts inside the sandbox, so network latency
  is not charged to the program.

**What a program cannot do**

Each session runs as its own user in a directory only that user can enter.

- It cannot read or change another session's files.
- It cannot signal another session's programs or the process that supervises it.
- It cannot leave a process behind: every process of its user is killed when the run ends.
- It cannot make the backend write or read through a link, directory or FIFO it put in a file's place. The next run reports a runtime error (`working directory tampered`), a file write raises `ValueError`, and a read returns `None`.
- It cannot leave a file, a replaced build or an extended attribute in its working directory for the next test of a batch, because the reset removes it ([Using it from Python](#using-it-from-python)).

World-writable directories of the image, such as `/tmp`, stay shared between sessions. The image must run as root.

**When something fails**

| What happened | What the caller sees |
|---|---|
| Modal ended the sandbox (5 minutes idle, or its lifetime) before the call | Nothing: a new sandbox takes the call |
| The sandbox cannot be created | `error` |
| The connection drops after the program may have started | `error`; the call is not sent again |
| The call passes its deadline (run timeout + 30 s, plus the compile timeout for a compiled language) | `error` |

A new sandbox starts with none of the open sessions' directories. A session that wrote a file with `write_file` raises `SandboxInfraError` on every later call, so an episode that depended on its files is voided and not graded. Any other session continues with an empty directory and rebuilds what it had compiled. Files a program created or changed while it ran are not tracked, so a session that holds only such files continues without them, and its next call returns an ordinary result. An environment whose programs edit files the episode depends on must put at least one of them there with `write_file`.

**Cleanup**

`close()` and an `atexit` hook terminate the sandbox. If the process is killed, Modal's idle timeout removes it after 5 minutes.

**Options** (`sandbox_options`)

| Option | Default | Meaning |
|---|---|---|
| `app_name` | `halo-sandbox` | The Modal app that owns the sandbox |
| `image` | Debian slim, Python 3.12, `gcc`, `g++` | A registry tag or a `modal.Image` with `python3` |
| `cpu` / `memory_mb` | 4 / 8192 | What the sandbox reserves |
| `max_concurrency` | `int(cpu)`, at least 1 | Runs executing at once; `memory_mb` must hold that many at the larger memory limit |
| `sandbox_timeout` | 86400 s | Sandbox lifetime (Modal's maximum); runs in flight when it ends are `error` |
| `memory_limit_mb`, `compile_timeout`, `compile_memory_limit_mb` | `local`'s | [Limits](#limits) |

The code is in `halo/environments/sandbox/modal_sandbox.py`. Inside the sandbox it runs `halo/environments/sandbox/program_runner.py`, which uses the same working-directory code as `local` (`halo/environments/sandbox/workspace.py`).

### Baseten Sandboxes

One flag sends code-contests grading, its test tool and the `swe` tools to Baseten:

```bash
BASETEN_API_KEY=... halo launch grpo/environmental <config>.yaml -n 4 --halo-rollout-backend baseten
```

The flag works on `halo launch` and `halo run` and sets `HALO_SANDBOX_BACKEND=baseten`. An explicit `sandbox_backend` in `environment_kwargs` takes precedence.

- The only credential you need is `BASETEN_API_KEY`, a personal or full-access team key. If it is missing or contains a line break, construction raises.
- `HALO_SANDBOX_URL` must not be set, because it is reserved for the `remote` backend.
- On a shared Ray cluster (`ray_address`) the backend selection travels to the actors with the job, but the key does not, so put it on every cluster node.

**How it runs**

- Each session gets its own microVM, created on first use and deleted on close, so concurrent episodes never share
  one.
- A sandbox is created under a name the backend chooses, so a create that is retried returns the same sandbox. A create that fails or is not `DEPLOYED` is deleted by that name.
- `run()` is a throwaway session: it creates and deletes a sandbox per call.
- The first call to a sandbox is answered about 4 s after the session's first use, and each later call adds about 0.3 s to the program's own time.
- The limits and verdicts are the same as `local`'s. The program's clock starts inside the sandbox, so network latency
  is not charged to the program.
- The Python REPL tools (`native_coding`, `native_math`, `native_combined`, ReAct `python`, and `qa_search`'s `python` under `include_python_tools`) do not run on Baseten by default, since each of their calls would create a sandbox, so the flag does not set `HALO_SANDBOX_REPL`. They run in the environment's process on the training host unless you set `HALO_SANDBOX_REPL=1`, which runs them on Baseten.
- The API key is only used to mint a 2-hour sandbox access token, which is renewed after 90 minutes. The sandbox calls use the token, and the key is never logged.

**Sandbox limit**

Baseten runs at most 10 sandboxes per organization. `max_concurrency` (default and maximum 10) caps the live sandboxes per process. A session past the cap waits for a slot, and after `slot_timeout` (default 600 s) its call is an `error` naming the cap. Across Ray actors, keep the sum of `max_concurrency` at or below 10.

**What a program cannot do**

The program runs as a different user from the process that supervises it, so it cannot signal that process or replace its files. As on [Modal](#modal), it cannot leave a process behind, or leave anything in its working directory for the next test in the batch. It also cannot make the backend write or read through a link, directory or FIFO it put in a file's place.

**Images**

`image` names an image Baseten holds: a built-in one (`baseten/<name>:latest`) or one stored in your team (`sandbox/<name>:<tag>`). It must run as root and have `python3`.

- The default, `baseten/base-image:latest`, is Alpine with Python 3.12 and no compiler, so it runs python and bash. A built-in image has no tag but `latest`, which moves.
- For C and C++, or for an image that stays the same across runs, import a registry image once and name the tag Baseten gave it:

    ```bash
    api=https://api.baseten.co/v1
    token=$(curl -s -X POST $api/token -H "Authorization: Bearer $BASETEN_API_KEY" \
        -H 'Content-Type: application/json' -d '{"scopes": ["sandboxes"]}' | python3 -c 'import json, sys; print(json.load(sys.stdin)["token"])')
    curl -s -X POST $api/sandboxes/images -H "Authorization: Bearer $token" \
        -H 'Content-Type: application/json' -d '{"name": "halo-cpp", "image": "docker.io/library/python:3.12"}'
    curl -s $api/sandboxes/images/halo-cpp -H "Authorization: Bearer $token"       # repeat until "status": "BUILT"
    curl -s $api/sandboxes/images/halo-cpp/tags -H "Authorization: Bearer $token"  # the tag to pin
    ```

    Then set `image: sandbox/halo-cpp:<tag>` in `sandbox_options`. Baseten's own `baseten` CLI makes the same calls (`baseten sandbox image push`, `list-tags`), but the Halo images do not ship it.
- Passing a registry reference (`docker.io/...`) as `image` raises at construction, because Baseten would import it again for every sandbox and keep one stored image per sandbox.

**Network**

A Baseten sandbox keeps its outbound network, so a program can fetch from the internet. The backend therefore does not count as confining (`isolated` is false) and coding environments log the warning.

**When something fails**

| What happened | What the caller sees |
|---|---|
| A connection error, 429 or 5xx on a call that runs no program | Nothing if a retry succeeds (`max_retries` 4, exponential backoff honoring `Retry-After`), otherwise `error` |
| 429 or 5xx on the call that runs the program | `error`; the call is not sent again, so a program never runs twice |
| The service does not answer within the deadline (run timeout + 30 s + `request_overhead`, plus the compile timeout for a compiled language) | `error`; the call is not sent again, so a program never runs twice |
| A success answer whose body is not the JSON object the API documents | `error`; a sandbox the call created or ran in is deleted |
| Baseten deleted the sandbox (`idle_ttl`, default 10 minutes idle) | `error` once; the next call creates a new sandbox. A session that only ran programs continues empty; one that had written a file with `write_file` raises `SandboxInfraError` on every later call |

Where `run` returns an `error`, file calls raise a `SandboxInfraError`. After an `error`, the sandbox is deleted and the next call creates a new one.

**Cleanup**

Closing a session deletes its sandbox, and an `atexit` hook deletes any that are still open, each with one request that waits at most 5 s. If the process is killed, Baseten deletes the sandboxes after `idle_ttl`.

**Options** (`sandbox_options`)

| Option | Default | Meaning |
|---|---|---|
| `image` | `baseten/base-image:latest` | The sandbox's [image](#baseten-sandboxes) |
| `cpu` | 2 | vCPUs of each sandbox; Baseten gives it 8 GiB of memory per vCPU |
| `idle_ttl` | `10m` | Idle time after which Baseten deletes a sandbox |
| `interpreter` | `python3` | The Python the sandbox runs programs with |
| `max_concurrency` | 10 | Live sandboxes in this process |
| `slot_timeout` | 600 s | How long a session waits for a free sandbox |
| `request_timeout`, `request_overhead`, `create_timeout` | 60 s, 30 s, 600 s | HTTP timeouts |
| `max_retries`, `backoff_factor` | 4, 1.0 | Retry policy |
| `memory_limit_mb`, `compile_timeout`, `compile_memory_limit_mb` | `local`'s | [Limits](#limits) |

The code is in `halo/environments/sandbox/baseten.py`. The sandbox runs the same runner `modal` uses. `HALO_BASETEN_LIVE=1 pytest tests/cpu/environments/test_sandbox_baseten.py -k live` creates, runs and deletes a sandbox on the service with your `BASETEN_API_KEY`. The other tests run against a local fake of Baseten's API.

### Daytona Sandboxes

One flag sends code-contests grading, its test tool and the `swe` tools to [Daytona](https://www.daytona.io/docs/en/sandboxes):

```bash
DAYTONA_API_KEY=... halo launch grpo/environmental <config>.yaml -n 4 --halo-rollout-backend daytona
```

The flag works on `halo launch` and `halo run` and sets `HALO_SANDBOX_BACKEND=daytona`. An explicit `sandbox_backend` in `environment_kwargs` takes precedence.

- `DAYTONA_API_KEY` is used to authenticate every call. If it is missing or contains a line break, construction raises. If `api_url` or `target` is not set, it is read from `DAYTONA_API_URL` (default `https://app.daytona.io/api`) or `DAYTONA_TARGET` (the region).
- `HALO_SANDBOX_URL` must not be set, because it is only valid for `remote`.
- On a shared Ray cluster (`ray_address`), the backend selection travels to the actors with the job, but the key, `DAYTONA_API_URL` and `DAYTONA_TARGET` do not. Set those on every node in the cluster, or set `target` in `sandbox_options`, which travels with the config.

**How it runs**

- Each session gets its own sandbox, created from `snapshot` on first use and deleted on close. `run()` creates and deletes one per call.
- The backend uploads the runner and each request through the sandbox's toolbox and runs the runner with a single `process/execute` call. The limits and verdicts are the same as `local`'s, and the program runs as a different user from the runner, so it cannot signal the runner or replace its files.
- The runner needs root. If the toolbox runs as a different user (`daytona` in the default snapshots), the runner starts through `sudo -n env PATH="$PATH"`, which keeps the snapshot's `PATH`. If the snapshot has neither root nor passwordless `sudo`, every call fails.
- As on [Baseten](#baseten-sandboxes), the Python REPL tools stay in the environment's process unless `HALO_SANDBOX_REPL=1`, since each of their calls would create a sandbox.

**Quota and lifetime**

Daytona limits an organization by vCPU, memory and disk, not by the number of sandboxes. `max_concurrency` (default 10) caps the number of live sandboxes per process. Sessions past this wait, and after `slot_timeout` their call is an `error` that names the cap. Across Ray actors, size the sum of `max_concurrency` to the organization's quota divided by the snapshot's size.

Each sandbox is created with `autoStopInterval: auto_stop_minutes` and `autoDeleteInterval: 0`, so Daytona deletes it after that many minutes without a toolbox call, which also reclaims a sandbox left behind by a killed trainer. Closing a session deletes its sandbox. An `atexit` hook deletes the sandboxes the process created and still holds, so a forked child exiting leaves the parent's sandboxes alone. Each delete at exit is one request that waits at most 5 s. If a delete fails, for example because the key lacks the delete permission, a warning is logged and the sandbox runs until its auto-stop.

**Snapshots**

`snapshot` names a Daytona snapshot that has `python3`. The default is `daytona-medium` (2 vCPU, 4 GiB), which has `python3`, `gcc` and `g++`, passwordless `sudo` and enough room for the 2 GiB compile limit.

**Network**

With `network_block_all: true` (the default), the sandbox has no outbound network access, including to GitHub and PyPI, and the backend counts as confining. With `network_block_all: false`, the organization's policy applies ([Daytona network limits](https://www.daytona.io/docs/en/network-limits.md)), which can leave the internet reachable, so the backend does not count as confining and coding environments log the warning.

**When something fails**

| What happened | What the caller sees |
|---|---|
| A connection error before the request was sent, or 429 / 5xx on a GET, a DELETE or an upload | Nothing if a retry succeeds (`max_retries` 4, exponential backoff), otherwise `error` |
| 429 or 5xx on a create or the program call | `error`; neither is sent again, so a program never runs twice |
| The sandbox leaves the starting states for any state but `started`, or is not `started` within `create_timeout` | `error`; the sandbox is deleted by the name the backend gave it |
| The service does not answer within the deadline (run timeout + 30 s + `request_overhead`, plus the compile timeout for a compiled language) | `error`; the call is not sent again |
| The service reports the sandbox's network open although `network_block_all` is on | `error`; the sandbox is deleted |
| Daytona deleted the sandbox (auto-stop) | `error` once; the next call creates a new sandbox. A session that had written a file with `write_file` raises `SandboxInfraError` on every later call |

After any other `error` the sandbox is deleted and the next call creates a new one.

**Options** (`sandbox_options`)

| Option | Default | Meaning |
|---|---|---|
| `snapshot` | `daytona-medium` | The snapshot each sandbox starts from |
| `network_block_all` | true | Block the sandbox's outbound network |
| `auto_stop_minutes` | 10 | Minutes without a toolbox call after which Daytona stops, and so deletes, a sandbox; at least 1 |
| `target` | `DAYTONA_TARGET` | Region |
| `interpreter` | `python3` | The Python the sandbox runs programs with |
| `max_concurrency` | 10 | Live sandboxes in this process |
| `slot_timeout` | 600 s | How long a session waits for a free sandbox |
| `request_timeout`, `request_overhead`, `create_timeout` | 60 s, 30 s, 600 s | HTTP timeouts and the wait for `started` |
| `max_retries`, `backoff_factor` | 4, 1.0 | Retry policy |
| `memory_limit_mb`, `compile_timeout`, `compile_memory_limit_mb` | `local`'s | [Limits](#limits) |

The code is in `halo/environments/sandbox/daytona.py`. `HALO_DAYTONA_LIVE=1 pytest tests/cpu/environments/test_sandbox_daytona.py -k live` runs a create, run, batch and delete against the service with your `DAYTONA_API_KEY`; the other tests use a local fake of Daytona's API and toolbox.

## Using it from Python

```python
from halo.environments.sandbox.factory import build_sandbox

sandbox = build_sandbox(backend="bubblewrap")   # args beat HALO_SANDBOX_*
result = sandbox.run("print(input())", stdin="hi\n", language="python", timeout=15.0)
```

`run()` is one-shot and uses a throwaway working directory, so a compiled program rebuilds on every call. A session keeps the directory across calls on `local` and `bubblewrap`, and on `modal`, `baseten` and `daytona` for as long as its sandbox lives. A `remote` session resends only what `write_file` wrote and rebuilds on every call:

```python
with sandbox.open_session() as session:
    session.write_file("lib.py", "X = 41\n")
    session.run("import lib; print(lib.X + 1)")   # "42"
    session.list_files()
    session.read_file("lib.py")                   # None if absent or not a regular file
```

`close()` deletes the working directory or, on `remote`, drops the written files. It is idempotent and never raises. The context manager calls it for you.

`session.run_batch(code, stdins, timeout=, language=)` runs one program once per stdin, each from the session's prepared state, and yields each result as its run finishes. Closing the iterator starts no further run. A host-side exception becomes that run's `error`. By default, each stdin is a `run()` followed by `reset_to_prepared()`, but `bubblewrap` runs all of them in one jail ([Batch jails](#batch-jails)). After a failed `reset_to_prepared()`, no further run in the batch starts, and each takes the reset's error.

On `local`, `bubblewrap`, `modal`, `baseten` and `daytona`, `reset_to_prepared()` returns the working directory to what the last prepare left (`Workspace.reset_to`; `modal`, `baseten` and `daytona` apply it in the sandbox before the next call):

- what the run added is removed, at any depth of the prepared tree;
- if a prepared entry is changed in any way (type, inode or change time, which an extended attribute changes too), it is removed and the build is dropped, so the next run writes the source and `files` and builds afresh. The reset writes a `write_file` input again if the prepare recorded an entry at its path and that entry was removed, or if it lies beneath a directory the prepare could not list. It uses the content that was written, whatever spelling of the path wrote it. Any other input is left as the run found it, such as one a turn removed before the prepare, or one beneath a directory a turn replaced by a file or a link. If there are two inputs to write where one is at a directory above the other, the reset writes only the lower one, since both cannot exist;
- an unchanged entry stays, and each prepared directory, the working one included, gets its mode, extended attributes and times back;
- if the prepare cannot read an entry, or cannot list a directory below the working one, for a reason a program can cause, it is recorded as changed. The reset then removes it, drops the build, and writes a `write_file` input again at that entry or beneath that directory. The reasons are an entry that is removed, replaced, or changed in mode or extended attributes while the prepare reads it, one that is nested past `PATH_MAX`, and one that holds more extended attribute names than `listxattr` returns. A host fault that returns the same error, such as `ESTALE` on NFS or `EACCES` from a host security policy, counts as a change too;
- nothing under a changed entry is looked at, so nothing a run leaves makes the prepare or the reset fail, except a prepared directory given more extended attribute names than `listxattr` returns. The reset cannot give that directory its attributes back, and the next prepare cannot record it when it is the working directory, so the run fails as a host fault;
- any other error while the prepare reads an entry or lists a directory, such as an I/O error, and any error reading or listing the working directory itself, counts as a host fault and fails the run. A batch, and every run on `modal`, `baseten` and `daytona`, reports it as the run's `error`; a lone `run()` on `local` or `bubblewrap` raises it.

A `write_file` input is kept for the session, even across resets, under whatever spelling of its path wrote it. A later `files` entry or source at a path above or below it is refused as a tampered working directory, and a build fails when its output path lies above it. Use `write_file` to write the new content, or keep such paths apart.

`environment_kwargs` takes `sandbox_backend`, `sandbox_url` and `sandbox_options`, which holds the executor's constructor arguments (`memory_limit_mb`, `compile_timeout`, `compile_memory_limit_mb`, bubblewrap's `allow_network` / `extra_ro_binds`, Modal's, Baseten's and Daytona's options). From Python, you can also pass them through `sandbox=`:

```python
env = SweEnvironment(sandbox=build_sandbox("bubblewrap", memory_limit_mb=2048, allow_network=True))
```

When a `swe` or `code_contests` environment closes, it calls `close()` on an executor it built from `environment_kwargs`, which ends the sandboxes of a hosted backend. If you pass an executor as `sandbox=`, it is left open for its other users, so call its `close()` yourself.

### Session paths

- A path is refused as a bad argument (`ValueError`, `SandboxSession.reject_unsafe_path`) if it leaves the working directory by name (empty, `..`, absolute), if it cannot be encoded in UTF-8, or if it holds a NUL character. A `files=` name of that kind makes `run` return an `error` before any program starts. A path that is a link, resolves outside through one, or names a FIFO or device is refused on write (`SessionPathError`). `read_file` returns `None` for anything that is not a regular file.
- If a program replaces a prepared file with a link, it gets its own runtime error (`working directory tampered`). If a program deletes its working directory, Halo recreates it empty.
- If the working directory is replaced by a link or a file, the session breaks. Later runs report `agent_fault` ([Reading a result](#reading-a-result)), and file operations raise `SandboxAgentFault`. On `local`, the program of another episode can cause this.

### Reading a result

`SandboxResult` and the faults live in `results.py`. Read the result in this order:

- `error` is a backend or transport fault (missing compiler, HTTP failure, remote timeout, SandboxFusion `SandboxError`), never a verdict on the code.
- `agent_fault` means the program replaced its working directory; grading reads it as a runtime error.
- `compile_failed` means the compiler rejected the source (`returncode` and `stderr` are the compiler's), or the build passed the compile limit, in which case `returncode` is unset.
- `timed_out`, then a non-zero `returncode`, is the program's own failure. A negative `returncode` is the signal that killed it.

`ok` is True only if the program built and exited zero. `format_sandbox_repl_output` (`repl.py`) renders a result for a tool reply and puts the error first, so a truncated observation keeps it.

## Sandbox faults

`format_sandbox_repl_output` raises the two non-verdict results as typed exceptions, which every protocol's tool dispatch handles by type:

| Exception | Raised for | Price | GRPO baseline |
|---|---|---|---|
| `SandboxInfraError` | `error` | None: the call is unpriced | Out: the episode is marked `episode_invalid`, the fault as its `episode_invalid_reason` |
| `SandboxAgentFault` | `agent_fault` | A failed call (`tool_error_penalty`) | In: scored against its group like any other episode |

A sandbox-backed tool of your own raises them the same way (a missing session is a `SandboxInfraError`). Either fault:

- ends the episode uncompleted and not truncated, so `mask_truncated_completions` keeps an agent fault in the loss;
- grades 0 on an environment graded only when the episode completes, while `code_contests` keeps an earlier graded submission;
- skips the external scorers ([Settlement](../../grpo/rewards/README.md#settlement));
- sets `info["sandbox_fault"]` (`infra` or `agent`) and logs as `episode/sandbox_infra_fault` / `episode/sandbox_agent_fault`. Both count toward `episode/natural_termination_rate`.

Any other exception a tool raises is treated as an ordinary tool error and is priced with `tool_error_penalty`, including a host-side `OSError` from a `local` / `bubblewrap` run such as `ENOSPC` (full `TMPDIR`) or `EAGAIN` (full process table).

If you write a grader that calls `sandbox.run()`, you must handle its host-side exceptions yourself. [Code-contests grading](tasks/code-contests/grading.md) handles them by recording a sandbox infra error per test. If a grade loses tests to these errors and none pass or fail, the episode is marked `episode_invalid` (`episode/grading_infra_outage`).

### What a program can void

A program that drives its own run into an `error` voids its episode. The remaining routes to `error`
are:

- `remote`: a response the service fails to produce (huge output, service OOM), or one past the client deadline (run timeout + 30 s).
- `modal` / `baseten` / `daytona`: output too large to return before the call's deadline.
- `local` / `bubblewrap` grading: a host-side exception during a test, such as a `TMPDIR` the program filled.
- `local` only: a `setsid()` child that outlives the run fills the process table, or, under a root grader, the program deletes the compiler (`compiler not found` for every later build on that host).

On `local` / `bubblewrap`, output floods, escaping session paths and removed permissions are not routes.

Frequent faults bias the batch, because the episodes that call the sandbox most are dropped most. Watch `episode/sandbox_infra_fault` for the tools, and also `episode/grading_infra_outage` and `episode/grade_inconclusive` (a grade that ended with no test failed and not every test passed) for code contests' grading. `remote` retries nothing.

## Languages

`LANGUAGES` (`halo/environments/sandbox/languages.py`) is the registry of languages that `local`, `bubblewrap`, `modal`, `baseten` and `daytona` run and that the constructors validate against. An unknown name returns an `error` result. `remote` forwards the name to the service.

| Language | Aliases | Compile | Run |
|---|---|---|---|
| `python` | `py`, `python3` | — | The backend's interpreter, `-s -E`; the working dir stays on `sys.path` |
| `bash` | `sh`, `shell` | — | `bash main.sh` from the working dir |
| `cpp` | `c++`, `cxx`, `cc` | `g++ -O2 -pipe -std=c++17` | `./main` |
| `c` | — | `gcc -O2 -pipe -std=c11` | `./main` |

`SandboxExecutor.toolchain(language)` describes how a backend builds or runs a language (compile flags, `CPython 3.12`) for a tool description to name; `remote`, `modal`, `baseten` and `daytona` return nothing.

## Limits

Rlimits apply to each run on `local`, `bubblewrap`, `modal`, `baseten` and `daytona`. `remote` enforces its own
limits.

| Resource | Run step | Compile step | Set by |
|---|---|---|---|
| Wall-clock | 15 s | 30 s | `run(timeout=)` (`SANDBOX_DEFAULT_TIMEOUT`, every tool's default) / `compile_timeout` |
| CPU (`RLIMIT_CPU`) | wall-clock + 1 s | compile timeout + 1 s | fixed slack |
| Address space (`RLIMIT_AS`) | 1024 MiB | 2048 MiB | `memory_limit_mb` / `compile_memory_limit_mb` |
| File size (`RLIMIT_FSIZE`), captured stdout / stderr included | 64 MiB | 64 MiB | fixed |
| Processes (`RLIMIT_NPROC`) | 4096 per run on `bubblewrap`; on `local`, none for uid 0 | not applied | fixed |
| Stack (`RLIMIT_STACK`) | the address-space limit, compiled languages only | inherited | `memory_limit_mb` |
| Core dumps (`RLIMIT_CORE`) | 0 | 0 | fixed |

- **Stack.** A compiled program's stack is capped at the process's hard stack limit, which is 64 MiB with `--ulimit stack=67108864`. An interpreter uses whatever stack it inherits.
- **Math threads.** `OPENBLAS_NUM_THREADS`, `OMP_NUM_THREADS` and `MKL_NUM_THREADS` are `1` in the child env, because a host-sized pool would pass the address-space limit and abort `import numpy`.
- **CPU backstop.** The CPU limit is set both soft and hard, so a program that reaches it before the wall-clock timeout (threads spinning in parallel) is killed with `SIGKILL` and is reported as a runtime error, not as `timed_out`.
- **Run clock.** The run step's wall clock starts when the program is exec'd, so the limit shell and, on `bubblewrap`, the jail's namespace and mount setup are not charged to it. A launch that has not reached the program after `LAUNCH_TIMEOUT_SECONDS` (30 s) is an infra fault. A launch that dies before the program starts (a jail namespace failure) is still reported as the program's runtime error. The compile step's clock does include its launch.
- **Fork bombs.** `RLIMIT_NPROC` does not apply to uid 0, so on `local` in a root container no rlimit bounds the process count of a fork bomb. The end of the run bounds only how long its processes live.
- **Process group.** A run is judged by its leader's exit and output, and its process group is killed when the leader exits. On `local`, a child that calls `setsid()` escapes the kill.

## Concurrency and sizing

- Every `local` / `bubblewrap` execution takes a slot of a process-global `ExecutionGate` (`sandbox_execution_gate`) before its timeout starts. `HALO_SANDBOX_MAX_CONCURRENCY` sets the slot count, and further executions queue. By default the slot count is the CPUs the process may use, its affinity set capped by any cgroup CPU quota over the process. A batch jail holds a slot only while its program runs, and waits between runs without one.
- If you oversubscribe the cores, a correct solution times out from starvation, and `swe` episodes hit
  `episode_timeout`.
- The gate is fixed at import time for each process, so set the variable before the process starts. If several processes share a host, set the slots so they sum to the number of cores.
- Under Ray, each environment actor is its own process with its own gate, so a host can run up to actors × slots executions at once. Each jail's setup also serializes on the kernel's mount-namespace lock (about 350 jails/s on a B300 host), so an execution waits about one second for every 350 jails in flight. Keep actors × slots near 100.
- Each execution writes a working directory plus stdout and stderr files of up to 64 MiB each under `TMPDIR`, and a batch jail's program also writes its `/tmp` and `/dev/shm` there. Point `TMPDIR` at a large volume, as the whole tree of a `swe` session lives there for the episode.
- A high slot count exhausts the default 1024-fd limit, so raise it with
  `docker run --ulimit nofile=1048576`.
- Under Ray, the backend is resolved inside each `EnvironmentActor`. The trainer's `HALO_SANDBOX_*` variables travel to the actors with the job, and `TMPDIR` is the actor node's own ([Ray Cluster](../../../infrastructure/ray.md#multi-node)).

## Related pages

- [Code Contests](tasks/code-contests/README.md), [SWE](tasks/swe.md) and [Environments](README.md) cover the callers.
- [Memory and Throughput](../performance.md#sizing-a-run) covers sizing a rollout round.
- [Ray Cluster](../../../infrastructure/ray.md#multi-node) covers actor environments across nodes.
