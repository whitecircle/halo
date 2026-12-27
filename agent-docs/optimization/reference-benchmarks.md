# Reference benchmarks

A reference row is one fixed training workload. It pins a model and a dataset at their revisions, the shipped
recipe it derives from, a parallel layout, a protocol that makes every launch train the same rows, and the
shapes to measure.

`scripts/benchmarks/reference/compare.py` launches the row on a base commit and on your checkout (the head),
interleaved with each other in one job. It judges each shape point twice: is the head faster, and does it
still train the same rows to the same losses? Use it to show that a change makes training faster without
changing what is trained.

There are two other tools that check different things:

- `make bench` checks the throughput and peak memory of a single tree against the bands recorded in
  `tests/baselines/bench/`
  ([Golden performance baselines](../contributing/README.md#golden-performance-baselines)). It catches a
  regression at HEAD, but it does not compare two commits.
- `make verify-ep BASE=<commit>` and `make verify-cp BASE=<commit>` check that the forward, backward and
  gradients of tiny models match a base commit bit for bit
  ([Comparison harnesses](../contributing/README.md#comparison-harnesses)). If a reference row fails its
  `step1_loss` check, they find the layer that is different.

The kit lives in `scripts/benchmarks/reference/`:

- `compare.py`, the driver: `list`, `show`, `data`, `run`, `measure`, `rl` and `report`. It reads the rows through
  `rows.py`, records what each launch ran with `provenance.py`, starts each launch through `launching.py` and takes
  the verdict, the report and the result block from `judging.py`. It imports nothing of Halo, so `host.py` reads the
  process table, the CPUs a process may use and a cgroup's CPU time for it;
- `recording.py`, which runs a row's stock training script and records step times, tokens, losses and batch digests;
- `data.py`, which builds a row's canonical data and dispatches each method to the module that owns its shape:
  `preference_data.py` (DPO, SMPO, KTO, reward), `labelled_data.py` (classification, embedding, self-distillation)
  and `rollouts.py` (the fixed offline GRPO rollout set). The rules they share live in `canonical.py`;
- `preparation.py`, which times Halo's data preparation and tokenization on CPU;
- `rl_metrics.py`, which reads what a finished online or environmental GRPO run logged;
- `rows.yaml`, the rows, whose header explains every field, and `configs/<row>.yaml`, the full Halo config of each.

## What a row fixes

The config of a training row is its shipped recipe under `examples/`, or the `make bench` or Gemma 4
comparison setup it mirrors, with one protocol block appended at the end. That block is the same in every
training config, byte for byte, and `tests/cpu/benchmarks/test_reference_configs.py` checks it.

The block makes the run read the rows in order (`train_sampling_strategy: sequential`) and keep the learning
rate constant with no warm-up. It also fixes the clipping, the seed and the data seed, turns off eval and
saving, and sets `report_to: none`.

Every full SFT row on several GPUs uses a learning rate of 1e-5, the same as in the Gemma 4 comparison,
regardless of the rate in its recipe. The LoRA rows and the one-GPU Qwen3-4B row use the learning rate of
their recipe. For each launch, the driver fills in the `${REF_*}` placeholders with the data, length, batch,
steps and output directory.

`data.py` builds the rows once, and both sides train on that same data. It uses the tokenizer and chat
template of the row's model:

- An SFT row is exactly `seq` tokens of whole UltraChat conversations. Halo's own preprocessing labels them,
  and they are joined in the order they appear in the source. If a joined row has fewer than 32 trained
  labels, it is left out.
- The data is sharded over the data-parallel ranks, so you know which row each rank trains on at every
  optimizer step. Ranks that share a micro-batch, because they are tensor, context, expert-tensor or pipeline
  partners, train on the same rows.
- If a chat template renders today's date, it is refused, because the rows would then change from day to day.
  For this reason the gpt-oss configs use `jinja-templates/gpt-oss/gpt-oss-multiturn.jinja` with
  `force_chat_template: true`. The embedding rows do not render a template.
- Each length holds the rows of the largest batch the search can reach. If you rebuild from the same
  revisions, you get the same `canonical.jsonl`, byte for byte. `data.py` refuses a source that is too small
  for the row count, and it refuses a rebuild whose bytes differ from the file on disk.

You can see how many optimizer steps a row trains per launch by running `compare.py show <row>`. Most rows on
several GPUs train 25 steps, and the Qwen3-4B rows on one GPU train 100.

Most rows where examples can vary in length (pairs, labeled examples, offline GRPO completions) train 100
steps at batch 4 or 8, so that their window has enough examples.

Throughput is the number of tokens or samples trained from step 6 to the last, divided by the wall time of
those steps, per GPU.

The `status` of a row is either `ready` or `manual`. The driver runs and judges the `ready` rows. For the
`manual` rows, you need to start a rollout server next to the trainer, so the driver prints the commands for
you to run yourself.

## Setup

- Run the driver inside the Halo image from the root of your checkout
  ([Docker → Standard training launch](../infrastructure/docker.md#standard-training-launch)). It configures git to
  trust the mounted checkout.
- Measure from a checkout you do not edit while it runs, for example `git worktree add "$HALO_DATA_ROOT/measure"
  HEAD` on the mounted scratch volume, which outlives the container. `run` records the head's commit and uncommitted
  state, and stops before a launch when they changed.
- Every command that writes puts its files under one scratch root: `--root` if you pass it, else `$REF_ROOT`,
  else `$HALO_DATA_ROOT/reference`, else `~/.cache/halo-reference`. The first line of output names the root.
  Point it at a large volume, since a full SFT row writes many GiB.
- The data build needs network access and a writable `HF_HOME` to download the model tokenizer and the dataset from
  the Hugging Face Hub, and `HF_TOKEN` if the model is gated. The build runs with no GPU visible.
- Use an idle node. Launches slowed 12 to 45% when another job was using the host's CPUs or disks, such as a data
  build or a large download. Check `nvidia-smi` before you start, because another job's memory turns your points
  into "does not fit". `run` and `measure` stop with one line, before any data or launch, when the process sees
  fewer GPUs than the row's ranks, or, for a CPU row, fewer CPUs than its map workers (the affinity set capped by
  the CPU quota).
- The Mistral Small 4 rows train a bf16 conversion of the FP8 release. Convert it once at the revision
  `compare.py show` gives, and export the directory as `REF_MISTRAL4_BF16`:

```bash
python scripts/before_training/convert_mistral4_bf16.py \
    --model_id mistralai/Mistral-Small-4-119B-2603 \
    --revision a11f36bebf709121056b1dbcc943d1c6afbe494d \
    --output_dir "$HALO_DATA_ROOT/reference/models/Mistral-Small-4-119B-BF16"
export REF_MISTRAL4_BF16="$HALO_DATA_ROOT/reference/models/Mistral-Small-4-119B-BF16"
```

## Commands

Each example runs from the root of the checkout, inside the image.

`list` prints every row with its category, method, launcher, trainer GPU count and status. A CPU row shows `-` for
GPUs.

```bash
python scripts/benchmarks/reference/compare.py list
```

`show <row>` prints the row in full, then the number of launches a full run takes:

```bash
python scripts/benchmarks/reference/compare.py show qwen3-4b-sft-1gpu
# ...
# A full run at 3 repeats is 72 measured launches, up to 36 largest-batch probes and 2 discarded warm-up launches,
# each a model load and 100 steps.
```

`data <row>` builds the row's data under `<root>/data/<row>/s<seq>/` and prints the sha256 of each length. Pass
`--seq` once or more to build only those lengths. Each length has `canonical.jsonl` (one row of ids and labels per
line, with `-100` where nothing is trained), its `.sha256` record, written last, `build.json` and `halo/`, the
per-rank dataset the run reads. For a CPU row, `data` fetches the pinned text sample, the first 100,000 rows of one
FineWeb-Edu file, about 290 MB.

```bash
python scripts/benchmarks/reference/compare.py data qwen3-4b-sft-1gpu --seq 1024
# [compare] qwen3-4b-sft-1gpu 1024: sha256 af9fa71ae6e5035dc57e4c6cfe2395c6565dec0950882922481ad56a6b500707
```

`run <row> --base <commit>` measures the base and the head. You have to pass `--base` unless you set
`REF_BASE`, and the commit it names must contain `scripts/benchmarks/reference`. The other flags are:

- `--repeats <n>` is the number of launches per side, per point. It is 3 by default and never fewer.
- `--points` is either `all`, the default, or a list such as `4096x1,4096xmax`. You can use a point that is
  not part of the row to look into a single shape, but no result block is produced for it.
- `--out <dir>` is the result directory. It is `<root>/results/<row>` by default.
- `--timeout <s>` is the limit of one launch. It is 1800 seconds by default.

```bash
python scripts/benchmarks/reference/compare.py run qwen3-4b-sft-1gpu --base <base commit> --points 4096x1
```

First, `run` exports the base commit with `git archive` and records the sha256 of every file in that tree. It
refuses a base that lacks a kit file the head has, because such a base would count every Halo change between
it and the kit as yours.

Next, it builds the row's data if it is missing. The base tree's own `data.py` (or `preparation.py fetch`)
builds it, with the base tree on the import path, so no change to the head can affect what both sides train
on. `data` and `measure` build with the tree they run from.

For each `batch: max` point, `run` then searches for the largest batch on the base tree. It starts by doubling
and then bisects, in at most `max_batch_probe` launches.

After that, it launches the two sides in turn. Each tree runs with its own Halo on `PYTHONPATH` and its own
copy of `recording.py` or `preparation.py`, so a base launch finds the base tree's kit directory first on its
import path.

Before the first measured launch, `run` launches each side once and discards the result. The first launches on
a host are slower, and without this the side that gets measured first would take that slowdown alone.

If the examples of a row vary in length, both sides are also warmed up again before every point, because each
new length meets a first-use kernel compile. Without a warm-up, an offline GRPO row on one GPU had the noise
margin of its point widened to 16%. Every SFT row trains rows of exactly `seq` tokens and warms up once per
run.

Each launch starts cold, with its results, datasets cache and output directory deleted first. A CPU row's
launch also runs in an empty `HOME`, `XDG_CACHE_HOME` and `TMPDIR` of its own, with `HALO_DATA_ROOT` inside
that `HOME`. Its `TMPDIR` is a short directory under the system temp directory. The launch reads the sample
through a hard link in its own directory, or a copy where the filesystem has no hard links, so whatever an
earlier launch wrote in those directories or beside its input is gone.

The rest of the machine is not reset. If a launch wrote a file elsewhere, such as in `/var/tmp` or `/dev/shm`,
it is still there for the launches after it. The `cold_launches` check under
[How a point is judged](#how-a-point-is-judged) says which such caches a run shows.

A CPU row's launch may leave no process running, since a process that is still running could hold a cache for
the next launch or take its CPUs. The driver makes itself the subreaper of every process it starts, so a
process that a double fork moved away stays below it. If a process of the launch is still running 10 seconds
after the launch's own process has exited, it is stopped, with any process it starts as it exits, and the run
stops with its command line.

If a launch runs out of GPU memory, it counts as "does not fit" for that side. Any other failure stops the
driver with the end of the log. Run the same command again to resume. A finished launch is read back when the
commits, the head state, the kit files and the rendered config are unchanged, along with the variables that
tune a run (`HALO_*`, `NCCL_*`, `PYTORCH_*`, `CUDA_*`, `TOKENIZERS_PARALLELISM`, `RAYON_NUM_THREADS`,
`OMP_NUM_THREADS` and the like) and, for a CPU row, the CPUs its launches pin.

Ctrl-C, or a SIGINT sent to the driver alone, stops the running launch and every process it started before the
driver exits. This includes torchrun's workers and, on a CPU row, a process it double-forked.

Any stop, including that of a timed-out launch or of a CPU row's leftover processes, sends SIGTERM and gives a
process that ignores it up to 120 seconds before sending SIGKILL. Ctrl-C during such a stop, or while a CPU
row waits out its leftover grace period, SIGKILLs those processes immediately. The interrupt then propagates,
and a process that outlives SIGKILL is named in a note under it. Ctrl-C during that SIGKILL pass ends the
driver immediately, and a process the pass has already signalled dies all the same.

SIGTERM, which a plain `kill` sends, or SIGKILL ends the driver alone and leaves the launch running.

Every launch can write into the base tree under `--root`, so `run` hashes it again before each launch starts and after
the last one. If a launch changed a file of the base tree, or added one Python could import there (a module, bytecode,
a `.pth` file, a shared library or a symbolic link), the driver stops before the next launch. If the last launch did
so, the run fails. After the last launch `run` hashes the row's data too, and a changed copy fails the run. Every
launch and the data build run with `PYTHONDONTWRITEBYTECODE=1` and the driver writes no bytecode either, so a `.pyc`
file in the base tree was put there by a launch. Python would load it, so the hash counts Python's bytecode caches.
`run` stops when the launches report another data-parallel size than the row's `dp`, because the rate counts each
data-parallel rank's micro-batches once. It exits 0 when every check passed and writes `result.json` to `--out`.

Every launch also imports from the interpreter's own directories, the standard library and the site
directories (`site.getsitepackages()` and the user site), which are writable in a container that runs as root.
A `.pth` file that a head's launch writes there runs at every later interpreter start, including the base's
launches.

So `run` records the size and modification time of every file and link under these directories before the
first launch, in `interpreter.json` in `--out`, and reads them again after every launch. If a launch added,
changed or removed one, the driver stops, naming the launch and the paths. A resumed run holds its launches to
the record its first start wrote, and stops before any launch while the directories still differ from it.

The record covers every file, not only the top level and the `.pth` files, because a head could also edit a
module that a dependency imports. A walk of the image's 86,875 files took 0.5 to 0.8 seconds, outside every
launch's seconds. Only a writer that sets a file's modification time back on a file of the same size escapes
the record, and a read-only root filesystem closes that off too
([What a rerun has to isolate](#what-a-rerun-has-to-isolate)).

A `__pycache__` directory there can hold files that the import system does not read, so not every new file in
it stops the driver. The import system reads only `<module>.<cache tag>.pyc` and its `.opt-<n>` forms, beside
the module's source, so a file of another name (pytest's rewritten modules, another interpreter's bytecode, an
atomic write's temporary file) cannot change what a launch runs.

A file that it does read may appear when it holds what compiling the module's unchanged source gives, as any
other Python process that imports the module with bytecode writes on leaves it. A launch never writes one.
Halo's image sets `PYTHONDONTWRITEBYTECODE=1`, under which importing torch, transformers and datasets in a
second shell wrote nothing there. With the variable unset, the same imports wrote 846 files, and a pytest
collection 142 more.

The kit does not trust a cached file's header, because Python loads a cached file whose header matches its
source without reading the source. The kit loads the code in the file and compares it with the code that
compiling the source gives, so a planted file that holds other code stops the driver like any other change. Of
the image's own 15,271 bytecode files, 4,000 picked at random all held what their sources compile to, at about
2 ms a file. A `.pyc` outside `__pycache__` is a module of its own and stays held to the record, as does a
data file a library writes beside its code.

`measure <row> --point <seq>x<batch>` launches the tree it runs from once, at a single point with an integer
batch. It does not need git or a base, and a CPU row takes no `--point`. It does not do a warm-up launch, so
the first `measure` in a fresh container includes kernel compilation in the measured steps. It says so in the
output, but it cannot tell whether this launch was the first, so run a second one.

Run two trees one at a time, each with its own `--out` and `--root`, so that they do not read each other's
data or files.

The last line of the output is `REFERENCE_RESULT` and a JSON object, which is also in `<out>/measure.json`.
The object contains:

- the row, the point, the unit, the `rate` and the `seconds` of the launch;
- `batch_digests_sha256`, which is the same for two trees that trained the same rows;
- the sha256 of the data and of every kit file, a link by the path it names;
- for a training row, peak memory, time to the first step and the step-1 and last losses.

```bash
python scripts/benchmarks/reference/compare.py measure qwen3-4b-sft-1gpu --point 4096x1
```

`rl <row> --base <commit> --base-results <files> --head-results <files>` judges an RL or weight-sync row from the
`rl_metrics.py` result of each of its launches, at least 3 per side, and writes `result.json` as `run` does:

```bash
python scripts/benchmarks/reference/compare.py rl gpt-oss-20b-online-grpo-ep2 --base <base commit> \
    --base-results base-1.json base-2.json base-3.json --head-results head-1.json head-2.json head-3.json
```

`report <dir>` prints the result table of a `run` or `rl` again, then the result block, or the reasons there
is none. The block is only written for a run that passed every check, measured exactly the points of the row,
and used the base's copy of every kit file, including the row's config. The base launches with the head's
config, so a changed config would change the workload of both sides.

The kit files are every file and symbolic link under `scripts/benchmarks/reference/` in either tree, except
its bytecode caches, plus the three helpers in `tests/common/` that export the base tree. They also include
every file in either tree, outside that directory, that Python could import a package or module of the
driver's imports from. That is the module or its package's `__init__`, with any suffix Python imports,
bytecode and extension modules included. In Halo, these are `tests/__init__.py`, `tests/common/__init__.py`
and `tests/common/equivalence/__init__.py`.

`scripts/`, `scripts/benchmarks/` and the kit's directory have no `__init__.py`, so Python imports a module
named after one of them in its place. That is `scripts.<suffix>` at the top of the checkout,
`scripts/benchmarks.<suffix>` or `scripts/benchmarks/reference.<suffix>`, where `<suffix>` is `.py`, `.pyc` or
an extension module's. A `repo/` package in `tests/common/` takes the place of `repo.py` the same way. If the
head adds such a file, it would run its code in the driver before any launch, where it could start a process
the leftover check never sees.

The bytecode cache of a module among them also counts when Python would run it with other code in the module's
place. That is a cache whose header Python accepts for the source as it is and whose code is not what the
source compiles to, or an unchecked hash-based one, which Python runs without reading the source. The base
tree is a fresh export and holds no cache, so such a cache the head commits denies the block. A cache the
driver's own imports or a test run wrote holds what its source compiles to, so it does not count.

A link counts by the path it names, and a file only the head has counts as a changed one. Each side runs its
own copy of `recording.py` or `preparation.py`, and Python imports a module or package beside a script before
the standard library's.

This is the output of an A/A run of `qwen3-4b-data-processing-cpu16` on 8 cores and their SMT siblings, beside five
other runs on the node. Its point's margin of 11.8% covered the 2.5% between the medians:

```text
qwen3-4b-data-processing-cpu16: base 43e055a10ed5, head 43e055a10ed5
CPU only: 16 map workers on CPUs 24-31,120-127
point                          base rows/s         head rows/s  speedup  checks
whole sample                       2,697.5             2,764.6    1.000  inputs ok, batch_digests ok, cold_launches ok, whole_launch ok (within noise)
gain (geometric mean over 1 of 1 points): 1.000 (+0.0%, 0 points outside noise)

result:
  metric: rows per second over the whole pinned text sample, on 16 pinned CPUs
  unit: rows/s
  repeats: 3
  baseline: 2697.5
  value: 2697.5
  ...
```

The block's `repeats` is the number of launches per side at each point, and `seed` is the seed of the row's
config. A CPU row sets none, so its block has no `seed`. `baseline` is the geometric mean of the base medians,
and `value` is `baseline` times the gain. `points` lists every point of the row that both sides fit, with both
medians.

`conditions` names the row, the repeats, the base commit, the gain, the points within noise, the points a side
does not fit and the checks that passed. For a training row it also gives the peak memory of both sides and
their median seconds from launch to the end of step 1 and to the start of the measured window, the end of
step 5. The rate counts only the window, so a head that moves work out of the steps, into its model load or
into steps 1 to 5, shows up in those seconds. The seconds are printed and not judged.

The same is true of the step-1 gradient norm (the base's median and range and the head's median) and of the
`update` record ([How a point is judged](#how-a-point-is-judged)). That record gives each side's fewest
parameters an optimizer step ran over while they held a gradient, and whether every repeat's optimizer steps
matched the first base repeat's. `report` prints the record's first difference under the table.

If a training row lists neither `loss_band` nor `loss_mean`, `conditions` also says that none of its checks
can see the optimizer update. Whoever judges the block then reads the diff for any change to what a training
step computes after step 1.

For a CPU row, `conditions` gives the median seconds from launch to exit of each side, and the seconds of the head's
warm-up launch. It also gives the seconds the head's median saves in the clock and from launch to exit
(`whole_launch`), and the head's warm-up ratio in the clock (`cold_launches`). Last, it gives each side's median CPU
seconds in the clock per pinned CPU and second, counted over the launch's process tree and over its cgroup. A launch's
seconds include the tree's imports and its config parse, which run before the clock. A head whose warm-up runs far
longer than its measured launches keeps something between them.

## How a point is judged

For each point, the speedup is the median of the repeats of the head divided by the median of the repeats of
the base. There are at least 3 repeats on each side. They are interleaved, and the side that goes first
alternates. A point is counted as exactly 1.0 if its speedup differs from 1 by less than its noise margin. The
noise margin is the larger of 1% and four times the typical relative deviation of the point's repeats from
their side's median, so if the repeats of a point scatter, its noise margin is wider. A single slow launch
moves neither median. The `noise_margin` is recorded for each point in `result.json`.

Across 10 launches per side of identical gpt-oss-20b code on one 8x B300 node, at EP8, 4,096 tokens and
batch 1, the rates spread 0.54% (coefficient of variation), and one launch of the 20 ran 5.7% slow. In draws
from those rates, the rule above called identical code a change 4.1% of the time with 3 repeats per side and
2.1% with 5.

If your gain is under 5%, use `--repeats 5`. When one launch ran 17% slow, a real 3% gain survived in 52% of
draws with 3 repeats and 86% with 5, while a real 10% gain always survived.

On `qwen3-4b-sft-1gpu`, adding a 20 ms sleep to every step measured 0.875, compared to 0.873 expected, and its
reverse measured 1.129, compared to 1.146 expected. The step of that row takes 0.1 s at 1,024 tokens and
batch 1 and is bound by the host, so its rates scatter several percent there and the margin widens by itself.

The gain of a row is the geometric mean of the speedups across the points that both sides fit. Every point is
reported, including the ones that are slower. A point that the base fits but the head does not, or a point
that either side fits in only some of the repeats, causes the row to fail. A point that only the head fits is
listed in `points_fit_on_head_only`, but is excluded from the gain.

A training row lists the checks its method supports, always including `batch_digests`. Each check judges every
repeat, not only the median one, and `loss_mean` judges the head's repeats together against the base's:

- `batch_digests`: every repeat of the head and the base trains on the same micro-batches as the first repeat
  of the base, rank by rank. The digest covers the token ids and labels at attended positions with per-row
  counts, and float tensors from the dataset. Kernel inputs, like padding and position ids, go to
  `layout_digests`, which is recorded but not judged. If a change causes a rank to train on different tokens,
  with different labels, in a different order, or with different row boundaries, the check fails. Reference
  log-probabilities that a run computes itself count by name only. So if the head moved the reference forward
  out of the step, its batches carry them and the base's do not, and the check fails then too.
- `order` and `data`: every row that is trained on is a canonical row, in the same order as in the base, with
  its canonical labels and, in a KTO row, its canonical desirability.
- `step1_loss`: the first loss of each head repeat must lie inside the range of the base repeats, widened by
  1% of their median or by twice their spread, whichever is larger. If the forward computes something else,
  this check fails.
- `loss_band`: for all steps after the first, each step's loss must lie inside the base's range at that step,
  widened by a share of the base's median or by a multiple of the range, whichever is larger. Step 2, the
  first step at which an update can change the loss, is widened by 5% or by twice the range at every point.
  From step 3 on, points with a `loss_band_floor` in `rows.yaml` are widened by that floor or by twice the
  range. The rest are widened by 5% or by 35 times the range. This check fails if the update moves one step by
  more than that.
- `loss_mean`: the mean loss of all steps from the second one to the end, averaged over the repeats of the
  head, may differ from the same average over the repeats of the base by the larger of 0.5% of the base's
  average and `k * s * sqrt(2 / n)`. Here, `n` is the number of repeats per side, `s` pools the two sides'
  sample variances of their repeats' means, and `k` is 4.55 for 3 or 4 repeats per side and 3.2 for 5 or more.
  This check catches a small drift on every step that the per-step `loss_band` check would allow. Repeats that
  agree to the bit give `s = 0`, so only the 0.5% floor applies. The check refuses two sides that have a
  different number of repeats or fewer than 3 repeats each, which `run` never gives.

The offline GRPO rows have `step1_loss` and `loss_mean`, but not `loss_band`, because their loss at each step
is close to zero and changes sign. On gpt-oss-20b at EP8 the median absolute loss was 0.14. Identical launches
differed by as much as 0.07 at a single step, which was enough to fail the band.

The preference and reward rows (DPO, SMPO, KTO, reward) do not judge the loss. Across launches of identical
DPO code on gpt-oss-20b at EP8, the loss at step 2 was between 1.5 and 3.8, and the mean losses were 9 to 15%
apart. The loss is a sigmoid of a small difference between two log-probability sums, each of about -2,100
nats. A few nats of bf16 routing noise in each sum moves it by tenths. And because fresh adapters give a zero
margin, the first loss is ln 2 on every launch, regardless of what the forward computes.

The two sums agreed to 0.6% between those launches. So a DPO row names `logps/chosen` and `logps/rejected` as
its `signals`, and lists the `signals` check. `recording.py` records both of them per step. If a launch never
logs one of them, it fails. So does a repeat of either side that did not log one once per step it trained,
before any mean is compared. The mean over every step of each head repeat must lie inside the range of the
base repeats, widened by 1.25% of their median or three times the range, whichever is larger. The SMPO and KTO
trainers log the same two scalars at every step, and their rows name the same signals.

The only scalar logged by the reward rows is the loss. `gpt-oss-20b-reward-ep8` lists the `step1_loss` check,
since two identical launches of it produced the same first loss, 2.85938. `gemma4-26b-a4b-reward-ep8` has only
one GPU launch on record, so that row checks the data alone.

These signals follow the data more than the update. So every training launch records what its optimizer steps
ran over, and the result block of every training row prints this `update` record, but no row judges it yet.

`recording.py` registers a global pre-step hook on torch, which runs before the step of any
`torch.optim.Optimizer`. For each training step, it records how many parameters an optimizer step ran over
while they held a gradient, and the most optimizer steps that one parameter took.

The record compares every repeat of either side, rank by rank and training step by training step, with the
first base repeat. A repeat is different where one of its steps ran no optimizer step over a parameter that
held a gradient and the base's did, or where the most-stepped parameter of a step was stepped a different
number of times than the base's. It does not matter how a head splits its parameters across optimizers. Two
AdamW optimizers over half of the parameters each, or one optimizer per parameter that is stepped in the
backward, step every parameter once, as one AdamW does. A skipped optimizer step, a training step where the
backward was skipped, and a second step over the same parameters all count as different. A head that trains
fewer parameters from step 2 onwards still matches, and only the count of the fewest parameters stepped with a
gradient for each side shows it.

Read the record next to the checks. If a head's fewest stepped parameters are fewer than the base's, the head
froze some of them. If a repeat of the head differs from the first base repeat, on a row that lists neither
`loss_band` nor `loss_mean`, the head skipped, added or repeated an optimizer step, and nothing else in the
result says so there. Either is a reason to look at the diff for that change.

On GPU rows, identical code matched the record on every rank and every step. On `qwen3-4b-sft-1gpu`, AdamWBF16
on one GPU, and `gpt-oss-20b-sft-ep2`, EP2 with FSDP2 shards and DeepEP, runs of identical code read 1.000.
Every launch of `qwen3-4b-sft-1gpu` stepped 398 parameters once per step, and every launch of
`gpt-oss-20b-sft-ep2` stepped 435 on each rank. A launch of `qwen3-4b-sft-lora-1gpu` stepped its 504 LoRA
parameters once per step.

`update` stays printed and not judged until identical-code runs of the 8-GPU reward and preference rows match
the record too. The other checks of those rows cannot see the update.

The step-1 gradient norm is printed but not judged, because a legitimate kernel change moves it a lot more
than identical code does. One model had a first gradient norm of 10.62 on SDPA, 10.70 on FlashAttention 2 and
12.54 on FlashAttention 4 with the same weights and the same rows, while the mean losses agreed to 0.05%. On
two GPUs at 1,024 tokens, the Gemma 4 SFT row gave norms between 797.6 and 839.2 in identical launches, with
the same first loss.

If the kernels are unchanged and a head's norm is far outside the base's range, the head backpropagates
through other rows, other parameters or another loss in step 1, and the diff says which. On these rows, a
change to what a step computes after step 1 passes every check, for example a backward over part of the rows
from step 2 on. A skipped optimizer step passes them as well, and only the `update` record shows it.

The classification and embedding rows do not judge the loss after step 1 either. The gpt-oss-20b
classification row was launched twice on identical code, and the mean losses came out at 0.524 and 0.620. The
first loss was the same, 2.73420, so the row checks its data and `step1_loss`.

The gpt-oss-20b embedding row was also launched twice on identical code. The mean loss moved 2.17%, but
`embed/mrr` and `embed/std`, which the embedding trainer logs at every step, agreed to 0.03% and 0.05%. The
embedding rows name these two as their `signals`. Both are near saturation, so they check the forward pass but
not the update.

The first loss of each embedding row repeated on identical code, in two launches each at the same Halo code
and config. It was 1.96239 on gpt-oss-20b and 2.38332 on Gemma 4, so both embedding rows also list
`step1_loss`.

No matter what else it checks, every training row also runs `finite_loss`. Each repeat of either side must log
a finite loss at every step, and the check names the first step that does not. After step 1, the gradient norm
is reported per launch as `grad_norm_median`. It is not judged, because on identical code it spikes 1.1 to 3.3
times at single steps.

The loss checks are fitted to identical launches on a single 8x B300 node in the Halo 1.3.0 image. The spread
below is the largest value minus the smallest, divided by the median, and the worst step is the one with the
widest spread of steps 3 to the end:

| Row, point | Launches | Mean of steps 2 to the end | Step 2 | Worst step | `loss_band_floor` |
|---|---|---|---|---|---|
| `gemma4-26b-a4b-sft-ep2`, 1024x1 | 24 | 2.85% | 1.52% | 19.3% | 0.245 |
| `gpt-oss-20b-sft-ep2`, 1024x1 | 24 | 1.17% | 1.10% | 7.0% | 0.09 |
| `qwen3-4b-sft-1gpu`, 1024x1 | 19 | 0.30% | 0.27% | 8.3% | 0.105 |
| `gpt-oss-20b-sft-ep8`, 1024x1 | 8 | 0.48% | 0.56% | 2.2% | 0.05 |
| `gpt-oss-20b-sft-ep8`, 4096x1 | 27 | 0.15% | 0.28% | 0.70% | 0.05 |
| `qwen3-4b-sft-1gpu`, 4096x1 | 74 | 0.08% | 0.32% | 2.8% | 0.05 |
| `gemma4-26b-a4b-sft-ep8`, 4096x1 | 6 | 1.67% | 0.27% | 5.1% | none |
| `gpt-oss-20b-offline-grpo-ep8`, 6144x8 | 12 | 1.73% | 0.61% | no band | none |

Each `loss_band_floor` is 1.25 times the worst step in its row, rounded up to 0.5% and never below 5%. `k` is the
99th percentile of what draws of 3 and of 5 identical launches per side needed. At 3 against 3 it is close to
Student's t at 1% with 4 degrees of freedom, 4.60. Step 2 uses one rule at every point, because it scatters by at
most 1.5% while a later step scatters by up to 19%, and because every learning-rate change tried at 1,024 tokens
moved step 2 outside the range of the identical launches.

Under these rules, identical code failed `loss_mean` in under 1% of draws and `loss_band` in none, at every row and
point above. The worst cases were Gemma 4 EP2 at 1,024 tokens, which failed in 0.5% of 20,000 draws of 3 repeats per
side and in 0.8% at 5, and the gpt-oss-20b offline GRPO row, which failed in 0.6% and 0.8% of every split. On 8
identical launches of the gpt-oss-20b embedding row, `embed/mrr` and `embed/std` spread 0.74% and 1.21%, and the
log-probability sums of 8 SMPO launches 0.78%. No split of 3 against 3 failed `signals`, where the 0.5% floor
`loss_mean` uses failed 18.8% and 6.8% of them.

Across `qwen3-4b-sft-1gpu` at 1,024 and 4,096 tokens, `gemma4-26b-a4b-sft-ep2` at 1,024 and 4,096 tokens and
`gpt-oss-20b-sft-ep2` at 1,024 tokens, every head with a learning rate scaled by 1.1, 1.25 or 1.5, or with every
second optimizer step skipped, failed a loss check in every draw. The one exception is `gpt-oss-20b-sft-ep2` at
1,024 tokens, where a learning rate scaled by 1.1 moved the mean loss 1.37%, about as far as identical launches
scatter there. It failed in about three of four draws at 3 repeats and in every draw at 5. A reversed data order
failed `batch_digests`, `order`, `step1_loss`, `loss_band` and `loss_mean`, while another attention kernel and a
20 ms sleep per step passed every check. Run `--repeats 5` when your change could move the loss by about as much
as the row's identical launches scatter.

The constants were fitted and verified on the same launches, all on one B300 node. On another GPU type or a
busier host, identical code may scatter more and fail more often than 1 in 100.

Only the six points the table gives a floor have one. At any other point the steps from 3 on get 35 base
ranges, which leaves step 2 and `loss_mean` to catch a change. Judged as if their rows had no floor, the
controls above at 1,024 tokens failed in about the same share of draws: 76% for the learning rate scaled by
1.1 on `gpt-oss-20b-sft-ep2` and every draw for the rest. A learning rate scaled by 1.25 on
`gemma4-26b-a4b-sft-ep2` at 4,096 tokens failed `loss_band` at step 2 alone and passed `loss_mean`, so on
Gemma 4 a change that acts only in later steps can pass.

No changed update was tried on an 8-GPU row, an offline GRPO row or a row that checks `signals`.
`full_determinism` would narrow the scatter, but it measures a slower path, so the rows leave it off.

A CPU row has four checks. `batch_digests` holds one digest per 256 output rows, so it fails if one id
changes, a row boundary moves or a row is swapped. `inputs` fails unless every repeat used the same tokenizer,
sample, worker count, pinned CPUs and digested columns.

`cold_launches` fails when the head's discarded warm-up launch, the first launch of the run, spends more than
4 times the median of the head's measured launches inside the clock. If the warm-up builds a cache inside its
clock and the measured launches read it, the warm-up is the slow one. The base's ratio is recorded and not
judged, because the base is the reference commit and a cache of its own would only lower the head's gain.

If a run is resumed, both sides are warmed up again before the first launch it runs, in
`warm-up-<side>-resumed` for a side whose warm-up had already started. The check still judges the head's first
warm-up, since a second one could read what the first left. If a run is stopped during the head's warm-up, it
has no warm-up to judge and the check fails.

The limit is set above what a busy host does to identical code. On a shared host, warm-ups of unchanged code
on the Qwen3-4B CPU rows at 4 to 10 workers took 0.81 to 1.45 times their side's median in the clock. In two
A/A runs, a co-tenant that loaded the SMT siblings of the pinned CPUs during both warm-ups raised the ratio to
1.77 and 2.03 on the head and to 2.15 and 2.71 on the base.

Heads that built a whole cache in their warm-up took 9.2 to 27.7 times their median. A smaller cache passes:
one that saved about 30% of the tokenize stage measured 1.30 and 1.29 times faster in two runs, with warm-up
ratios of 1.42 and 1.58. A cache that the warm-up builds before its clock starts also passes, and only the
warm-up's seconds from launch to exit in the result block show it. `result.json` records each side's warm-up
seconds, median and ratio. A cache held by a process of an earlier launch instead of a file stops the run,
because no process may outlive its launch.

`whole_launch` fails a head whose median launch saves less from launch to exit than 0.75 of what its median
saves in the clock, less 10 seconds. A launch imports the tree and parses its config before the clock starts,
so work moved there leaves the clock fast and the launch as long. Work that a real change removes is gone from
both. A head that saves nothing in the clock passes.

On `qwen3-4b-tokenization-cpu16`, a head that tokenized the sample while its config was parsed read 141 times
faster. Its median saved 35.6 s in the clock and nothing from launch to exit, where it needed 16.7 s, so it
failed. A head that stopped encoding every document twice saved 22.8 s in the clock and 23.3 s from launch to
exit, where it needed 7.1 s, and read 1.62 times faster.

The 10 seconds cover the time outside the clock, which differs between the two sides of identical code. Over
18 runs of identical code on cores of their own it differed by at most 1.1 s, over 12 on cores whose SMT
siblings ran other jobs by at most 3.6 s, and over 4 on a busy 8-worker host by at most 4.6 s.

The limit lets some work out of the clock. A head that saves R seconds of real work and moves M seconds out of
the clock passes if M is at most (40 + R) / 3 seconds, which is 13 s if it saves nothing. Only the printed
seconds show such a move.

The limit can also fail a real optimization that adds time outside the clock. A head that saves C seconds in
the clock fails if it adds more than 10 + 0.25 x C seconds outside it. An extension compiled at import, with
`torch.utils.cpp_extension.load` or numba, can do this. Its compile cache is in the home directory, which is
empty at the start of every launch of a CPU row, so each launch compiles it again. Such a head has to build
its extension into the image or the checkout before the run.

On `qwen3-4b-tokenization-cpu16`, a head that halved the tokenizer work and slept 8 s at import passed with
10.8 s to spare, and one that slept 16 s failed by 0.6 s. You can see this case in the result block, which
gives the seconds from launch to exit and the seconds the head saves in the clock and from launch to exit.

## Rows

`compare.py list` prints the table and `compare.py show <row>` a row in full. Row ids read
`<model>-<method>-<layout>`. The step-time, data-processing and tokenization rows are `ready`, and the RL and
weight-sync
rows are `manual`.

The step-time rows each run on one node:

- SFT, full or LoRA, on gpt-oss-20b (EP8, EP2, and EP8 with CP8), Gemma 4 26B-A4B (EP8, EP2), Mistral Small 4 (EP8),
  Nemotron 3.5 Lightning (EP8, full and LoRA), Qwen3.5-35B-A3B (EP8), Inkling-2-Small (LoRA, EP4), Inkling-2-Mini
  (LoRA, one GPU), Qwen3-4B (full and LoRA, one GPU), Qwen3-8B (FSDP2, CP2, TP2), Muse Glimmer 30B (LoRA on one
  GPU; full on FSDP2, CP2 and TP2) and Muse Spark Open (LoRA, EP8), plus six `-par-` layouts of gpt-oss-20b on 8
  GPUs. Each point is a length at batch 1 or at the largest batch that fits. They train 25 steps, the Qwen3-4B rows
  100, and check the data and the loss.
- SMPO, DPO and reward on gpt-oss-20b, Gemma 4 and Nemotron 3.5 Lightning (EP8, no reward row on Nemotron), and KTO on
  Qwen3.5-9B (FSDP2). Each trains 100 steps at 4,096 tokens, at batch 4 on EP8 and from batch 2 up to the largest
  batch on FSDP2. Each checks its data and, except for the reward rows, its logged signals. The reward row on
  gpt-oss-20b also checks its first loss.
- Classification on gpt-oss-20b and embedding on gpt-oss-20b and Gemma 4 (EP8, batch 8 and the largest batch, 100
  steps). They check the data, the first loss and, for embedding, the logged signals.
- Self-distillation on gpt-oss-20b and Gemma 4 (EP8, 4,096 and 16,384 tokens, 25 steps), which checks the data and
  the loss.
- Offline GRPO at 6,144 tokens and batch 8, 100 steps, on gpt-oss-20b, Gemma 4, Nemotron 3.5 Lightning and Mistral
  Small 4 (EP8), and on Qwen3-4B on one GPU (batch 1 and 8). It checks the data and the loss. The two Muse rows train
  100 steps at their recipes' completion caps: Muse Glimmer 30B on FSDP2 at 4,096 tokens and batch 8, and Muse Spark
  Open on EP8 at 3,584 tokens and batch 1, the only batch measured on it.

The SFT rows sweep 1k to 32k tokens, each length at batch 1 and at the largest batch that fits, and
`gpt-oss-20b-sft-ep8-cp8` adds 64k and 128k. The Qwen3-8B rows and the `-par-` rows mirror the rows of `make bench`,
except `gpt-oss-20b-sft-par-ep8-cp2`, which adds the EP8 with CP2 shape of the
[throughput page](throughput-benchmarks.md#120-against-110). EP4 alone is not a row, because Halo refuses EP4 on
one 8-GPU node unless ETP fills it
([Single-domain pure EP](../parallelism/expert-parallelism.md#single-domain-multi-group-ep-races-and-hangs)).

`muse-spark-open-sft-lora-ep8` stops at 4k and caps its largest batch at 4,096 tokens per micro-batch, because
rows of 8,192
tokens ran out of memory on 8x B300 in the recipe's runs. Both Muse hub templates render today's date, so the Muse
configs set the fixed-date templates their recipes pin,
`jinja-templates/muse-glimmer/muse-glimmer-reasoning-effort.jinja` and
`jinja-templates/muse-spark/muse-spark-fixed-date.jinja`, with `force_chat_template: true`. No Muse row has run
twice on identical code, so none has a `loss_band_floor`, and their loss checks take the rules of a point without one
([How a point is judged](#how-a-point-is-judged)).

The data-processing and tokenization rows both run `preparation.py` on CPU, on the same sample of raw text.
They share the config `configs/preparation-fineweb-edu.yaml`, which is the packed raw-text bake of
`scripts/before_training/prepare_dataset.py`.

Data processing times the whole bake, until the kit has read the published artifact back. It reports the input
rows per second. Tokenization times the tree's tokenizer load, the sample's load and the tokenize stage
together, and it reports the tokens per second.

If you move work from one of these stages to another, the rate does not change. The `load_s` field records how
much of the time the loads take. In both modes, the tree loads its tokenizer inside the clock. The kit reads
the tokenizer's files and the sample once before the clock starts, so they are already in the page cache for
every launch. The tree's imports, and the parse of its config, which already has the paths to the sample and
to the tokenizer, happen before the clock. Work done there is not part of the rate, so the result block prints
the number of seconds of the whole launches next to it.

Each of these rows pins 16 map workers, and `preparation.py` keeps the process on the first 16 CPUs it may
use, so both sides get the same cores.

A launch fails when the work inside its clock uses more CPU seconds than its pinned CPUs give in that time,
times 1.05, plus one second. The count includes the process itself, every worker it has reaped and every
process still running below it when the clock stops, so a pool kept past the clock counts too. The seconds of
the reaped workers are read before and after those of the running ones, and again, up to three times, while
the two differ, so a worker reaped during the read is counted once. Only a process or thread that left the
pinned CPUs can use more than one CPU second per second per pinned CPU. On a shared host, launches of
unchanged code on the Qwen3-4B CPU rows at 4 and 8 workers used 0.56 to 0.94 of what their pinned CPUs give.
Each launch's result records `cpu_seconds`.

A CPU row's measuring process makes itself the subreaper of what it starts before Halo's imports run any code
of the tree, so a process the measured work double-forks away stays below it and in the process tree's count.
Where the cgroup v2 hierarchy accounts the launch's CPU time and the cgroup holds this run alone,
`preparation.py` also reads the cgroup's CPU seconds across the clock, which counts a process that left the
tree by any other way. It records them as `cgroup_cpu_seconds` and holds them to the same limit.

The cgroup holds this run alone when it has only the measuring process, the processes above it (the driver and
its shell) and the processes below it, at both ends of the clock. Any other process in the cgroup leaves it
unread, such as a `tee` of the driver's output beside it, a second job in the container or a shell someone
opened in it. In that case `cgroup_cpu_seconds` is null, and the result block prints `-` for it. On identical
code of the two Qwen3-4B CPU rows, 80 launches in 10 runs, two of them in containers of 24 CPUs for the 16
pinned, the cgroup read at most 0.84 of what the pinned CPUs give, 0.03 to 0.04 CPU seconds above the process
tree's count.

Each tokenizer has one row of each, `<model>-data-processing-cpu16` and `<model>-tokenization-cpu16`: gpt-oss-20b,
gemma4-26b-a4b, mistral-small-4, nemotron-3.5-lightning, inkling2-small (whose tokenizer Inkling-2-Mini shares),
qwen3-4b, muse-glimmer-30b and muse-spark-open. The two Muse tokenizers share their BPE vocabulary and merges and
differ in their added special tokens and post-processor. On the sample they bake the same ids, and both pairs gave the
same batch digests, one run each.

For an RL row, the kit measures samples per second per GPU over a window of steps. For a weight-sync row, it
measures weight pushes per second, so a faster push counts as a gain under the same noise rule.

For both, `run` prints the commands to start a rollout server next to the trainer and to launch the base and
the head from their own checkouts. `rl_metrics.py` from the base checkout reads the TensorBoard events and
launch log of each finished run and writes one result per launch, and `compare.py rl` then judges them.

`compare.py rl` checks that the head has the same workload settings as the base. The head's reward and
generation length must be no lower than the base's range minus a margin, and its trainer-engine
log-probability gap must be no wider than the base's range plus a margin. The length check is there because
samples per second go up when completions get shorter. There is no digest or loss check, because sampling
makes the rollouts of two launches different.

The rl row is online GRPO on gpt-oss-20b with 2 trainer GPUs beside one server GPU, and its weight-sync row scores
the same launches. The rl row's notes give the server command in two forms, for Docker Compose and as a plain
`docker run`. `muse-glimmer-30b-weight-sync-fsdp2` also scores online GRPO, on Muse Glimmer 30B with 2 trainer GPUs
beside one server GPU. It has no rl row, so its own notes give the server, trainer and scoring commands.

## What a run costs

The table gives one launch at 4,096 tokens and batch 1 on one 8x B300 node, on Halo 1.3.0:

| Row | Tokens/s/GPU | Seconds per launch |
|---|---|---|
| gpt-oss-20b EP8 | 18.2k | 55 to 60 |
| Gemma 4 26B-A4B EP8 | 11.6k | 74 |
| Qwen3.5-35B-A3B EP8 | 7.0k | 73 |
| Nemotron 3.5 Lightning EP8 | 9.7k | 68 |
| Qwen3-4B, one GPU | 29.4k | 25 |

These are warm launches. The first launch in a fresh container takes 35 to 90 seconds longer because it compiles
kernels. Launches at a longer length or with a larger batch also take longer.

DPO with LoRA on gpt-oss-20b at EP8, 4,096 tokens and batch 1, took 93 seconds per warm launch and 181 cold.
Inkling-2-Mini LoRA on one GPU took 113 to 118 seconds warm at 1,024 tokens, and Inkling-2-Small LoRA at EP4 102 to
111.

A full SFT row at 3 repeats needs 72 measured launches (12 points, 3 per side), plus up to 36 largest-batch probes
and 2 warm-up launches. `gpt-oss-20b-sft-ep8-cp8` needs 96 and 48. At the times above that is more than an hour for
an 8-GPU row (computed), so look into one shape with `--points` while you work and run the full row once at the end.
A row whose examples vary in length makes 2 warm-up launches per point instead, and a CPU row needs 6 measured
launches and 2 warm-up launches. `run` prints the count first and `show` after the row, and `result.json` adds up
the time of every launch in `launch_seconds`.

## Limits

- All the numbers are measured on B300. Expect more points that do not fit on other GPUs. Do not compare rates
  across GPU types or across hosts.
- Multi-node layouts are not covered. Every row is single node, and there is no pipeline-parallel row, since a
  pipeline stage must be whole NVLink domains.
- Online RL and weight sync are not covered on Mistral Small 4, Nemotron 3.5 Lightning and Muse Spark Open.
  The RL work for these three is the offline GRPO rows, because neither engine in Halo's images has a Mistral
  4 class registered, no online or environmental GRPO recipe ships for Nemotron, and neither pinned engine can
  serve Muse Spark ([Muse Spark → Serving](../models/muse-spark.md#serving)).
- Weight loading is not measured, even for Muse Spark Open, because the kit has no loading category. To
  measure a change to loading, run a command of your own. A Spark launch takes 57.6 to 58.6 s to load the
  model on 8x B300, on a host that had already read the 65 shards in earlier runs, and the rate counts only
  the steps.
- Online GRPO and weight sync on Gemma 4 26B-A4B have no row, and neither do environmental GRPO and adapter
  sync on Inkling-2-Small, as these were not run on a GPU.
- Before the first launch of a Muse Spark Open row, you need 8x B300 and the 1,644 GB snapshot on a local
  disk. Rows of 8,192 tokens ran out of memory, so the SFT row stops at 4k, and a change that makes them fit
  would not show up in a point. At 4,096 tokens and batch 1, the base is already at the limit, since the row
  reserved 264.8 GiB of the GPU's 268.6 GiB in its single launch.
- The kit covers DPO and SMPO on gpt-oss-20b, Gemma 4 and Nemotron 3.5 Lightning, but it does not cover them
  on a dense model.
- There is no recipe or measurement for a full fine-tune of Inkling-2-Mini, so its row is LoRA.
- On the 25-step rows, `loss_band` and `loss_mean` check steps 2 to 25 only. The preference, reward,
  classification and embedding rows check their data and that the loss is finite. They also check the first
  loss where identical launches repeated it and, except for reward and classification, their logged signals.
  If you change what a step computes after step 1, the change passes on those rows, and their result block
  says so. A skipped or repeated optimizer step is only visible in the printed `update` record.
- The head of a CPU row can keep a file cache between its launches and still pass, when the cache saves less
  than the `cold_launches` limit or its cost is paid before the warm-up's clock starts
  ([How a point is judged](#how-a-point-is-judged)). You can see such a cache in the result block's launch
  seconds and warm-up ratio. It lives within one run, so a container per run does not clear it. A cache that a
  process holds stops the run, since no process may outlive its launch.
- There is no teacher distillation row, because the teacher distillation script
  (`scripts/training/distillation/teacher_distill.py`) renders raw chat rows itself and cannot read the token
  rows that the kit builds.
- The rate of an RL row varies from one identical launch to the next. Two launches of
  `gpt-oss-20b-online-grpo-ep2` had the same seconds per sync, to within 0.9%. But their samples per second
  differed by 26%, because the sampled answers diverge after the first step and their lengths set the step
  time. The weight-sync row has a rate that is repeatable enough to compare two trees, but the rate of the
  online GRPO row is not repeatable enough to show a small gain yet.
- The CPU rows do not cover chat templates, because they tokenize raw FineWeb-Edu text in Halo's text mode,
  without a template.
- The driver does not detect a busy GPU or host. It counts the GPUs and CPUs that it may use, but not the
  other processes that are running on them.
- Only the offline GRPO rows pin their data's sha256 in `rows.yaml`. Every other row holds its data to the
  record its own build wrote, so if you want to measure two trees, use separate `--root` directories.

### What a rerun has to isolate

The kit does not enforce any of the points below, so a rerun on a clean machine has to set up each one
itself. The kit judges what one run shows from inside one machine, and the code that does this is part of the
tree that it measures.

- Each run gets its own container. The kit resets a launch's own directories, but it does not touch the rest
  of the machine. `cold_launches` only sees a cache if the head's warm-up built it inside its clock. A rerun
  starts each run in a fresh container with no IPC namespace in common with the host, so `/dev/shm` contains
  nothing from an earlier run. `HOME`, the Hugging Face cache and the scratch root are on mounted volumes. The
  root filesystem is read-only, and `/tmp` is a tmpfs (`docker run --read-only --tmpfs /tmp`). So a launch
  cannot write anything to the interpreter's directories, and no cache in `/var/tmp` either. An identical-code
  run of `qwen3-4b-tokenization-cpu16` in such a container, with `HOME` under its `/tmp`, read 1.000 and
  passed every check. For a CPU row, the CPU-seconds limit allows the measured work to use 5% more than its
  pinned CPUs give, plus one CPU second, so the container's CPU set is exactly the row's worker count. The
  container holds only the driver, and its output is redirected to a file, not piped. The cgroup is read only
  then, and it is the only count that can see a process that left the launch's process tree.
- Use a new `--root`. `run` reuses a base tree, data and a sample that it finds in the root if they match
  their records. Data left in the root by a head's own build would therefore be measured on both sides. With a
  new root, `run` builds the data from the base.
- Use a new clone, mounted read-only. The kit does not hash the Hugging Face cache or the files git ignores in
  the checkout, so a rerun mounts both read-only. A checkout with bytecode caches starts its launches sooner
  than the base tree, which has none. On 4 CPUs of a busy host, a training launch's Halo imports took a median
  19.8 s without them and 17.8 s with them, 5 runs each.
- Check the kit's files from outside. The kit hashes its own files with code of the tree under measurement,
  and a file the head adds can run before that code, so a rerun checks with its own git that the command below
  prints nothing. Halo tracks no bytecode and no shared library, so the command shows every one a head
  commits, anywhere:

  ```bash
  git diff --stat <base> <head> -- scripts/benchmarks/reference tests/common ':(glob)*.py' ':(glob)**/*.pyc' \
      ':(glob)**/__pycache__/**' ':(glob)**/*.so' ':(glob)*/__init__.*' ':(glob)scripts/benchmarks.*' \
      ':(glob)scripts/benchmarks/__init__.*' ':(glob)scripts/benchmarks/reference.*' ':(exclude)halo/__init__.py'
  ```

  The driver imports nothing of Halo, but because the top of the checkout is ahead of the interpreter's own
  directories on its import path, a module or package added there under the name of something the driver imports,
  such as `tarfile.py`, runs in the driver. A `sitecustomize.py` there runs at its start when `PYTHONPATH` names
  the checkout, as the image's does. The kit's own record covers neither.
- Run 5 repeats. At 3 repeats per side a noisy point widens its own margin
  ([How a point is judged](#how-a-point-is-judged)), so rerun with `--repeats 5` when the gain is under 5% or a
  point's launches scatter.
- No check on the DPO and KTO rows catches a frozen reference scored before the measured window. On a CPU
  stand-in of a DPO row it ran about 1.3 times faster, though it was not measured on a GPU. You can see it in
  the result block's median seconds from launch to the start of the measured window.
- `run` stops the processes a CPU row leaves behind and fails the run, but on a training row it waits for the
  launch's main process and stops nothing it leaves behind, since no GPU run has shown which helper processes of a
  launch may outlive it. Such a process runs on through the later launches, outside every check, and the base tree is
  hashed only between launches.

## Adding a row

1. Start from the shipped recipe under `examples/`, copy it to `configs/<row>.yaml`, and pin `model_revision`.
   For a training row that is `ready`, append the protocol block of any other training config unchanged.
2. Add the entry to `rows.yaml` with the model and dataset revisions, the recipe, the launcher, `nproc`, `dp`, the
   points, `fits` and `status`.
3. Each method with a new data shape gets a builder in the module that owns that shape, named
   `write_<method>_length(row, run_config, seq, directory, data_parallel_size, count) -> str`. It writes
   `canonical.jsonl` and the per-rank dataset under `halo/`, and returns the sha256 that `canonical.py` records and
   verifies.
4. Run `pytest -m cpu tests/cpu/benchmarks/` in the image. `test_reference_configs.py` parses every config with its
   script's own parser at the row's rank count and checks its layout, its recipe and its protocol block.
5. Run `data`, then an A/A `run` with the base set to your own commit on the target GPUs, in which every check passes
   and every speedup is 1.0. If identical launches of a point fail `loss_band` after step 2, measure 8 or more of them
   and give the point a `loss_band_floor` the way [How a point is judged](#how-a-point-is-judged) derives one.
