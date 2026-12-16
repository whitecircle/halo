"""EGGROLL on the two-room TextWorld quest.

Reimplemented from Sarkar et al., arXiv:2511.16652v2. No code is taken from the
EGGROLL or eggroll-vllm repositories.

The perturbation and the parameter step are Algorithm 1 and Equation 18.
Equation 16 is the low-rank score estimate, Equation 17 is the Gaussian
approximate score, and the factor 1/sigma in Equation 16 is absorbed into the
learning rate, as the paper states after Equation 18. The scalar that
multiplies each perturbation is the Section 6.3 score, Equation 31, on the
single quest return.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

_REPO = Path(__file__).resolve().parents[4]
_PERS_SRC = Path(__file__).resolve().parents[2]
for _path in (_REPO, _PERS_SRC, Path("/pkg/src")):
    if _path.is_dir() and str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

import torch  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

from halo_pers.envs.decision_states import DecisionCapture, boot_qwen_bridge  # noqa: E402
from halo_pers.envs.textworld_rollout import sample_command  # noqa: E402
from halo_pers.envs.textworld_two_room import normalize_command, run_episode  # noqa: E402

PUBLISHED_POPULATIONS = (256, 2048)
PUBLISHED_RANK = 1
PUBLISHED_SIGMA = 1e-3
PUBLISHED_ALPHA = 1e-3
MODEL_ID = "Qwen/Qwen3-0.6B"
MODEL_REVISION = "c1899de289a04d12100db370d81485cdf75e47ca"
EVAL_SEEDS = (10, 11)
EVAL_ROLLOUT_BASE = 1000
TEMPERATURE = 0.7


def emit(text: str) -> None:
    sys.stdout.write(text + "\n")
    sys.stdout.flush()


def population_variance(values: list[float]) -> float:
    """Mean squared deviation from the mean. Empty input is refused."""
    count = len(values)
    if count < 1:
        raise ValueError("population_variance needs at least one return.")
    mean = sum(values) / count
    return sum((value - mean) ** 2 for value in values) / count


def equation_31_fitness(returns: list[float]) -> tuple[list[float], float]:
    """Equation 31 with one quest.

    The paper's global scale is one number for the whole score matrix. With one
    quest that number is the population standard deviation of these returns.
    A zero scale leaves every fitness at 0, so Equation 18 adds nothing.
    """
    variance = population_variance(returns)
    if variance == 0.0:
        return [0.0] * len(returns), 0.0
    scale = math.sqrt(variance)
    mean = sum(returns) / len(returns)
    return [(value - mean) / scale for value in returns], scale


def matmul(left: list[list[float]], right: list[list[float]]) -> list[list[float]]:
    rows = len(left)
    inner = len(right)
    cols = len(right[0]) if inner else 0
    out = [[0.0] * cols for _ in range(rows)]
    for i in range(rows):
        for k in range(inner):
            term = left[i][k]
            if term == 0.0:
                continue
            for j in range(cols):
                out[i][j] += term * right[k][j]
    return out


def transpose(matrix: list[list[float]]) -> list[list[float]]:
    return [list(column) for column in zip(*matrix, strict=True)]


def eggroll_sum(factors: list[tuple[list[list[float]], list[list[float]]]], fitness: list[float], rank: int):
    """Sum over i of fitness_i * E_i, with E = A B^T / sqrt(rank). Equation 18's sum, before alpha/N."""
    scale = 1.0 / math.sqrt(rank)
    total = None
    for (factor_a, factor_b), weight in zip(factors, fitness, strict=True):
        outer = matmul(factor_a, transpose(factor_b))
        scaled = [[weight * scale * value for value in row] for row in outer]
        if total is None:
            total = scaled
            continue
        total = [[a + b for a, b in zip(left, right, strict=True)] for left, right in zip(total, scaled, strict=True)]
    return total


def pure_self_check() -> dict:
    """Closed-form check of Equations 18 and 31. No torch and no model."""
    fitness, scale = equation_31_fitness([0.0, 3.0])
    if abs(scale - 1.5) > 1e-12 or abs(fitness[0] + 1.0) > 1e-12 or abs(fitness[1] - 1.0) > 1e-12:
        raise RuntimeError(f"Equation 31 self-check failed for returns [0, 3]: fitness={fitness}, scale={scale}.")
    fitness_four, scale_four = equation_31_fitness([0.0, 0.0, 0.0, 3.0])
    if abs(scale_four**2 - 1.6875) > 1e-12:
        raise RuntimeError(f"Equation 31 variance for [0, 0, 0, 3] is {scale_four**2}, expected 1.6875.")
    if abs(fitness_four[3] - 2.25 / scale_four) > 1e-12:
        raise RuntimeError(f"Equation 31 fitness for [0, 0, 0, 3] is {fitness_four}.")
    factors = [
        ([[1.0], [0.0]], [[1.0], [0.0], [0.0]]),
        ([[0.0], [1.0]], [[0.0], [1.0], [0.0]]),
    ]
    summed = eggroll_sum(factors, fitness, rank=1)
    alpha = PUBLISHED_ALPHA
    population = 2
    delta = [[alpha / population * value for value in row] for row in summed]
    expected = [[-0.0005, 0.0, 0.0], [0.0, 0.0005, 0.0]]
    for left, right in zip(delta, expected, strict=True):
        for got, want in zip(left, right, strict=True):
            if abs(got - want) > 1e-12:
                raise RuntimeError(f"Equation 18 self-check produced {delta}, expected {expected}.")
    tied, tied_scale = equation_31_fitness([1.0, 1.0, 1.0])
    if tied != [0.0, 0.0, 0.0] or tied_scale != 0.0:
        raise RuntimeError(f"A tied population must not move the weights, got {tied}, scale {tied_scale}.")
    return {
        "equation_31_variance_0_0_0_3": scale_four**2,
        "equation_18_delta": delta,
        "status": "passed",
    }


def torch_self_check() -> None:
    """The tensor step matches the closed form, including the rank-1 grouped product."""
    pure_self_check()
    fitness, _scale = equation_31_fitness([0.0, 3.0])
    factors = [
        (torch.tensor([[1.0], [0.0]]), torch.tensor([[1.0], [0.0], [0.0]])),
        (torch.tensor([[0.0], [1.0]]), torch.tensor([[0.0], [1.0], [0.0]])),
    ]
    delta = equation_18_update(factors, fitness, rank=1, alpha=PUBLISHED_ALPHA)
    expected = torch.tensor([[-0.0005, 0.0, 0.0], [0.0, 0.0005, 0.0]])
    if not torch.allclose(delta, expected):
        raise RuntimeError(f"torch Equation 18 update is {delta.tolist()}, expected {expected.tolist()}.")
    stacked_a = torch.stack([factor[0][:, 0] for factor in factors])
    stacked_b = torch.stack([factor[1][:, 0] for factor in factors])
    weights = torch.tensor(fitness)
    grouped = (stacked_a * weights[:, None]).T @ stacked_b
    explicit = torch.zeros(2, 3)
    for (factor_a, factor_b), weight in zip(factors, fitness, strict=True):
        explicit = explicit + weight * (factor_a @ factor_b.T)
    if not torch.allclose(grouped, explicit):
        raise RuntimeError("Rank-1 grouped sum does not match the explicit sum of f E.")


def equation_18_update(factors, fitness: list[float], rank: int, alpha: float):
    """M's increment: alpha/N * sum_i E_i f_i. 1/sigma is already inside alpha.

    Rank 1 is the grouped product (diag(f) A)^T B from Section 4.2, summed across
    the r columns and scaled by 1/sqrt(r). That is the same sum as adding the
    outer products one member at a time.
    """
    count = len(factors)
    if count < 1 or count != len(fitness):
        raise ValueError(f"Equation 18 needs one fitness per perturbation, got {count} and {len(fitness)}.")
    scale = 1.0 / math.sqrt(rank)
    stacked_a = torch.stack([factor_a for factor_a, _factor_b in factors], dim=0)
    stacked_b = torch.stack([factor_b for _factor_a, factor_b in factors], dim=0)
    weights = torch.tensor(fitness, device=stacked_a.device, dtype=stacked_a.dtype)
    total = None
    for column in range(rank):
        term = (stacked_a[:, :, column] * weights[:, None]).T @ stacked_b[:, :, column]
        total = term if total is None else total + term
    return total * (scale * alpha / count)


def linear_weights(model) -> dict:
    """Every floating linear map. Biases and embeddings are not matrix parameters of Algorithm 1."""
    selected = {}
    for name, module in model.named_modules():
        if isinstance(module, torch.nn.Linear) and module.weight is not None and module.weight.ndim == 2:
            selected[f"{name}.weight"] = module.weight
    if not selected:
        raise RuntimeError("EGGROLL found no 2D linear weights to update.")
    return dict(sorted(selected.items()))


def sample_factors(weight, rank: int, generator) -> tuple:
    out_features, in_features = weight.shape
    factor_a = torch.randn(out_features, rank, generator=generator, dtype=torch.float32)
    factor_b = torch.randn(in_features, rank, generator=generator, dtype=torch.float32)
    return factor_a, factor_b


def apply_sigma_e(weights, factors_by_name, rank: int, sigma: float) -> dict:
    """Add sigma * E in place and return the deltas so the caller can subtract them."""
    scale = sigma / math.sqrt(rank)
    deltas = {}
    for name, weight in weights.items():
        factor_a, factor_b = factors_by_name[name]
        delta = scale * (factor_a.to(weight.device, weight.dtype) @ factor_b.to(weight.device, weight.dtype).T)
        weight.add_(delta)
        deltas[name] = delta
    return deltas


def restore_weights(weights, deltas) -> None:
    for name, weight in weights.items():
        weight.sub_(deltas[name])


def noise_seed(step: int, index: int) -> int:
    """One stream per (step, member). The step sits in the high 32 bits."""
    if step < 0 or index < 0:
        raise ValueError(f"noise_seed needs non-negative step and index, got {step}, {index}.")
    return (step << 32) + index


def draw_population_factors(weights, rank: int, step: int, population: int) -> list[dict]:
    drawn = []
    for index in range(population):
        generator = torch.Generator(device="cpu")
        generator.manual_seed(noise_seed(step, index))
        drawn.append({name: sample_factors(weight, rank, generator) for name, weight in weights.items()})
    return drawn


def apply_equation_18(weights, drawn: list[dict], fitness: list[float], rank: int, alpha: float) -> float:
    """Add Equation 18 to every selected matrix. Returns the Frobenius norm of the whole step.

    The sum stays on the weight's device. One accumulator is kept per matrix, so the
    population of rank-1 factors is never expanded into N full matrices at once.
    """
    squared = 0.0
    for name, weight in weights.items():
        factors = []
        for member in drawn:
            factor_a, factor_b = member[name]
            factors.append((factor_a.to(weight.device, weight.dtype), factor_b.to(weight.device, weight.dtype)))
        delta = equation_18_update(factors, fitness, rank, alpha)
        weight.add_(delta)
        squared += float(delta.float().pow(2).sum().item())
    return math.sqrt(squared)


def weight_l2(weights, reference) -> float:
    squared = 0.0
    for name, weight in weights.items():
        squared += float((weight.detach() - reference[name]).float().pow(2).sum().item())
    return math.sqrt(squared)


def load_model():
    if not torch.cuda.is_available():
        raise RuntimeError("This run needs cuda, and torch.cuda.is_available() is false.")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=MODEL_REVISION, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        revision=MODEL_REVISION,
        torch_dtype=torch.float32,
        local_files_only=True,
    )
    model.to(torch.device("cuda"))
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model, tokenizer


def play(model, tokenizer, env_seed: int, gen_seed: int, trace: list | None, capture=None):
    commands = []

    def command_fn(observation: str, step: int) -> str:
        text = sample_command(
            model,
            tokenizer,
            observation,
            seed=gen_seed + step * 9973,
            temperature=TEMPERATURE,
        )
        command = normalize_command(text)
        if capture is not None:
            capture.record(tokenizer, observation, commands, step, command)
        commands.append(command)
        return text

    score = int(run_episode(command_fn, seed=env_seed))
    if trace is not None:
        trace.append({"env_seed": env_seed, "gen_seed": gen_seed, "score": score, "commands": commands})
    return score


def eval_score(model, tokenizer, trace: list | None, capture=None, step: int = 0) -> float:
    if capture is not None:
        capture.bind(split="eval", step=step, member=-1)
    total = 0.0
    for index, env_seed in enumerate(EVAL_SEEDS):
        total += play(model, tokenizer, env_seed, EVAL_ROLLOUT_BASE + index, trace, capture)
    return total / len(EVAL_SEEDS)


def train_return(model, tokenizer, step: int, capture=None, member: int = -1) -> float:
    """One quest at the shared training seed. The same seed is used for every member of the step."""
    if capture is not None:
        capture.bind(split="train", step=step, member=member)
    return float(play(model, tokenizer, 10000 + step, 50000 + step, None, capture))


def matrix_report(weights) -> dict:
    shapes = {name: list(weight.shape) for name, weight in weights.items()}
    narrow = max(min(shape) for shape in shapes.values())
    return {"count": len(shapes), "narrowest_wide_side": narrow, "shapes": shapes}


def write_payload(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n")


def save_finished_weights(model, tokenizer, directory: Path) -> None:
    """Write the model and tokenizer from this run so a later process can load them."""
    directory.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(directory)
    tokenizer.save_pretrained(directory)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("pure", "probe", "train"), required=True)
    parser.add_argument("--population", type=int, default=64)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--rank", type=int, default=PUBLISHED_RANK)
    parser.add_argument("--sigma", type=float, default=PUBLISHED_SIGMA)
    parser.add_argument("--alpha", type=float, default=PUBLISHED_ALPHA)
    parser.add_argument("--output", type=Path, default=Path("/tmp/eggroll_textworld.json"))
    parser.add_argument("--weights-dir", type=Path, default=None)
    parser.add_argument("--deadline-seconds", type=float, default=0.0)
    parser.add_argument(
        "--capture-dir",
        type=Path,
        default=None,
        help="Write TransformerLens residual stacks at each command's decision token. Omit to leave capture off.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    checked = pure_self_check()
    if args.mode == "pure":
        write_payload(args.output, checked)
        emit(json.dumps(checked))
        return 0
    if args.population < 2 or args.steps < 1 or args.rank < 1:
        raise ValueError(
            f"population >= 2, steps >= 1, rank >= 1 are required, got {args.population}, {args.steps}, {args.rank}."
        )
    if not args.sigma > 0 or not args.alpha > 0:
        raise ValueError(f"sigma and alpha must be positive, got {args.sigma}, {args.alpha}.")

    torch_self_check()
    started = time.perf_counter()
    deadline = started + args.deadline_seconds if args.deadline_seconds > 0 else None
    model, tokenizer = load_model()
    capture = None
    if args.capture_dir is not None:
        bridge = boot_qwen_bridge(model, tokenizer, MODEL_ID, MODEL_REVISION)
        capture = DecisionCapture(bridge, args.capture_dir, next(model.parameters()).device)
    weights = linear_weights(model)
    reference = {name: weight.detach().clone() for name, weight in weights.items()}
    device = torch.device("cuda")
    base = {
        "paper": "arXiv:2511.16652v2",
        "equations": ["16", "17", "18", "31", "Algorithm 1"],
        "model": MODEL_ID,
        "model_revision": MODEL_REVISION,
        "device": str(next(model.parameters()).device),
        "gpu_name": torch.cuda.get_device_name(device),
        "dtype": "float32",
        "rank": args.rank,
        "sigma": args.sigma,
        "alpha": args.alpha,
        "temperature": TEMPERATURE,
        "eval_seeds": list(EVAL_SEEDS),
        "eval_rollout_base": EVAL_ROLLOUT_BASE,
        "published_populations": list(PUBLISHED_POPULATIONS),
        "capture_dir": None if args.capture_dir is None else str(args.capture_dir),
        "weights_dir": None if args.weights_dir is None else str(args.weights_dir),
        "self_check": checked,
        "matrices": matrix_report(weights),
    }
    emit(
        json.dumps(
            {
                "event": "loaded",
                "gpu_name": base["gpu_name"],
                "device": base["device"],
                "matrix_count": base["matrices"]["count"],
                "narrowest_wide_side": base["matrices"]["narrowest_wide_side"],
            }
        )
    )

    if args.mode == "probe":
        warmup_clock = time.perf_counter()
        warmup_return = train_return(model, tokenizer, step=0, capture=capture, member=-1)
        warmup_seconds = time.perf_counter() - warmup_clock
        timed = []
        clock = time.perf_counter()
        for _ in range(2):
            timed.append(train_return(model, tokenizer, step=1, capture=capture, member=-1))
        seconds = (time.perf_counter() - clock) / len(timed)
        traces = []
        score = eval_score(model, tokenizer, traces, capture, step=0)
        payload = {
            **base,
            "mode": "probe",
            "warmup_seconds": warmup_seconds,
            "warmup_return": warmup_return,
            "seconds_per_episode": seconds,
            "probe_train_returns": timed,
            "start_score": score,
            "start_trace": traces,
            "elapsed_seconds": time.perf_counter() - started,
        }
        write_payload(args.output, payload)
        emit(json.dumps({"event": "probe", "seconds_per_episode": seconds, "start_score": score}))
        return 0

    traces = []
    start_score = eval_score(model, tokenizer, traces, capture, step=0)
    score = start_score
    history = []
    emit(json.dumps({"event": "start", "score": start_score, "trace": traces}))
    stopped = None
    for step in range(1, args.steps + 1):
        if deadline is not None and history:
            remaining = deadline - time.perf_counter()
            needed = history[-1]["seconds"] * 1.25
            if remaining < needed:
                stopped = f"deadline with {remaining:.1f}s left and the last step took {history[-1]['seconds']:.1f}s"
                break
        step_clock = time.perf_counter()
        drawn = draw_population_factors(weights, args.rank, step, args.population)
        returns = []
        for index, factors_by_name in enumerate(drawn):
            with torch.no_grad():
                deltas = apply_sigma_e(weights, factors_by_name, args.rank, args.sigma)
                try:
                    member_return = train_return(model, tokenizer, step, capture=capture, member=index)
                finally:
                    restore_weights(weights, deltas)
            returns.append(member_return)
            emit(json.dumps({"event": "member", "step": step, "index": index, "return": member_return}))
        fitness, scale = equation_31_fitness(returns)
        with torch.no_grad():
            step_l2 = apply_equation_18(weights, drawn, fitness, args.rank, args.alpha) if scale > 0 else 0.0
        eval_trace = []
        score = eval_score(model, tokenizer, eval_trace, capture, step=step)
        entry = {
            "step": step,
            "returns": returns,
            "fitness": fitness,
            "scale": scale,
            "update": "applied" if scale > 0 else "tied",
            "update_l2": step_l2,
            "eval": score,
            "eval_trace": eval_trace,
            "distance_l2": weight_l2(weights, reference),
            "seconds": time.perf_counter() - step_clock,
        }
        history.append(entry)
        payload = {
            **base,
            "mode": "train",
            "population": args.population,
            "steps_requested": args.steps,
            "steps_completed": len(history),
            "stopped": stopped,
            "start_score": start_score,
            "start_trace": traces,
            "final_score": score,
            "history": history,
            "elapsed_seconds": time.perf_counter() - started,
        }
        write_payload(args.output, payload)
        emit(
            json.dumps(
                {
                    "event": "step",
                    "step": step,
                    "returns": returns,
                    "eval": score,
                    "update": entry["update"],
                    "update_l2": step_l2,
                    "seconds": entry["seconds"],
                }
            )
        )
    payload = (
        json.loads(args.output.read_text())
        if history
        else {
            **base,
            "mode": "train",
            "population": args.population,
            "steps_requested": args.steps,
            "steps_completed": 0,
            "start_score": float(sum(item["score"] for item in traces) / len(traces)),
            "start_trace": traces,
            "final_score": float(sum(item["score"] for item in traces) / len(traces)),
            "history": [],
        }
    )
    payload["stopped"] = stopped
    payload["elapsed_seconds"] = time.perf_counter() - started
    payload["final_score"] = score
    if args.weights_dir is not None:
        save_finished_weights(model, tokenizer, args.weights_dir)
        payload["weights_dir"] = str(args.weights_dir)
    write_payload(args.output, payload)
    emit(
        json.dumps(
            {
                "event": "done",
                "start_score": payload["start_score"],
                "final_score": score,
                "stopped": stopped,
                "weights_dir": payload.get("weights_dir"),
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
