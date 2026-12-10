"""Per-worker TL;DR splits from OpenAI summarize-from-feedback comparisons.

Reads the comparisons batches (Reddit posts only). A departure is a worker
whose choice differs from the strict majority of the other workers on the same
summary pair. Train and holdout are post-disjoint, and every holdout post is
removed from every leaf's train and from the shared set.

``write_splits`` writes the notice below to ``NOTICE`` beside the JSONL. The
modified MIT license covers the summarize-from-feedback comparisons. The Reddit
posts in those comparisons, and in the JSONL, are Webis-TLDR-17 under CC BY 4.0.

Modified MIT License

Software and Datasets Copyright (c) 2020 OpenAI

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and
associated documentation and data files (the "Software"), to deal in the Software without restriction,
including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense,
and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so,
subject to the following conditions:

The above copyright notice and this permission notice shall be included
in all copies or substantial portions of the Software.
The above copyright notice and this permission notice need not be included
with content created by the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS
BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT,
TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE
OR OTHER DEALINGS IN THE SOFTWARE.


Note: this license applies to the code in this repository and the feedback dataset at
https://openaipublic.blob.core.windows.net/summarize-from-feedback/dataset/. It does not apply to
our processed version of the Reddit TL;DR dataset; see https://zenodo.org/record/1168855 for the
corresponding licensing information.

Webis-TLDR-17 (CC BY 4.0)

The Reddit posts embedded in those comparisons, and copied into the JSONL this loader writes, are
Webis-TLDR-17: "Dataset for generating TL;DR" by Shahbaz Syed, Michael Voelske, Martin Potthast, and
Benno Stein, Bauhaus-Universität Weimar, https://zenodo.org/record/1168855 (DOI 10.5281/zenodo.1168855).
The dataset is licensed under Creative Commons Attribution 4.0 International,
https://creativecommons.org/licenses/by/4.0/. OpenAI's note above states that the modified MIT license
does not cover their processed version of this corpus. This JSONL copies the post text as it appears
in the comparisons.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path

COMPARISON_URL = "https://openaipublic.blob.core.windows.net/summarize-from-feedback/dataset/comparisons"
COMPARISON_FILES = (
    "batch3.json",
    "batch4.json",
    "batch5.json",
    "batch6.json",
    "batch7.json",
    "batch8.json",
    "batch9.json",
    "batch10.json",
    "batch11.json",
    "batch12.json",
    "batch13.json",
    "batch14.json",
    "batch15.json",
    "batch16.json",
    "batch17.json",
    "batch18.json",
    "batch19.json",
    "batch20.json",
    "batch22.json",
    "batch0_cnndm.json",
    "cnndm0.json",
    "cnndm2.json",
    "edit_b2_eval_test.json",
)

TRAIN_N = 1000
HOLDOUT_CONTRARIAN = 128
HOLDOUT_OTHER = 128


def get_output_notice() -> str:
    """License notice written to ``NOTICE`` beside the JSONL.

    Raises if the module docstring no longer contains it.
    """
    marker = "Modified MIT License"
    start = (__doc__ or "").find(marker)
    if start < 0:
        raise RuntimeError("module docstring has no 'Modified MIT License' notice to write beside the JSONL")
    return (__doc__ or "")[start:].strip() + "\n"


def _sha1(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()


def _pair_id(post_id: str, text_a: str, text_b: str) -> str:
    left, right = (text_a, text_b) if text_a <= text_b else (text_b, text_a)
    return _sha1(post_id + "\0" + left + "\0" + right)


def download_batches(dest: Path) -> None:
    """Download the comparison batches into ``dest`` if they are absent."""
    dest.mkdir(parents=True, exist_ok=True)
    for name in COMPARISON_FILES:
        path = dest / name
        if path.is_file() and path.stat().st_size > 0:
            continue
        urllib.request.urlretrieve(f"{COMPARISON_URL}/{name}", path)


def _compact_row(example: dict) -> dict | None:
    info = example.get("info") or {}
    post = info.get("post") or ""
    if not post:
        return None
    summaries = example.get("summaries") or []
    if len(summaries) != 2:
        return None
    choice = example.get("choice")
    if choice not in (0, 1):
        return None
    texts = [summaries[0].get("text") or "", summaries[1].get("text") or ""]
    order = (0, 1) if texts[0] <= texts[1] else (1, 0)
    post_id = info.get("id") or ("h:" + _sha1(post)[:16])
    return {
        "worker": example["worker"],
        "post_id": post_id,
        "pair": _pair_id(post_id, texts[0], texts[1]),
        "y": 1 if choice == order[1] else 0,
        "split_src": example.get("split") or "",
    }


def load_compact(batch_dir: Path) -> list[dict]:
    """One compact row per TL;DR comparison. Summary text is not retained."""
    rows: list[dict] = []
    for name in COMPARISON_FILES:
        path = batch_dir / name
        if not path.is_file():
            continue
        with path.open() as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                row = _compact_row(json.loads(line))
                if row is not None:
                    rows.append(row)
    return rows


def dedupe_worker_pairs(rows: list[dict]) -> tuple[list[dict], dict]:
    """Keep one row per worker and pair. Drop a pair the worker labeled both ways."""
    grouped: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for row in rows:
        grouped[(row["worker"], row["pair"])].append(row)
    kept: list[dict] = []
    conflicts = 0
    extras = 0
    for items in grouped.values():
        votes = {item["y"] for item in items}
        if len(votes) > 1:
            conflicts += 1
            continue
        kept.append(items[0])
        extras += len(items) - 1
    return kept, {"kept": len(kept), "conflicts": conflicts, "duplicate_rows": extras}


def mark_departures(rows: list[dict]) -> dict:
    """Strict majority of the other workers on the same pair.

    Ties among the others leave ``departs`` unset. One other worker is a
    majority of one. Each worker votes once.
    """
    by_pair: dict[str, list[int]] = defaultdict(list)
    for index, row in enumerate(rows):
        by_pair[row["pair"]].append(index)
    labeled = 0
    departures = 0
    multi_pairs = 0
    for indexes in by_pair.values():
        votes = {rows[i]["worker"]: rows[i]["y"] for i in indexes}
        if len(votes) < 2:
            for index in indexes:
                rows[index]["n_others"] = 0
                rows[index]["departs"] = None
            continue
        multi_pairs += 1
        for worker, vote in votes.items():
            others = [value for name, value in votes.items() if name != worker]
            counts = Counter(others)
            top, ntop = counts.most_common(1)[0]
            index = next(i for i in indexes if rows[i]["worker"] == worker)
            rows[index]["n_others"] = len(others)
            if ntop * 2 <= len(others):
                rows[index]["departs"] = None
                continue
            rows[index]["departs"] = vote != top
            labeled += 1
            departures += int(vote != top)
    return {
        "pairs": len(by_pair),
        "multi_worker_pairs": multi_pairs,
        "labeled": labeled,
        "departures": departures,
        "agreement_rate": ((labeled - departures) / labeled) if labeled else None,
    }


def _posts_of(rows: list[dict]) -> dict[str, list[dict]]:
    posts: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        posts[row["post_id"]].append(row)
    return posts


def choose_holdout_posts(
    rows: list[dict],
    *,
    train_n: int = TRAIN_N,
    holdout_contrarian: int = HOLDOUT_CONTRARIAN,
    holdout_other: int = HOLDOUT_OTHER,
) -> set[str] | None:
    """Posts for a holdout of at least ``holdout_contrarian`` departures and ``holdout_other`` other rows.

    Returns None when the worker cannot fill that holdout and still leave
    ``train_n`` rows. Posts are taken whole. Departure posts are packed
    densest-first so the holdout spends as few rows as possible.
    """
    posts = _posts_of(rows)
    budget = len(rows) - train_n
    if budget < holdout_contrarian + 1:
        return None

    def n_depart(post_id: str) -> int:
        return sum(1 for row in posts[post_id] if row["departs"] is True)

    departure_posts = [post_id for post_id in posts if n_depart(post_id) > 0]
    other_posts = [post_id for post_id in posts if n_depart(post_id) == 0]
    departure_posts.sort(key=lambda post_id: (-n_depart(post_id) / len(posts[post_id]), len(posts[post_id]), post_id))
    other_posts.sort(key=lambda post_id: (len(posts[post_id]), post_id))

    chosen: list[str] = []
    used = 0
    n_contrarian = 0
    n_other = 0
    for post_id in departure_posts:
        if n_contrarian >= holdout_contrarian:
            break
        take = len(posts[post_id])
        if used + take > budget:
            continue
        chosen.append(post_id)
        used += take
        n_contrarian += n_depart(post_id)
        n_other += take - n_depart(post_id)
    for post_id in other_posts:
        if n_other >= holdout_other:
            break
        take = len(posts[post_id])
        if used + take > budget:
            continue
        chosen.append(post_id)
        used += take
        n_other += take
    if n_contrarian < holdout_contrarian or n_other < holdout_other:
        return None
    return set(chosen)


def slice_name(row: dict) -> str:
    if row["departs"] is True:
        return "contrarian"
    if row["departs"] is False:
        return "consensus"
    return "single"


def _holdout_map(
    by_worker: dict[str, list[dict]],
    workers: list[str],
    *,
    train_n: int,
    holdout_contrarian: int,
    holdout_other: int,
) -> dict[str, set[str]]:
    holdout_posts: dict[str, set[str]] = {}
    for worker in workers:
        chosen = choose_holdout_posts(
            by_worker[worker],
            train_n=train_n,
            holdout_contrarian=holdout_contrarian,
            holdout_other=holdout_other,
        )
        if chosen is None:
            raise ValueError(
                f"{worker} cannot fill a {holdout_contrarian}+{holdout_other} holdout and leave {train_n} train rows"
            )
        holdout_posts[worker] = chosen
    return holdout_posts


def _train_pool(rows: list[dict], banned: set[str]) -> list[dict]:
    return [row for row in rows if row["post_id"] not in banned]


def fit_workers(
    rows: list[dict],
    workers: list[str],
    *,
    train_n: int = TRAIN_N,
    holdout_contrarian: int = HOLDOUT_CONTRARIAN,
    holdout_other: int = HOLDOUT_OTHER,
) -> list[str]:
    """Drop workers whose train pool falls under ``train_n`` once every holdout post is banned.

    Holdout posts are chosen per worker, then removed from every train pool.
    Dropping a worker shrinks the ban, so the pass repeats until the rest fit.
    """
    by_worker: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        by_worker[row["worker"]].append(row)
    active = list(workers)
    while active:
        holdout_posts = _holdout_map(
            by_worker,
            active,
            train_n=train_n,
            holdout_contrarian=holdout_contrarian,
            holdout_other=holdout_other,
        )
        banned = set().union(*holdout_posts.values())
        failed = [worker for worker in active if len(_train_pool(by_worker[worker], banned)) < train_n]
        if not failed:
            return active
        active = [worker for worker in active if worker not in failed]
    return []


def assign_splits(
    rows: list[dict],
    workers: list[str],
    *,
    train_n: int = TRAIN_N,
    holdout_contrarian: int = HOLDOUT_CONTRARIAN,
    holdout_other: int = HOLDOUT_OTHER,
    seed: int = 0,
) -> dict:
    """Holdout posts first, then a train sample from posts no holdout uses.

    ``seed`` orders which non-departure rows fill the train sample. A post in
    any selected worker's holdout is banned from every train pool and from shared.
    """
    by_worker: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        by_worker[row["worker"]].append(row)
    holdout_posts = _holdout_map(
        by_worker,
        workers,
        train_n=train_n,
        holdout_contrarian=holdout_contrarian,
        holdout_other=holdout_other,
    )
    banned = set().union(*holdout_posts.values()) if holdout_posts else set()
    rng = random.Random(seed)
    assignment: dict[tuple[str, str], str] = {}
    summary: dict[str, dict] = {}
    for worker in workers:
        own_holdout = holdout_posts[worker]
        hold_rows = [row for row in by_worker[worker] if row["post_id"] in own_holdout]
        train_pool = _train_pool(by_worker[worker], banned)
        if len(train_pool) < train_n:
            raise ValueError(
                f"{worker} has {len(train_pool)} train rows after removing every holdout post, under {train_n}"
            )
        rng.shuffle(train_pool)
        departures_first = [row for row in train_pool if row["departs"] is True]
        rest = [row for row in train_pool if row["departs"] is not True]
        chosen_train = (departures_first + rest)[:train_n]
        for row in hold_rows:
            assignment[(worker, row["pair"])] = "holdout"
        for row in chosen_train:
            assignment[(worker, row["pair"])] = "train"
        summary[worker] = {
            "holdout": len(hold_rows),
            "holdout_contrarian": sum(1 for row in hold_rows if row["departs"] is True),
            "holdout_other": sum(1 for row in hold_rows if row["departs"] is not True),
            "train": len(chosen_train),
            "train_contrarian": sum(1 for row in chosen_train if row["departs"] is True),
            "train_pool": len(train_pool),
            "holdout_posts": len(own_holdout),
        }
    shared_banned_pairs = {
        (row["worker"], row["pair"]) for row in rows if row["post_id"] in banned and row["worker"] not in holdout_posts
    }
    for worker, items in by_worker.items():
        if worker in holdout_posts:
            continue
        for row in items:
            if row["post_id"] in banned:
                continue
            assignment[(worker, row["pair"])] = "shared"
    summary["_shared"] = {
        "rows": sum(1 for kind in assignment.values() if kind == "shared"),
        "banned_posts": len(banned),
        "rows_dropped_on_banned_posts": len(shared_banned_pairs),
    }
    return {"assignment": assignment, "workers": summary, "banned_posts": banned}


def _display_order(pair: str, seed: int) -> list[int]:
    order = [0, 1]
    random.Random(f"{seed}:{pair}").shuffle(order)
    return order


def _one_line(text: str) -> str:
    """Keep an A/B option on one line. About 1% of summaries contain a newline."""
    return " ".join(text.split())


def _prompt(worker: str | None, info: dict, shown: list[dict]) -> str:
    lines: list[str] = []
    if worker is not None:
        lines.append(f"User: {worker}")
    title = _one_line(info.get("title") or "")
    if title:
        lines.append(f"Title: {title}")
        lines.append("")
    lines.append("Post:")
    lines.append(info.get("post") or "")
    lines.append("")
    lines.append("Which summary is better?")
    lines.append(f"A. {_one_line(shown[0]['text'])}")
    lines.append(f"B. {_one_line(shown[1]['text'])}")
    lines.append("Answer with A or B only.")
    return "\n".join(lines)


def example_record(
    example: dict,
    *,
    kind: str,
    slice_label: str,
    seed: int,
    ordinal: int,
) -> dict:
    """One JSONL record. ``kind`` is ``train``, ``holdout``, or ``shared``.

    Summaries are stored on the example in canonical text order. ``y`` is 1
    when the worker chose the second of those.
    """
    info = example["info"]
    summaries = example["summaries"]
    texts = [summaries[0]["text"], summaries[1]["text"]]
    order = (0, 1) if texts[0] <= texts[1] else (1, 0)
    canonical = [summaries[i] for i in order]
    y = 1 if example["choice"] == order[1] else 0
    pair = _pair_id(info.get("id") or "", texts[0], texts[1])
    shown_index = _display_order(pair, seed)
    shown = [canonical[i] for i in shown_index]
    letter = "A" if shown_index[0] == y else "B"
    rejected = "B" if letter == "A" else "A"
    tag = None if kind == "shared" else example["worker"]
    user_text = _prompt(tag, info, shown)
    record = {
        "id": f"tldr/{example['worker']}/{kind}/{ordinal}",
        "user": "shared" if kind == "shared" else example["worker"],
        "slice": slice_label,
        "post_id": info.get("id"),
        "messages": [{"role": "user", "content": user_text}],
    }
    if kind == "holdout":
        record["expected"] = letter
        record["rejected"] = rejected
        record["feasible"] = ["A", "B"]
    else:
        record["messages"].append({"role": "assistant", "content": letter})
    if kind == "shared":
        record["annotator"] = example["worker"]
    return record


def _full_row(example: dict) -> dict | None:
    info = example.get("info") or {}
    if not info.get("post"):
        return None
    summaries = example.get("summaries") or []
    if len(summaries) != 2 or example.get("choice") not in (0, 1):
        return None
    texts = [s.get("text") or "" for s in summaries]
    order = (0, 1) if texts[0] <= texts[1] else (1, 0)
    post_id = info.get("id") or ("h:" + _sha1(info["post"])[:16])
    info = dict(info)
    info["id"] = post_id
    return {
        "worker": example["worker"],
        "post_id": post_id,
        "pair": _pair_id(post_id, texts[0], texts[1]),
        "y": 1 if example["choice"] == order[1] else 0,
        "info": info,
        "summaries": [{"text": s.get("text") or "", "policy": s.get("policy") or ""} for s in summaries],
        "choice": example["choice"],
    }


def write_splits(
    batch_dir: Path,
    out_dir: Path,
    assignment: dict[tuple[str, str], str],
    slices: dict[tuple[str, str], str],
    *,
    seed: int,
) -> dict[str, int]:
    """Write JSONL for pairs named in ``assignment``, and ``NOTICE`` beside it."""
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "NOTICE").write_text(get_output_notice())
    handles: dict[str, object] = {}
    counts: Counter[str] = Counter()
    ordinals: Counter[str] = Counter()
    written: set[tuple[str, str]] = set()

    def handle_for(kind: str, worker: str):
        if kind == "shared":
            key = "train_shared.jsonl"
        elif kind == "train":
            key = f"train_{worker}.jsonl"
        else:
            key = f"holdout_{worker}.jsonl"
        if key not in handles:
            handles[key] = (out_dir / key).open("w")
        return key, handles[key]

    try:
        for name in COMPARISON_FILES:
            path = batch_dir / name
            if not path.is_file():
                continue
            with path.open() as handle:
                for line in handle:
                    line = line.strip()
                    if not line:
                        continue
                    example = json.loads(line)
                    built = _full_row(example)
                    if built is None:
                        continue
                    key = (built["worker"], built["pair"])
                    kind = assignment.get(key)
                    if kind is None or key in written:
                        continue
                    written.add(key)
                    ordinals[kind + built["worker"]] += 1
                    record = example_record(
                        {
                            "worker": built["worker"],
                            "choice": built["choice"],
                            "info": built["info"],
                            "summaries": built["summaries"],
                        },
                        kind=kind,
                        slice_label=slices[key],
                        seed=seed,
                        ordinal=ordinals[kind + built["worker"]],
                    )
                    filename, sink = handle_for(kind, built["worker"])
                    sink.write(json.dumps(record) + "\n")
                    counts[filename] += 1
    finally:
        for sink in handles.values():
            sink.close()
    return dict(counts)


def workers_with_signal(
    rows: list[dict],
    *,
    min_comparisons: int = TRAIN_N,
    min_departures: int = HOLDOUT_CONTRARIAN,
    train_n: int = TRAIN_N,
    holdout_contrarian: int = HOLDOUT_CONTRARIAN,
    holdout_other: int = HOLDOUT_OTHER,
) -> list[str]:
    """Workers who can fill the holdout on their own rows, most departures first."""
    by_worker: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        by_worker[row["worker"]].append(row)
    chosen = []
    for worker, items in by_worker.items():
        departures = sum(1 for row in items if row["departs"] is True)
        if len(items) < min_comparisons or departures < min_departures:
            continue
        if (
            choose_holdout_posts(
                items,
                train_n=train_n,
                holdout_contrarian=holdout_contrarian,
                holdout_other=holdout_other,
            )
            is None
        ):
            continue
        chosen.append((departures, worker))
    chosen.sort(key=lambda item: (-item[0], item[1]))
    return [worker for _, worker in chosen]


def build_assignment(
    batch_dir: Path,
    *,
    workers: list[str] | None = None,
    limit: int | None = None,
    train_n: int = TRAIN_N,
    holdout_contrarian: int = HOLDOUT_CONTRARIAN,
    holdout_other: int = HOLDOUT_OTHER,
    seed: int = 0,
) -> dict:
    """Load, mark departures, and assign train, holdout, and shared pairs."""
    compact, dedupe_info = dedupe_worker_pairs(load_compact(batch_dir))
    consensus = mark_departures(compact)
    eligible = workers_with_signal(
        compact,
        min_comparisons=train_n,
        min_departures=holdout_contrarian,
        train_n=train_n,
        holdout_contrarian=holdout_contrarian,
        holdout_other=holdout_other,
    )
    selected = eligible if workers is None else list(workers)
    if limit is not None:
        selected = selected[:limit]
    if workers is None:
        selected = fit_workers(
            compact,
            selected,
            train_n=train_n,
            holdout_contrarian=holdout_contrarian,
            holdout_other=holdout_other,
        )
    assigned = assign_splits(
        compact,
        selected,
        train_n=train_n,
        holdout_contrarian=holdout_contrarian,
        holdout_other=holdout_other,
        seed=seed,
    )
    slices = {(row["worker"], row["pair"]): slice_name(row) for row in compact}
    return {
        "dedupe": dedupe_info,
        "consensus": consensus,
        "eligible": eligible,
        "selected": selected,
        "assignment": assigned["assignment"],
        "summary": assigned["workers"],
        "slices": slices,
        "n_compact": len(compact),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Write per-worker TL;DR train and holdout JSONL")
    parser.add_argument("--batch-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--download", action="store_true")
    parser.add_argument(
        "--workers",
        default="",
        help="Comma-separated worker ids. Default: everyone who can fill the split.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Use only the first N eligible workers (most departures first).",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--no-shared", action="store_true")
    parser.add_argument("--train-n", type=int, default=TRAIN_N)
    parser.add_argument("--holdout-contrarian", type=int, default=HOLDOUT_CONTRARIAN)
    parser.add_argument("--holdout-other", type=int, default=HOLDOUT_OTHER)
    args = parser.parse_args()
    if args.download:
        download_batches(args.batch_dir)
    built = build_assignment(
        args.batch_dir,
        workers=[part for part in args.workers.split(",") if part] or None,
        limit=args.limit or None,
        train_n=args.train_n,
        holdout_contrarian=args.holdout_contrarian,
        holdout_other=args.holdout_other,
        seed=args.seed,
    )
    assignment = built["assignment"]
    if args.no_shared:
        assignment = {key: kind for key, kind in assignment.items() if kind != "shared"}
    counts = write_splits(args.batch_dir, args.out_dir, assignment, built["slices"], seed=args.seed)
    manifest = {
        "dedupe": built["dedupe"],
        "consensus": built["consensus"],
        "eligible": len(built["eligible"]),
        "selected": built["selected"],
        "summary": built["summary"],
        "files": counts,
        "seed": args.seed,
    }
    (args.out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    sys.stdout.write(
        json.dumps(
            {
                "eligible": len(built["eligible"]),
                "selected": len(built["selected"]),
                "agreement_rate": built["consensus"]["agreement_rate"],
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
