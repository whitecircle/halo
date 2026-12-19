"""Report the mean score of written responses, counting each post once."""

import argparse
import json
from pathlib import Path

from halo.entrypoints.response_scores import record_scores
from halo.entrypoints.run_store import RunStore, default_store_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", type=Path, required=True)
    parser.add_argument("--store", type=Path, default=default_store_path())
    args = parser.parse_args()
    store = RunStore(args.store)
    run = store.start_run("score_posts")
    try:
        summary = record_scores(store, run.id, args.cases)
        store.finish_run(run.id, meta_update=summary)
    except Exception:
        store.finish_run(run.id, status="failed")
        raise
    finally:
        store.close()
    print(json.dumps({"run_id": run.id, **summary}))


if __name__ == "__main__":
    main()
