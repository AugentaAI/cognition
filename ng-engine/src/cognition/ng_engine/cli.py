"""JSON/file adapter for cognition.ng_engine.application.run_job."""
from __future__ import annotations
import argparse
import json
import sys
from .application import run_job

def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="NG neurogenesis pass (evolve prior snapshot).")
    ap.add_argument("--job", help="path to job JSON (default: stdin)")
    ap.add_argument("--out", help="path to write result JSON (default: stdout)")
    ap.add_argument("--snapshot-out", dest="snapshot_out",
                    help="path to write the snapshot as its own raw JSON file. Callers persist THIS "
                         "text verbatim and pass it back as `prev_snapshot` (a string), with the "
                         "result's `digest` as `prev_digest` and the exp-node records folded so far "
                         "as `prev_nodes` — the snapshot carries no node embeddings.")
    args = ap.parse_args(argv)
    if args.job:
        with open(args.job, encoding="utf-8") as f:
            raw = f.read()
    else:
        raw = sys.stdin.read()
    try:
        job = json.loads(raw)
    except Exception as e:
        print(f"NG cli: malformed job JSON: {e}", file=sys.stderr)
        return 2
    if isinstance(job, dict) and job.get("prose_mode") not in (None, "inline"):
        # Deferred prose hands back a live object to run after a commit; a file has no commit.
        print("NG cli: prose_mode must be 'inline' here", file=sys.stderr)
        return 2
    result = run_job(job)
    snapshot_text = result.pop("snapshot_text")
    if args.snapshot_out:
        # The snapshot ALONE, exactly as run_job encoded it: its digest is sha256 of these bytes, so
        # the caller never parses/re-emits it.
        with open(args.snapshot_out, "w", encoding="utf-8") as f:
            f.write(snapshot_text)
    text = json.dumps(result, ensure_ascii=False, default=str)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(text)
    else:
        sys.stdout.write(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
