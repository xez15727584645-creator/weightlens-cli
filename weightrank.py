"""Rank candidate checkpoints by exact matching target elements."""
import argparse
import json
from pathlib import Path

from weightlens import compare, read_shapes


def rank(target, paths):
    rows = []
    for path in paths:
        result = compare(target, read_shapes(path))
        exact = not any(result[k] for k in ("missing", "unexpected", "shape_mismatch"))
        rows.append({"path": str(path), "exact": exact,
                     "elements": result["matched_elements"], "keys": result["matched_keys"]})
    return sorted(rows, key=lambda r: (not r["exact"], -r["elements"], -r["keys"], r["path"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target", type=Path)
    parser.add_argument("candidates", nargs="+", type=Path)
    args = parser.parse_args()
    try:
        rows = rank(read_shapes(args.target), args.candidates)
    except (OSError, ValueError, RecursionError) as error:
        parser.error(str(error))
    print(json.dumps(rows, indent=2))
    return int(not rows[0]["exact"])


if __name__ == "__main__":
    raise SystemExit(main())
