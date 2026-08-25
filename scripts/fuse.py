#!/usr/bin/env python3
from __future__ import annotations

import argparse

from saga.fusion import weighted_fusion
from saga.io import load_run_scores, write_run


def main() -> None:
    parser = argparse.ArgumentParser(description="Fuse raw and structured retrieval runs.")
    parser.add_argument("--raw-run", required=True)
    parser.add_argument("--structured-run", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--alpha", type=float, required=True)
    parser.add_argument("--top-k", type=int, default=0, help="Zero keeps the full candidate union.")
    args = parser.parse_args()
    fused = weighted_fusion(
        load_run_scores(args.raw_run), load_run_scores(args.structured_run), args.alpha
    )
    write_run(fused, args.output, top_k=args.top_k or None)
    print(f"Wrote {len(fused)} fused query rankings to {args.output}")


if __name__ == "__main__":
    main()
