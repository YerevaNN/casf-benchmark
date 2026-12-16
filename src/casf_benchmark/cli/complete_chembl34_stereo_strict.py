"""Build a ChEMBL index with every round-trippable SMILES stereo choice assigned."""
import argparse
from pathlib import Path
from casf_benchmark.chembl_index.strict_stereo import build_strict_index, preflight_strict_index


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-index-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument("--preflight-report", type=Path)
    args = parser.parse_args()
    if args.preflight_report is not None:
        result = preflight_strict_index(args.source_index_dir, args.preflight_report, workers=args.workers)
        raise SystemExit(0 if result["status"] == "passed" else 2)
    else:
        build_strict_index(args.source_index_dir, args.output_dir, workers=args.workers)


if __name__ == "__main__":
    main()
