"""Command line: ``spatiaq info`` (environment check) and ``spatiaq compare`` (reproduction check)."""

import argparse
import fnmatch
import importlib
import platform
import sys
from pathlib import Path

from . import V10_MODULES, V11_MODULES, __version__

DEPENDENCIES = ("numpy", "scipy", "pandas", "sklearn", "matplotlib", "torch", "anndata", "scanpy", "h5py", "qiskit")


def _version(name):
    try:
        module = importlib.import_module(name)
    except Exception as exc:  # pragma: no cover - depends on the environment
        return f"not available ({type(exc).__name__})"
    return str(getattr(module, "__version__", "installed"))


def info(_args):
    print(f"SpatiaQ {__version__}")
    print(f"Python  {platform.python_version()} ({sys.executable})")
    for name in DEPENDENCIES:
        print(f"  {name:<11} {_version(name)}")
    try:
        import torch

        cuda = torch.cuda.is_available()
        print(f"  CUDA        {'available, ' + str(torch.cuda.device_count()) + ' device(s)' if cuda else 'not available'}")
    except Exception:
        pass
    failed = 0
    for name in V10_MODULES + V11_MODULES:
        try:
            importlib.import_module(f"spatiaq.{name}")
            status = "ok"
        except Exception as exc:
            failed += 1
            status = f"FAILED: {type(exc).__name__}: {exc}"
        print(f"  spatiaq.{name:<18} {status}")
    return 1 if failed else 0


def _csv_files(root, patterns):
    root = Path(root)
    files = {}
    for path in root.rglob("*"):
        if path.is_file() and (path.name.endswith(".csv") or path.name.endswith(".csv.gz")):
            rel = path.relative_to(root).as_posix()
            if any(fnmatch.fnmatch(rel, pattern) for pattern in patterns):
                files[rel] = path
    return files


def _compare_frames(old, new, rtol, atol):
    """Return (status, max_abs_diff, note) for two CSV tables."""
    import numpy as np
    import pandas as pd

    if old.shape != new.shape:
        return "DIFF", np.nan, f"shape {old.shape} vs {new.shape}"
    if list(old.columns) != list(new.columns):
        return "DIFF", np.nan, "columns differ"
    worst, notes = 0.0, []
    for column in old.columns:
        a, b = old[column], new[column]
        a_num, b_num = pd.to_numeric(a, errors="coerce"), pd.to_numeric(b, errors="coerce")
        numeric = a_num.notna().sum() == a.notna().sum() and b_num.notna().sum() == b.notna().sum()
        if numeric and a.notna().any():
            x, y = a_num.to_numpy(float), b_num.to_numpy(float)
            if not np.array_equal(np.isnan(x), np.isnan(y)):
                notes.append(f"{column}: NaN pattern")
                worst = np.inf
                continue
            ok = ~np.isnan(x)
            diff = np.abs(x[ok] - y[ok])
            if diff.size:
                worst = max(worst, float(diff.max()))
                if not np.all(diff <= atol + rtol * np.abs(x[ok])):
                    notes.append(f"{column}: max |diff| {diff.max():.3g}")
        elif not a.fillna("<NA>").astype(str).equals(b.fillna("<NA>").astype(str)):
            mismatches = int((a.fillna("<NA>").astype(str) != b.fillna("<NA>").astype(str)).sum())
            notes.append(f"{column}: {mismatches} differing values")
            worst = np.inf if worst == 0.0 else worst
    status = "OK" if not notes else "DIFF"
    return status, worst, "; ".join(notes[:4]) + (" ..." if len(notes) > 4 else "")


def compare(args):
    import pandas as pd

    old_files, new_files = _csv_files(args.old, args.pattern), _csv_files(args.new, args.pattern)
    rows = []
    for rel in sorted(set(old_files) | set(new_files)):
        if rel not in new_files:
            rows.append((rel, "MISSING_NEW", float("nan"), "")); continue
        if rel not in old_files:
            rows.append((rel, "ONLY_NEW", float("nan"), "")); continue
        try:
            old, new = pd.read_csv(old_files[rel]), pd.read_csv(new_files[rel])
            rows.append((rel,) + _compare_frames(old, new, args.rtol, args.atol))
        except Exception as exc:
            rows.append((rel, "ERROR", float("nan"), f"{type(exc).__name__}: {exc}"))
    report = pd.DataFrame(rows, columns=["file", "status", "max_abs_diff", "note"])
    if report.empty:
        print("No CSV files matched in either directory.")
        return 2
    with pd.option_context("display.max_rows", None, "display.max_colwidth", 90, "display.width", 200):
        shown = report if args.verbose else report[report.status != "OK"]
        if len(shown):
            print(shown.to_string(index=False))
    counts = report.status.value_counts().to_dict()
    print("summary:", ", ".join(f"{k}={v}" for k, v in sorted(counts.items())),
          f"(rtol={args.rtol}, atol={args.atol})")
    if args.report:
        report.to_csv(args.report, index=False)
        print(f"report written to {args.report}")
    compared = report.status.isin(["OK", "DIFF", "ERROR"])
    return 0 if (report.status[compared] == "OK").all() and compared.any() else 1


def main(argv=None):
    parser = argparse.ArgumentParser(prog="spatiaq", description=__doc__)
    parser.add_argument("--version", action="version", version=f"SpatiaQ {__version__}")
    sub = parser.add_subparsers(dest="command")
    sub.add_parser("info", help="print versions and check that every module imports")
    cmp_parser = sub.add_parser(
        "compare", help="compare the CSV outputs of two results/ trees (original run vs. new run)"
    )
    cmp_parser.add_argument("old", help="results directory of the original project")
    cmp_parser.add_argument("new", help="results directory produced with SpatiaQ")
    cmp_parser.add_argument("--pattern", nargs="+", default=["*"],
                            help="glob(s) on the relative path, e.g. '*metrics*.csv' (default: all CSV)")
    cmp_parser.add_argument("--rtol", type=float, default=1e-6)
    cmp_parser.add_argument("--atol", type=float, default=1e-8)
    cmp_parser.add_argument("--report", help="also write the per-file table to this CSV")
    cmp_parser.add_argument("-v", "--verbose", action="store_true", help="list matching files too")
    args = parser.parse_args(argv)
    if args.command == "info":
        return info(args)
    if args.command == "compare":
        return compare(args)
    parser.print_help()
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
