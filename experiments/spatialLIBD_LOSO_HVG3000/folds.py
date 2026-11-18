#!/usr/bin/env python3
import argparse

from config import Config
from data import all_folds, load_donor_map


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--donor-map", default=Config().donor_map_path)
    parser.add_argument("--count", action="store_true")
    parser.add_argument("--index", "--fold-index", dest="index", type=int)
    parser.add_argument(
        "--field", choices=("fold_id", "donor", "test_section", "train_sections")
    )
    args = parser.parse_args()
    folds = all_folds(load_donor_map(args.donor_map))
    if args.count:
        print(len(folds))
    elif args.index is not None:
        fold = folds[args.index]
        if args.field:
            value = fold[args.field]
            print(",".join(value) if isinstance(value, list) else value)
        else:
            print(f"{fold['fold_id']}\t{fold['donor']}\t{fold['test_section']}\t" + ",".join(fold["train_sections"]))
    else:
        for fold in folds:
            print(f"{fold['fold_index']}\t{fold['fold_id']}\t{fold['donor']}\t{fold['test_section']}\t" + ",".join(fold["train_sections"]))


if __name__ == "__main__":
    main()
