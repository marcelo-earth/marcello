"""Compare classifier variants across the same validation splits.

One validation split of ~90 texts moves accuracy by a point per flipped text,
so a single run cannot tell two variants apart. Each variant is trained on the
default split (`s42/`) and on `--resplit-seed 1..5` (`r1/` .. `r5/`), the way
`train_classifier.py` writes them, and this script scores every checkpoint on
the split it was validated on, next to its sanity probe result.

    python scripts/compare_classifier_splits.py \
        --run frozen=outputs/classifier/exp_long \
        --run unfreeze=outputs/classifier/unfreeze
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

from datasets import concatenate_datasets, load_from_disk
from rich.console import Console
from rich.table import Table

from marcello.classifier.evaluate import evaluate_classifier
from marcello.classifier.model import StyleClassifier

console = Console()

SPLITS = ["s42", "r1", "r2", "r3", "r4", "r5"]


def _val_split(name: str, train_path: str, val_path: str, val_fraction: float):
    """Rebuild the validation split exactly as train_classifier.py made it."""
    train, val = load_from_disk(train_path), load_from_disk(val_path)
    if name == "s42":
        return val
    merged = concatenate_datasets([train, val])
    split = merged.train_test_split(
        test_size=val_fraction, seed=int(name[1:]), stratify_by_column="label"
    )
    return split["test"]


def _spread(values: list[float]) -> float:
    return statistics.stdev(values) if len(values) > 1 else 0.0


def _probe(run_dir: Path) -> tuple[bool | None, list[str]]:
    path = run_dir / "sanity_probe.json"
    if not path.exists():
        return None, []
    probe = json.loads(path.read_text(encoding="utf-8"))
    return probe["passed"], [f"{f['id']} {f['score']:.2f}" for f in probe["failures"]]


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", action="append", required=True, help="name=directory")
    parser.add_argument("--train-path", default="data/processed/train")
    parser.add_argument("--val-path", default="data/processed/val")
    parser.add_argument("--val-fraction", type=float, default=0.15)
    parser.add_argument("--output", default=None, help="write the rows as JSON here")
    args = parser.parse_args()

    rows = []
    for spec in args.run:
        name, directory = spec.split("=", 1)
        for split in SPLITS:
            run_dir = Path(directory) / split
            if not (run_dir / "best").exists():
                console.print(f"[yellow]skip {name}/{split}: no best checkpoint[/]")
                continue
            model = StyleClassifier.from_pretrained(str(run_dir / "best"))
            val = _val_split(split, args.train_path, args.val_path, args.val_fraction)
            metrics = evaluate_classifier(model, val)
            passed, failures = _probe(run_dir)
            rows.append(
                {
                    "run": name,
                    "split": split,
                    "accuracy": metrics["accuracy"],
                    "auc_roc": metrics["auc_roc"],
                    "probe_passed": passed,
                    "probe_failures": failures,
                }
            )

    table = Table(title="Classifier variants by validation split")
    for column in ("run", "split", "accuracy", "AUC", "probe", "failures"):
        table.add_column(column)
    for row in rows:
        probe = {True: "pass", False: "FAIL", None: "-"}[row["probe_passed"]]
        table.add_row(
            row["run"],
            row["split"],
            f"{row['accuracy']:.4f}",
            f"{row['auc_roc']:.4f}",
            probe,
            ", ".join(row["probe_failures"]),
        )
    console.print(table)

    summary = Table(title="Mean ± std over splits")
    for column in ("run", "n", "accuracy", "AUC", "probe passes"):
        summary.add_column(column)
    for name in dict.fromkeys(row["run"] for row in rows):
        mine = [row for row in rows if row["run"] == name]
        acc = [row["accuracy"] for row in mine]
        auc = [row["auc_roc"] for row in mine]
        summary.add_row(
            name,
            str(len(mine)),
            f"{statistics.mean(acc):.3f} ± {_spread(acc):.3f}",
            f"{statistics.mean(auc):.3f} ± {_spread(auc):.3f}",
            f"{sum(row['probe_passed'] is True for row in mine)}/{len(mine)}",
        )
    console.print(summary)

    if args.output:
        Path(args.output).write_text(json.dumps(rows, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
