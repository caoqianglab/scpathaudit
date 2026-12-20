"""Shared input checks and synthetic fixtures for the standalone audit scripts."""

import argparse
import csv
from pathlib import Path

import numpy as np


def require(ok, message):
    if not ok:
        raise ValueError(message)


def parser(description):
    cli = argparse.ArgumentParser(description=description)
    source = cli.add_mutually_exclusive_group(required=True)
    source.add_argument("--input", type=Path, help="Folder with the documented UTF-8 TSV inputs")
    source.add_argument("--demo", action="store_true", help="Use synthetic observations only")
    cli.add_argument("--out", type=Path, required=True, help="New output directory")
    return cli


def execute(cli, compute):
    args = cli.parse_args()
    try:
        if args.out.exists():
            raise ValueError(f"Choose a new output path; {args.out} already exists")
        outputs = compute(args)
        args.out.mkdir(parents=True, exist_ok=False)
        for stem, rows in outputs.items():
            with (args.out / (stem + ".tsv")).open("x", encoding="utf-8", newline="") as fp:
                writer = csv.DictWriter(
                    fp, fieldnames=list(rows[0]), delimiter="\t", lineterminator="\n"
                )
                writer.writeheader()
                writer.writerows(rows)
        label = "SYNTHETIC DEMO" if args.demo else "LOCAL INPUT"
        print(label, "|", len(outputs), "tables written to", args.out)
    except (ArithmeticError, ValueError, OSError, csv.Error, np.linalg.LinAlgError) as error:
        cli.error(str(error))


def read(root, name, columns):
    path = root / (name + ".tsv")
    with path.open(encoding="utf-8-sig", newline="") as fp:
        reader = csv.DictReader(fp, delimiter="\t")
        header = reader.fieldnames or []
        require(len(set(header)) == len(header), f"{name}: duplicate column name")
        missing = set(columns.split()) - set(header)
        require(not missing, f"{name}: missing columns {sorted(missing)}")
        records = list(reader)
    require(records, f"{name}: empty table")
    for i, row in enumerate(records, 2):
        require(None not in row and None not in row.values(), f"{name}: malformed row {i}")
    return records


def column(rows, key):
    data = np.asarray([float(row[key]) for row in rows])
    require(np.isfinite(data).all(), f"{key}: expected finite numbers")
    return data


def group(row):
    result = tuple(row[k] for k in ("study", "test", "axis", "method"))
    require(all(x.strip() for x in result), "Empty group identifier")
    return result


def incidence(edges):
    """Return rows of oriented differences, one column per specimen."""
    nodes = sorted({vertex for edge in edges for vertex in edge})
    require(edges and len(set(edges)) == len(edges), "Empty or repeated edge")
    require(all(a != b for a, b in edges), "Self-comparisons are invalid")
    index = {label: i for i, label in enumerate(nodes)}
    B = np.zeros((len(edges), len(nodes)))
    for row, (left, right) in enumerate(edges):
        B[row, index[left]], B[row, index[right]] = 1.0, -1.0
    return B


def demo_pairs():
    """A complete 3-by-2 graph with incompatible clipped edge predictions."""
    target = np.array([2.0, 2.0, 2.0, 2.0, 4.0, 4.0])
    proposals = np.array([
        [1, 1.5, 0.5, 1, 1, 1.5],
        [1, 0.5, 1.5, 1, 1.5, 1],
        [0.5] * 6,
    ])
    rows = []
    for k, d in enumerate(target):
        raw = d - 1
        step = np.median(proposals[:, k])
        rows.append(dict(
            study="synthetic", test="example", method="model", axis="score", scope="tissue",
            left=f"L{k // 2}", right=f"R{k % 2}", d=d, raw=raw, step=step,
            e1=proposals[0, k], e2=proposals[1, k], e3=proposals[2, k],
            policy=raw + step, constant=raw + 0.75 * step,
        ))
    return rows
