#!/usr/bin/env python3
"""Reproduce Table IV of the TreeScope paper with diameter_estimation/evaluate_dbh_rmse.py.

For every data subset with released baseline predictions, the upstream script
is run (as a subprocess, unmodified) on <subset>-gt.json and the DBCRE / SLOAM
prediction YAML; the printed RMSE (m) is compared with the paper (cm).

Usage: table4_rmse.py <data_dir> <out_dir> [tolerance_cm]
A value "matches" when it is within the tolerance (default 0.15 cm, i.e. the
paper's rounding to 0.1 cm). Some released prediction files (dated May 2024,
after the paper) do not reproduce the printed numbers, so the exit code is 0
when the scripts ran and VAT-0723M DBCRE -- the predictions bundled in this
repository (diameter_estimation/yaml/VAT-0723-DBCRE.yaml) -- matches; the
number of matching cells is reported.
"""
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPT = os.path.join(HERE, "..", "diameter_estimation", "evaluate_dbh_rmse.py")

# (label, ground-truth json, DBCRE yaml, SLOAM yaml, paper N, paper DBCRE RMSE cm, paper SLOAM RMSE cm)
TABLE_IV = [
    ("VAT-0723M", "VAT-0723M-gt.json", "VAT-0723-DBCRE.yaml", "VAT-0723-SLOAM.yaml", 77, 3.5, 7.0),
    ("VAT-1022U", "VAT-1022-gt.json", "VAT-1022U-DBCRE.yaml", "VAT-1022U-SLOAM.yaml", 20, 2.0, 7.5),
    ("UCM-0523U", "UCM-0523U-gt.json", "UCM-0523U-DBCRE.yaml", "UCM-0523U-SLOAM.yaml", 70, 2.3, 5.1),
    ("UCM-0523M", "UCM-0523M-gt.json", "UCM-0523M-DBCRE.yaml", "UCM-0523M-SLOAM.yaml", 70, 2.6, 3.8),
    ("UCM-0323", "UCM-0323M-01-gt.json", "UCM-0323M-01-DBCRE.yaml", "UCM-0323M-01-SLOAM.yaml", 154, 6.1, 9.1),
]
LINE = re.compile(r"Mean DBH GT ([\d.]+), Mean DBH Estimate ([\d.]+), Mean Abs Err ([\d.]+), RMSE ([\d.]+)")


def evaluate(gt_json, pred_yaml, out_csv):
    """Run the upstream script; return (mean GT, RMSE, number of matched trees) in metres."""
    res = subprocess.run([sys.executable, SCRIPT, gt_json, pred_yaml, out_csv],
                         capture_output=True, text=True, check=True)
    print("    " + res.stdout.strip())
    match = LINE.search(res.stdout)
    with open(out_csv) as f:
        n_trees = sum(1 for _ in f) - 1
    return float(match.group(1)), float(match.group(4)), n_trees


def main():
    if len(sys.argv) < 3:
        print(__doc__)
        sys.exit(2)
    data, out = sys.argv[1], sys.argv[2]
    tol = float(sys.argv[3]) if len(sys.argv) > 3 else 0.15
    os.makedirs(out, exist_ok=True)
    rows, n_match, key_ok = [], 0, False
    for label, gt, dbcre, sloam, n_paper, p_dbcre, p_sloam in TABLE_IV:
        gt_path = os.path.join(data, "measurements", gt)
        row = [label, n_paper]
        for method, yml, paper in (("DBCRE", dbcre, p_dbcre), ("SLOAM", sloam, p_sloam)):
            print("[table4] {} {}".format(label, method))
            mean_gt, rmse, n = evaluate(gt_path, os.path.join(data, "baseline", yml),
                                        os.path.join(out, "results_{}_{}.csv".format(label, method)))
            good = abs(rmse * 100 - paper) <= tol
            n_match += good
            if (label, method) == ("VAT-0723M", "DBCRE"):
                key_ok = good
            row += [n, mean_gt * 100, rmse * 100, paper, "ok" if good else "DIFF"]
        rows.append(row)

    print("\n[table4] Diameter estimation RMSE (cm), this run vs. paper Table IV")
    print("[table4] {:<10s} {:>7s} {:>9s} | {:>7s} {:>6s} {:>6s} | {:>7s} {:>6s} {:>6s}".format(
        "subset", "N", "meanDBH", "DBCRE N", "RMSE", "paper", "SLOAM N", "RMSE", "paper"))
    for r in rows:
        print("[table4] {:<10s} {:>7d} {:>9.1f} | {:>7d} {:>6.2f} {:>6.1f} {:<4s} | {:>7d} {:>6.2f} {:>6.1f} {:<4s}".format(
            r[0], r[1], r[3], r[2], r[4], r[5], r[6], r[7], r[9], r[10], r[11]))
    print("[table4] {}/{} RMSE values match the paper within {} cm; VAT-0723M DBCRE (bundled) {}".format(
        n_match, 2 * len(rows), tol, "matches" if key_ok else "DIFFERS"))
    sys.exit(0 if key_ok else 1)


if __name__ == "__main__":
    main()
