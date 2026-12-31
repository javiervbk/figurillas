"""Recomputes every table and figure that depends only on measurements/ and checks the result.

    python tables/run_all.py            recompute and compare with expected/
    python tables/run_all.py --update   recompute and replace expected/

The numbers of the paper are those of expected/. Takes less than a minute and needs neither the
photographs, nor the catalog, nor a GPU.
"""
import json
import os
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from common import RESULTS, ROOT

EXPECTED = ROOT / "expected"
TABLES = ["table1_counts", "section5ab_extraction", "table3_encoders", "table4_styles", "section5e_spatial", "table5_on_device"]
FIGURES = ["fig5_confusion", "fig7_viability", "fig8_on_device"]          # drawn from the results of the tables


def run(step):
    return subprocess.run([sys.executable, str(Path(__file__).with_name(f"{step}.py"))], capture_output=True,
                          encoding="utf-8", env={**os.environ, "PYTHONIOENCODING": "utf-8"})


def equal(a, b):
    """Same structure and same numbers, up to the last digit written."""
    if isinstance(a, dict):
        return isinstance(b, dict) and a.keys() == b.keys() and all(equal(a[k], b[k]) for k in a)
    if isinstance(a, list):
        return isinstance(b, list) and len(a) == len(b) and all(map(equal, a, b))
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return a == b or bool(np.isclose(a, b, rtol=1e-6, atol=1e-9)) or (a != a and b != b)
    return a == b


def same_file(new, old):
    if new.suffix == ".csv":
        a, b = pd.read_csv(new), pd.read_csv(old)
        return equal(a.astype(object).where(a.notna(), None).to_dict("list"), b.astype(object).where(b.notna(), None).to_dict("list"))
    if new.suffix == ".json":
        return equal(json.loads(new.read_text(encoding="utf-8")), json.loads(old.read_text(encoding="utf-8")))
    return new.read_text(encoding="utf-8") == old.read_text(encoding="utf-8")


def main():
    for group in (TABLES, FIGURES):
        with ThreadPoolExecutor() as pool:
            for step, done in zip(group, pool.map(run, group)):
                print(f"\n######## {step}\n{done.stdout}{done.stderr}", end="", flush=True)
                if done.returncode:
                    sys.exit(f"{step} failed")
    files = sorted(p for p in RESULTS.iterdir() if p.suffix in (".csv", ".json", ".tex"))
    if "--update" in sys.argv:
        EXPECTED.mkdir(exist_ok=True)
        for p in files:
            shutil.copy(p, EXPECTED / p.name)
        print(f"\nexpected/ updated with {len(files)} files")
        return
    different = [p.name for p in files if not (EXPECTED / p.name).exists() or not same_file(p, EXPECTED / p.name)]
    missing = [p.name for p in EXPECTED.iterdir() if not (RESULTS / p.name).exists()]
    print("\n" + ("All results match expected/ (the numbers of the paper)." if not different + missing
                  else f"Different from expected/: {', '.join(different + missing)}"))
    sys.exit(bool(different + missing))


if __name__ == "__main__":
    main()
