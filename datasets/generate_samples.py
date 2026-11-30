"""Regenerate the sample CSV datasets in datasets/samples/ (deterministic).

    python datasets/generate_samples.py

Each file has numeric feature columns and a binary ``label`` column, ready for
upload in the Quantum ML and Benchmark modules.
"""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend.machine_learning.datasets import builtin_dataset  # noqa: E402

OUT = Path(__file__).resolve().parent / "samples"


def main() -> None:
    OUT.mkdir(exist_ok=True)
    specs = [("moons", 300), ("circles", 300), ("xor", 300), ("iris_binary", 100)]
    for name, n in specs:
        X, y, feats, classes = builtin_dataset(name, n, seed=7)
        cols = [f.replace(" (cm)", "_cm").replace(" ", "_") for f in feats]
        df = pd.DataFrame(np.round(X, 5), columns=cols)
        df["label"] = [classes[i] for i in y]
        df.to_csv(OUT / f"{name}.csv", index=False)
        print(f"wrote {name}.csv  ({len(df)} rows, {len(cols)} features)")


if __name__ == "__main__":
    main()
