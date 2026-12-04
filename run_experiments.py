"""Run the experiments. Example: python run_experiments.py --settings iid shift_texture --seeds 10"""
import argparse
import os

import numpy as np
import pandas as pd

from trust_agent.data import load_wdbc
from trust_agent.evaluate import SETTINGS, run_one, write_log


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--settings", nargs="+", default=list(SETTINGS))
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    X, y = load_wdbc()
    for setting in a.settings:
        rows, prim, ens = [], [], []
        for seed in range(a.seeds):
            r, c, log = run_one(setting, seed, X, y, return_log=(seed == 0))
            rows += r
            prim.append(c["primary"]); ens.append(c["ensemble"])
            if seed == 0:
                write_log(log, os.path.join(a.out, f"decision_log_{setting}_seed0.jsonl"))
            print(f"{setting} seed {seed} done", flush=True)
        pd.DataFrame(rows).to_csv(os.path.join(a.out, f"metrics_{setting}.csv"), index=False)
        np.savez(os.path.join(a.out, f"curves_{setting}.npz"), primary=np.array(prim), ensemble=np.array(ens))


if __name__ == "__main__":
    main()
