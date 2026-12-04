"""Aggregate results/metrics_*.csv into tables and a figure."""
import glob
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from trust_agent.evaluate import COVERAGE_GRID

OUT = "results"
ORDER = ["accept_all", "confidence_threshold", "conformal", "agent_rules"]
SETTINGS = ["iid", "shift_texture", "shift_radius"]
TITLES = {"iid": "IID split", "shift_texture": "Shift: test = highest mean texture",
          "shift_radius": "Shift: test = largest mean radius"}


def main():
    df = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f"{OUT}/metrics_*.csv"))])
    n_seeds = df.seed.nunique()
    g = df.groupby(["setting", "policy"])
    s = g.agg(coverage=("coverage", "mean"), coverage_sd=("coverage", "std"),
              selective_risk=("selective_risk", "mean"), selective_risk_sd=("selective_risk", "std"),
              errors_accepted=("errors_accepted", "mean"), n_abstain=("n_abstain", "mean"),
              primary_errors=("primary_errors_total", "mean"),
              primary_errors_abstained=("primary_errors_abstained", "mean")).reset_index()
    s["policy"] = pd.Categorical(s.policy, ORDER, ordered=True)
    s["setting"] = pd.Categorical(s.setting, SETTINGS, ordered=True)
    s = s.sort_values(["setting", "policy"])
    s.round(4).to_csv(f"{OUT}/summary.csv", index=False)

    lines = ["| setting | policy | coverage | selective risk | errors accepted | primary errors caught by abstaining |",
             "|---|---|---|---|---|---|"]
    for _, r in s.iterrows():
        lines.append(f"| {r.setting} | {r.policy} | {r.coverage:.3f} ± {r.coverage_sd:.3f} | "
                     f"{r.selective_risk:.3f} ± {r.selective_risk_sd:.3f} | {r.errors_accepted:.1f} of {r.primary_errors:.1f} "
                     f"| {r.primary_errors_abstained:.1f} of {r.primary_errors:.1f} |")
    open(f"{OUT}/summary.md", "w").write("\n".join(lines) + "\n")

    # paired differences (same seed = same split): agent_rules vs confidence_threshold
    piv_c = df.pivot_table(index=["setting", "seed"], columns="policy", values="coverage")
    piv_r = df.pivot_table(index=["setting", "seed"], columns="policy", values="selective_risk")
    rows = []
    for st in SETTINGS:
        dc = (piv_c.loc[st, "agent_rules"] - piv_c.loc[st, "confidence_threshold"])
        dr = (piv_r.loc[st, "agent_rules"] - piv_r.loc[st, "confidence_threshold"])
        rows.append(dict(setting=st, d_coverage_mean=dc.mean(), d_coverage_sd=dc.std(),
                         d_risk_mean=dr.mean(), d_risk_sd=dr.std(), n_seeds=n_seeds))
    pd.DataFrame(rows).round(4).to_csv(f"{OUT}/paired_agent_vs_confidence.csv", index=False)

    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8), sharey=True)
    colors = dict(accept_all="k", confidence_threshold="tab:blue", conformal="tab:green", agent_rules="tab:red")
    for ax, st in zip(axes, SETTINGS):
        c = np.load(f"{OUT}/curves_{st}.npz")
        ax.plot(COVERAGE_GRID, c["primary"].mean(0), "-", color="tab:gray", label="rank by primary confidence")
        ax.plot(COVERAGE_GRID, c["ensemble"].mean(0), "--", color="tab:orange", label="rank by ensemble confidence")
        for _, r in s[s.setting == st].iterrows():
            ax.scatter(r.coverage, r.selective_risk, color=colors[r.policy], s=45, zorder=3, label=r.policy)
        ax.set_title(TITLES[st], fontsize=10)
        ax.set_xlabel("coverage (fraction of cases accepted)")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("selective risk (error among accepted)")
    h, l = axes[2].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=6, fontsize=8, frameon=False)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    fig.savefig(f"{OUT}/risk_coverage.png", dpi=150)
    print(open(f"{OUT}/summary.md").read())
    print(pd.read_csv(f"{OUT}/paired_agent_vs_confidence.csv").to_string(index=False))


if __name__ == "__main__":
    main()
