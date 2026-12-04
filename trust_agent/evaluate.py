"""One experimental run: fit tools on train, calibrate/choose thresholds on validation, report on test."""
import json

import numpy as np
import pandas as pd

from .data import iid_split, load_wdbc, shift_split
from .policies import all_policies
from .signals import fit_bundle
from .tools import build_tools

SETTINGS = {"iid": None, "shift_texture": "mean texture", "shift_radius": "mean radius"}
COVERAGE_GRID = np.linspace(0.3, 1.0, 15)


def risk_coverage(conf, pred, y, grid=COVERAGE_GRID):
    """Selective risk when the top-c fraction of cases (by confidence) is accepted."""
    order = np.argsort(-conf, kind="stable")
    wrong = (pred != y)[order]
    out = []
    for c in grid:
        k = max(1, int(np.ceil(c * len(y))))
        out.append(wrong[:k].mean())
    return np.array(out)


def split_for(setting, X, y, seed):
    if setting == "iid":
        return iid_split(y, seed)
    return shift_split(X, y, SETTINGS[setting], seed)


def run_one(setting, seed, X=None, y=None, return_log=False):
    if X is None:
        X, y = load_wdbc()
    tr, va, te = split_for(setting, X, y, seed)
    tools = build_tools(X.iloc[tr], y.iloc[tr], seed)
    bundle = fit_bundle(tools, X.iloc[tr], X.iloc[va], y.iloc[va])
    sig_va, sig_te = bundle.signals(X.iloc[va]), bundle.signals(X.iloc[te])
    y_va, y_te = y.iloc[va], y.iloc[te]
    err1 = sig_te.pred1.values != y_te.values
    nov_thr = np.quantile(sig_va.nov, 0.95)
    rows, log = [], []
    for pol in all_policies():
        pol.fit(sig_va, y_va)
        d = pol.decide(sig_te)
        acc, correct = d.accept.values, d.pred.values == y_te.values
        rows.append(dict(
            setting=setting, seed=seed, policy=pol.name, n_test=len(te),
            coverage=acc.mean(),
            selective_risk=(1 - correct[acc].mean()) if acc.any() else np.nan,
            errors_accepted=int((~correct & acc).sum()), n_abstain=int((~acc).sum()),
            primary_errors_total=int(err1.sum()), primary_errors_abstained=int((err1 & ~acc).sum()),
            test_malignant_rate=float(y_te.mean()), val_malignant_rate=float(y_va.mean()),
            novelty_flag_rate_test=float((sig_te.nov > nov_thr).mean()),
            novelty_mean_val=float(sig_va.nov.mean()), novelty_mean_test=float(sig_te.nov.mean()),
        ))
        if return_log and pol.name == "agent_rules":
            for idx, r in d.iterrows():
                s = sig_te.loc[idx]
                log.append(dict(case=int(idx), true_label=int(y_te.loc[idx]), route=r.route, accepted=bool(r.accept),
                                prediction=int(r.pred), correct=bool(r.pred == y_te.loc[idx]),
                                p_malignant_primary=round(float(s.p1), 4), confidence_primary=round(float(s.conf1), 4),
                                tool_disagreement=round(float(s.dis), 4), novelty=round(float(s.nov), 3)))
    curves = dict(
        primary=risk_coverage(sig_te.conf1.values, sig_te.pred1.values, y_te.values),
        ensemble=risk_coverage(sig_te.confe.values, sig_te.prede.values, y_te.values))
    return rows, curves, log


def write_log(log, path):
    with open(path, "w") as f:
        for r in log:
            f.write(json.dumps(r) + "\n")
