"""Policies that decide, per case, whether to accept a prediction or abstain.

All thresholds are chosen on the validation set only. No policy has a formal guarantee under
distribution shift; that is exactly what the experiments probe.
"""
import itertools
from dataclasses import dataclass

import numpy as np
import pandas as pd


def _selective(accept, correct):
    n = int(accept.sum())
    return (n / len(accept), float(1 - correct[accept].mean()) if n else 0.0)


def _pick(candidates, alpha):
    """candidates: list of (coverage, risk, params). Largest coverage with risk <= alpha;
    if none is feasible, the lowest-risk candidate (ties: larger coverage)."""
    feasible = [c for c in candidates if c[1] <= alpha]
    if feasible:
        return max(feasible, key=lambda c: (c[0], -c[1]))[2]
    return min(candidates, key=lambda c: (c[1], -c[0]))[2]


class AcceptAll:
    name = "accept_all"

    def fit(self, sig, y):
        return self

    def decide(self, sig):
        return pd.DataFrame({"accept": True, "pred": sig.pred1.values, "route": "accept_primary"}, index=sig.index)


@dataclass
class ConfidenceThreshold:
    alpha: float = 0.02
    name = "confidence_threshold"

    def fit(self, sig, y):
        correct = (sig.pred1.values == y.values)
        cands = [(*_selective(sig.conf1.values >= t, correct), t) for t in np.unique(sig.conf1.values)]
        cands.append((0.0, 0.0, np.inf))
        self.t = _pick(cands, self.alpha)
        return self

    def decide(self, sig):
        acc = sig.conf1.values >= self.t
        return pd.DataFrame({"accept": acc, "pred": sig.pred1.values,
                             "route": np.where(acc, "accept_primary", "abstain_uncertain")}, index=sig.index)


@dataclass
class Conformal:
    """Split-conformal prediction on the calibrated primary tool; abstain unless the set is a singleton.
    Valid marginal coverage needs exchangeability, which a distribution shift breaks."""
    alpha: float = 0.05
    name = "conformal"

    def fit(self, sig, y):
        p_true = np.where(y.values == 1, sig.p1.values, 1 - sig.p1.values)
        s = np.sort(1 - p_true)
        n = len(s)
        k = int(np.ceil((n + 1) * (1 - self.alpha)))
        self.qhat = s[min(k, n) - 1]
        return self

    def decide(self, sig):
        in1 = (1 - sig.p1.values) <= self.qhat   # "malignant" is in the prediction set
        in0 = sig.p1.values <= self.qhat         # "benign" is in the prediction set
        single = in1 ^ in0
        pred = np.where(in1 & ~in0, 1, np.where(in0 & ~in1, 0, sig.pred1.values))
        return pd.DataFrame({"accept": single, "pred": pred,
                             "route": np.where(single, "accept_primary", "abstain_uncertain")}, index=sig.index)


@dataclass
class AgentRules:
    """Controller: (1) abstain on novel inputs; (2) accept the primary tool if it is confident and
    the tools agree; (3) otherwise retry with the tool ensemble and accept only if the ensemble is
    confident and the tools agree; (4) otherwise abstain."""
    alpha: float = 0.02
    name = "agent_rules"

    def fit(self, sig, y):
        nov_q = {"q95": np.quantile(sig.nov, 0.95), "q99": np.quantile(sig.nov, 0.99), "off": np.inf}
        confs = np.unique(np.quantile(sig.conf1.values, np.linspace(0, 1, 21)))
        cands = []
        for (nk, tn), tc, td in itertools.product(nov_q.items(), confs, [0.03, 0.06, 0.1, 0.15, np.inf]):
            params = dict(tau_nov=float(tn), tau_conf=float(tc), tau_dis=float(td), nov_key=nk)
            acc, pred = self._run(sig, params)
            cands.append((*_selective(acc, pred == y.values), params))
        self.params = _pick(cands, self.alpha)
        return self

    @staticmethod
    def _run(sig, p):
        novel = sig.nov.values > p["tau_nov"]
        agree = sig.dis.values <= p["tau_dis"]
        ok1 = ~novel & agree & (sig.conf1.values >= p["tau_conf"])
        ok2 = ~novel & ~ok1 & agree & (sig.confe.values >= p["tau_conf"])
        pred = np.where(ok1, sig.pred1.values, sig.prede.values)
        return ok1 | ok2, pred

    def decide(self, sig):
        p = self.params
        acc, pred = self._run(sig, p)
        novel = sig.nov.values > p["tau_nov"]
        ok1 = ~novel & (sig.dis.values <= p["tau_dis"]) & (sig.conf1.values >= p["tau_conf"])
        route = np.select([novel, ok1, acc], ["abstain_novel", "accept_primary", "accept_ensemble_after_retry"],
                          default="abstain_uncertain")
        return pd.DataFrame({"accept": acc, "pred": pred, "route": route}, index=sig.index)


def all_policies():
    return [AcceptAll(), ConfidenceThreshold(), Conformal(), AgentRules()]
