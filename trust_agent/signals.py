"""Turn raw tool outputs into the signals the agent reasons about."""
import numpy as np
import pandas as pd

from .tools import PRIMARY, TOOL_NAMES, Novelty, Platt, tool_probs


class SignalBundle:
    def __init__(self, tools, platt_primary, platt_ens, novelty):
        self.tools, self.platt_primary, self.platt_ens, self.novelty = tools, platt_primary, platt_ens, novelty

    def signals(self, X):
        P = tool_probs(self.tools, X)
        p1 = self.platt_primary.transform(P[:, TOOL_NAMES.index(PRIMARY)])
        pe = self.platt_ens.transform(P.mean(axis=1))
        return pd.DataFrame({
            "p1": p1, "conf1": np.maximum(p1, 1 - p1), "pred1": (p1 > 0.5).astype(int),
            "pe": pe, "confe": np.maximum(pe, 1 - pe), "prede": (pe > 0.5).astype(int),
            "dis": P.std(axis=1),           # disagreement between tools
            "nov": self.novelty.score(X),   # distance from the training population
        }, index=X.index)


def fit_bundle(tools, X_train, X_val, y_val):
    P = tool_probs(tools, X_val)
    platt_primary = Platt().fit(P[:, TOOL_NAMES.index(PRIMARY)], y_val)
    platt_ens = Platt().fit(P.mean(axis=1), y_val)
    return SignalBundle(tools, platt_primary, platt_ens, Novelty().fit(X_train))
