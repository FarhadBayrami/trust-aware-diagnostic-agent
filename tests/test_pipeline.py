import numpy as np
import pandas as pd
import pytest

from trust_agent.data import iid_split, load_wdbc, shift_split
from trust_agent.evaluate import run_one
from trust_agent.policies import AcceptAll, AgentRules, Conformal, ConfidenceThreshold
from trust_agent.tools import Platt


@pytest.fixture(scope="module")
def data():
    return load_wdbc()


def test_data_is_the_real_569_case_dataset(data):
    X, y = data
    assert X.shape == (569, 30) and y.sum() == 212  # 212 malignant, 357 benign


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_splits_are_disjoint_and_complete(data, seed):
    X, y = data
    for tr, va, te in (iid_split(y, seed), shift_split(X, y, "mean texture", seed)):
        assert not (set(tr) & set(va)) and not (set(tr) & set(te)) and not (set(va) & set(te))
        assert len(tr) + len(va) + len(te) == len(y)


def test_shift_split_test_set_has_the_largest_feature_values(data):
    X, y = data
    tr, va, te = shift_split(X, y, "mean radius", 0)
    assert X["mean radius"].iloc[te].min() >= max(X["mean radius"].iloc[tr].max(), X["mean radius"].iloc[va].max())


def test_platt_is_monotone():
    rng = np.random.default_rng(0)
    p = rng.uniform(0.01, 0.99, 200)
    y = (rng.uniform(size=200) < p).astype(int)
    q = Platt().fit(p, y).transform(np.sort(p))
    assert np.all(np.diff(q) >= -1e-9)


def test_policies_return_valid_decisions(data):
    rows, curves, log = run_one("shift_texture", 0, *data, return_log=True)
    assert {r["policy"] for r in rows} == {"accept_all", "confidence_threshold", "conformal", "agent_rules"}
    for r in rows:
        assert 0.0 <= r["coverage"] <= 1.0
        assert r["errors_accepted"] + r["primary_errors_abstained"] >= 0
    assert {l["route"] for l in log} <= {"accept_primary", "accept_ensemble_after_retry", "abstain_novel", "abstain_uncertain"}
    assert all((not l["accepted"]) == l["route"].startswith("abstain") for l in log)


def test_accept_all_never_abstains(data):
    rows, _, _ = run_one("iid", 0, *data)
    r = [r for r in rows if r["policy"] == "accept_all"][0]
    assert r["coverage"] == 1.0 and r["n_abstain"] == 0


def test_runs_are_deterministic(data):
    a, _, _ = run_one("iid", 3, *data)
    b, _, _ = run_one("iid", 3, *data)
    assert pd.DataFrame(a).equals(pd.DataFrame(b))
