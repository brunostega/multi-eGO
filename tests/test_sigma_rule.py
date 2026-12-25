"""
sigma_rule: absolute (default) sigma = sigma_train = d_train / 2^(1/6); gated
sigma = sigma_prior + a * (sigma_train - sigma_prior), a = min(1, |change| / N), when the reference probability is
above t_RC and the prior is attractive, else sigma_train.
"""

import argparse

import numpy as np
import pandas as pd
import pytest

from multiego import arguments, lj
from multiego.lj import logit

R6 = 2 ** (1 / 6)


def rows(rc_prob=(0.2, 0.2, 0.0005), eps_prior=(1.0, 0.1, 0.1), prob=(0.6, 0.6, 0.6)):
    """Three enriched pairs (all learned attractive): reference above t_RC, above t_RC, below t_RC."""
    return pd.DataFrame(
        {
            "ai": ["H_P_1", "CB_P_1", "CA_P_1"],
            "aj": ["O_P_5", "CB_P_9", "CA_P_9"],
            "probability": list(prob),
            "rc_probability": list(rc_prob),
            "md_threshold": 0.01,
            "p_floor": 0.001,
            "epsilon_0": 0.3,
            "temperature": 300.0,
            "n_eff": 1.0,
            "epsilon_prior": list(eps_prior),
            "sigma_prior": [0.17, 0.40, 0.42],
            "mg_epsilon": list(eps_prior),
            "mg_sigma": [0.17, 0.40, 0.42],
            "distance": [0.21, 0.50, 0.55],
            "rc_distance": [0.19, 0.46, 0.50],
            "rep": 1e-6,
        }
    )


def run(rule, df=None, logit_rule=False):
    p = argparse.Namespace(scale="temperature", sigma_rule=rule, logit=logit_rule)
    return lj.set_sig_epsilon(rows() if df is None else df, p)


def test_default_is_absolute():
    assert arguments.args_dict["--sigma_rule"]["default"] == "absolute"
    assert arguments.args_dict["--sigma_rule"]["choices"] == ["absolute", "gated"]
    out = lj.set_sig_epsilon(rows(), argparse.Namespace(scale="temperature"))
    assert np.allclose(out["sigma"], rows()["distance"] / R6)


def test_gated_log_ratio():
    out = run("gated")
    df = rows()
    a = min(1.0, abs(np.log(0.6 / 0.2)) / abs(np.log(0.001)))
    for i in (0, 1):
        s_p, s_t = df["sigma_prior"].iloc[i], df["distance"].iloc[i] / R6
        assert out["sigma"].iloc[i] == pytest.approx(s_p + a * (s_t - s_p))
    # reference below t_RC: the training distance
    assert out["sigma"].iloc[2] == pytest.approx(df["distance"].iloc[2] / R6)
    # energies do not depend on the sigma rule
    assert np.allclose(out["epsilon"], run("absolute")["epsilon"])


def test_gated_logit():
    out = run("gated", logit_rule=True)
    df = rows()
    t = 0.001
    change = logit(0.6 * (1 - t)) - logit(0.2 * (1 - t))
    a = min(1.0, abs(change) / abs(logit(t)))
    s_p, s_t = df["sigma_prior"].iloc[0], df["distance"].iloc[0] / R6
    assert out["sigma"].iloc[0] == pytest.approx(s_p + a * (s_t - s_p))


def test_gated_keeps_prior_when_probabilities_agree():
    df = rows(rc_prob=(0.6, 0.6, 0.6), eps_prior=(1.0, 1.0, 1.0))
    out = run("gated", df)
    assert np.allclose(out["sigma"], df["sigma_prior"])


def test_gated_stays_between_prior_and_training():
    df = rows(rc_prob=(0.02, 0.9, 0.3), prob=(0.9, 0.02, 0.6), eps_prior=(1.0, 1.0, 1.0))
    out = run("gated", df, logit_rule=True)
    lo = np.minimum(df["sigma_prior"], df["distance"] / R6)
    hi = np.maximum(df["sigma_prior"], df["distance"] / R6)
    learned = out["epsilon"] > 0.07
    assert ((out["sigma"] >= lo - 1e-12) & (out["sigma"] <= hi + 1e-12))[learned].all()


def test_gated_needs_an_attractive_prior():
    out = run("gated", rows(eps_prior=(1.0, -1e-6, 0.1)))
    assert out["sigma"].iloc[1] == pytest.approx(0.50 / R6)
