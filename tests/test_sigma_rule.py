"""
sigma_rule: absolute (default) sigma = sigma_train = d_train / 2^(1/6); correction
sigma = sigma_prior + (sigma_train - sigma_ref), sigma_ref = d_ref / 2^(1/6), when the reference probability is above
t_RC and the prior is attractive, else sigma_train.
"""

import argparse

import numpy as np
import pandas as pd
import pytest

from multiego import arguments, contacts, lj

R6 = 2 ** (1 / 6)


def rows(rc_prob=(0.2, 0.2, 0.0005), eps_prior=(1.0, 0.1, 0.1)):
    """Three enriched pairs (all learned attractive): reference above t_RC, above t_RC, below t_RC."""
    return pd.DataFrame(
        {
            "ai": ["H_P_1", "CB_P_1", "CA_P_1"],
            "aj": ["O_P_5", "CB_P_9", "CA_P_9"],
            "probability": [0.6, 0.6, 0.6],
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
            "rc_distance_sigma": [0.20, 0.47, 0.50],
            "rep": 1e-6,
        }
    )


def run(rule, df=None):
    p = argparse.Namespace(scale="temperature", sigma_rule=rule)
    return lj.set_sig_epsilon(rows() if df is None else df, p)


def test_default_is_absolute():
    assert arguments.args_dict["--sigma_rule"]["default"] == "absolute"
    assert arguments.args_dict["--sigma_rule"]["choices"] == ["absolute", "correction"]
    out = lj.set_sig_epsilon(rows(), argparse.Namespace(scale="temperature"))
    assert np.allclose(out["sigma"], rows()["distance"] / R6)


def test_correction_cases():
    out = run("correction")
    df = rows()
    # (i) reference above t_RC, attractive prior: corrected from the prior sigma with d_ref = rc_distance_sigma
    assert out["sigma"].iloc[0] == pytest.approx(0.17 + (0.21 - 0.20) / R6)
    assert out["sigma"].iloc[1] == pytest.approx(0.40 + (0.50 - 0.47) / R6)
    # (ii) reference below t_RC: the training distance
    assert out["sigma"].iloc[2] == pytest.approx(df["distance"].iloc[2] / R6)
    # energies do not depend on the sigma rule
    assert np.allclose(out["epsilon"], run("absolute")["epsilon"])


def test_correction_is_a_fixed_point_when_training_equals_reference():
    df = rows()
    df["rc_distance_sigma"] = df["distance"]
    out = run("correction", df)
    assert np.allclose(out["sigma"].iloc[:2], df["sigma_prior"].iloc[:2])


def test_correction_needs_an_attractive_prior():
    out = run("correction", rows(eps_prior=(1.0, -1e-6, 0.1)))
    assert out["sigma"].iloc[1] == pytest.approx(0.50 / R6)


def test_select_reference_distance():
    m = pd.DataFrame(
        {"rc_distance": [0.3, 0.4], "rc_distance_pmf": [0.35, 0.0], "rc_distance_pmf_window": [0.32, 0.41]}
    )
    assert np.allclose(contacts.select_reference_distance(m, "softmin"), [0.3, 0.4])
    assert np.allclose(contacts.select_reference_distance(m, "pmf"), [0.35, 0.4])  # 0 -> soft-min
    assert np.allclose(contacts.select_reference_distance(m, "pmf_window"), [0.32, 0.41])
    assert np.allclose(contacts.select_reference_distance(m[["rc_distance"]], "pmf"), [0.3, 0.4])
