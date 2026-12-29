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
    assert arguments.args_dict["--sigma_rule"]["choices"] == ["absolute", "gated", "damped", "resolved"]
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


# --- damped ---------------------------------------------------------------------------------------------------


def damped_rows(n=12, d_ref_shift=0.0, eps_prior=1.0, rc_prob=0.2):
    """n side chain-side chain pairs of one class; prior sigma at d_train / 2^(1/6) - 0.01, reference measured
    at the prior r_min plus a constant bias of 0.005 nm, plus d_ref_shift."""
    sig_p = 0.40
    d_tr = (sig_p + 0.01) * R6
    return pd.DataFrame(
        {
            "ai": [f"CB_P_{i}" for i in range(n)],
            "aj": [f"CG_P_{i + 20}" for i in range(n)],
            "probability": 0.6,
            "rc_probability": rc_prob,
            "md_threshold": 0.01,
            "p_floor": 0.001,
            "epsilon_0": 0.3,
            "temperature": 300.0,
            "n_eff": 1.0,
            "epsilon_prior": eps_prior,
            "sigma_prior": sig_p + 0.001 * np.arange(n),
            "mg_epsilon": eps_prior,
            "mg_sigma": sig_p,
            "distance": d_tr,
            "rc_distance": d_tr,
            "rc_distance_sigma": (sig_p + 0.001 * np.arange(n)) * R6 + 0.005 + d_ref_shift,
            "rep": 1e-6,
        }
    )


def test_damped_choice():
    assert "damped" in arguments.args_dict["--sigma_rule"]["choices"]


def test_damped_fixed_point_when_training_equals_reference():
    df = damped_rows(eps_prior=3.0)
    df["rc_distance_sigma"] = df["distance"]
    df["rc_probability"] = df["probability"]
    out = run("damped", df)
    assert np.allclose(out["sigma"], df["sigma_prior"])


def test_damped_step_and_bound():
    df = damped_rows(eps_prior=3.0)
    out = run("damped", df)
    lam = (1 - 0.001 / 0.6) * (1 - 0.001 / 0.2)
    s_tr = df["distance"] / R6
    s_ref = df["rc_distance_sigma"] / R6
    raw = df["sigma_prior"] + lam * (s_tr - s_ref)
    b = s_ref - df["sigma_prior"]
    w = np.maximum(abs(b.mean()) + b.std(), (df["sigma_prior"] - s_tr).abs())
    assert np.allclose(out["sigma"], raw.clip(s_tr - w, s_tr + w))
    assert (np.abs(out["sigma"] - s_tr) <= w + 1e-12).all()


def test_damped_bound_stops_walking_away():
    # a reference reading far too long would push sigma away from sigma_train; it can move at most to the window
    df = damped_rows(eps_prior=3.0)
    df.loc[0, "rc_distance_sigma"] += 0.2
    out = run("damped", df)
    s_tr = df["distance"].iloc[0] / R6
    b = df["rc_distance_sigma"] / R6 - df["sigma_prior"]
    w = max(abs(b.mean()) + b.std(), abs(df["sigma_prior"].iloc[0] - s_tr))
    assert abs(out["sigma"].iloc[0] - s_tr) <= w + 1e-12


def test_damped_weak_prior_keeps_sigma():
    # prior epsilon below one share E = kB T / n_eff (2.49 kJ/mol at 300 K, n_eff 1): prior sigma kept
    df = damped_rows(eps_prior=1.0)
    out = run("damped", df)
    E = lj.KB_KJ_MOL_K * 300.0
    assert (df["epsilon_prior"] < E).all()
    assert np.allclose(out["sigma"], df["sigma_prior"])


def test_damped_reference_below_threshold_takes_training():
    df = damped_rows(eps_prior=3.0, rc_prob=0.0005)
    out = run("damped", df)
    assert np.allclose(out["sigma"], df["distance"] / R6)


# --- resolved -------------------------------------------------------------------------------------------------


def resolved_rows(d_tr=(0.45, 0.45, 0.45), d_ref=(0.45, 0.47, 0.50), s_tr=0.03, s_ref=0.03, rc_prob=0.2, eps_prior=0.3):
    """Three attractive pairs with prior sigma 0.40; training spread s_tr, reference spread s_ref."""
    n = len(d_tr)
    return pd.DataFrame(
        {
            "ai": [f"CB_P_{i}" for i in range(n)],
            "aj": [f"CG_P_{i + 20}" for i in range(n)],
            "probability": 0.6,
            "rc_probability": rc_prob,
            "md_threshold": 0.01,
            "p_floor": 0.001,
            "epsilon_0": 0.3,
            "temperature": 300.0,
            "n_eff": 1.0,
            "epsilon_prior": eps_prior,
            "sigma_prior": 0.40,
            "mg_epsilon": eps_prior,
            "mg_sigma": 0.40,
            "distance": list(d_tr),
            "rc_distance": list(d_ref),
            "rc_distance_sigma": list(d_ref),
            "train_spread": s_tr,
            "rc_spread": s_ref,
            "rep": 1e-6,
        }
    )


def run_resolved(df, c=None):
    p = argparse.Namespace(scale="temperature", sigma_rule="resolved")
    if c is not None:
        p.sigma_resolve_c = c
    return lj.set_sig_epsilon(df, p)


def test_resolved_option_defaults():
    assert "resolved" in arguments.args_dict["--sigma_rule"]["choices"]
    assert arguments.args_dict["--sigma_resolve_c"]["default"] == 1.0


def test_resolved_fixed_point_when_training_equals_reference():
    df = resolved_rows(d_ref=(0.45, 0.45, 0.45))
    df["rc_probability"] = df["probability"]
    out = run_resolved(df)
    assert np.allclose(out["sigma"], df["sigma_prior"])


def test_resolved_moves_only_pairs_beyond_c_spreads():
    # spread 0.03: |0.45 - 0.45| = 0 keep, |0.45 - 0.47| = 0.02 keep, |0.45 - 0.50| = 0.05 > 0.03 learn
    out = run_resolved(resolved_rows())
    assert out["sigma"].iloc[0] == pytest.approx(0.40)
    assert out["sigma"].iloc[1] == pytest.approx(0.40)
    assert out["sigma"].iloc[2] == pytest.approx(0.45 / R6)


def test_resolved_c_changes_the_cut():
    # c = 0.5: threshold 0.015, so the 0.02 shift is learned too; c = 2: threshold 0.06, nothing learned
    out = run_resolved(resolved_rows(), c=0.5)
    assert out["sigma"].iloc[1] == pytest.approx(0.45 / R6)
    out = run_resolved(resolved_rows(), c=2.0)
    assert np.allclose(out["sigma"], 0.40)


def test_resolved_pooled_spread_and_floor():
    # training spread 0.0 (floored at 0.01), reference spread 0.05: pooled sqrt((0.01^2 + 0.05^2) / 2) = 0.0361
    df = resolved_rows(d_ref=(0.45, 0.48, 0.49), s_tr=0.0, s_ref=0.05)
    out = run_resolved(df)
    assert out["sigma"].iloc[1] == pytest.approx(0.40)  # 0.03 < 0.0361
    assert out["sigma"].iloc[2] == pytest.approx(0.45 / R6)  # 0.04 > 0.0361


def test_resolved_reference_below_threshold_takes_training():
    out = run_resolved(resolved_rows(rc_prob=0.0005))
    assert np.allclose(out["sigma"], 0.45 / R6)


def test_resolved_rejects_nonpositive_c():
    ns = argparse.Namespace(system="s", egos="production", input_refs=[], sigma_rule="resolved", sigma_resolve_c=0.0)
    with pytest.raises(ValueError, match="sigma_resolve_c"):
        arguments.validate_args(ns)


def test_damped_energies_unchanged():
    df = damped_rows(eps_prior=3.0)
    assert np.allclose(run("damped", df)["epsilon"], run("absolute", damped_rows(eps_prior=3.0))["epsilon"])
