"""
n_eff_floor bond: n_eff floored at the bonded neighbourhood of the main atom contact, energy spread over it.
"""

import argparse

import numpy as np
import pandas as pd
import pytest

from multiego import bonded, lj
from test_local_pairs import peptide  # 6-residue peptide: N H CA CB C O per residue, phenyl ring on residue 3

KT300 = lj.KB_KJ_MOL_K * 300.0


def test_bonded_heavy_neighbours():
    nbr = bonded.bonded_heavy_neighbours(peptide())
    assert nbr["O_P_2"] == {"O_P_2", "C_P_2"}
    assert nbr["H_P_4"] == {"H_P_4", "N_P_4"}  # a hydrogen: itself and its heavy atom
    assert nbr["N_P_4"] == {"N_P_4", "CA_P_4", "C_P_3"}  # across the peptide bond, H not included
    assert nbr["CA_P_2"] == {"CA_P_2", "N_P_2", "CB_P_2", "C_P_2"}


def rows(p_main=0.14, n_eff=1.0, extra_learnable=False):
    """Residue pair (1, 6): main contact O1-O6, the rest of the O/C patch below md_threshold, plus CA1-CA6."""
    pairs = [("O_P_1", "O_P_6", p_main), ("O_P_1", "C_P_6", 0.0002), ("C_P_1", "O_P_6", 0.0001)]
    pairs += [("C_P_1", "C_P_6", 0.02 if extra_learnable else 0.0), ("CA_P_1", "CA_P_6", 0.0)]
    df = pd.DataFrame(pairs, columns=["ai", "aj", "probability"])
    df = df.assign(
        molecule_name_ai="P",
        molecule_name_aj="P",
        same_chain=True,
        source="md",
        reference="ref",
        rc_probability=0.0,
        md_threshold=0.0044,
        p_floor=0.0044,
        p_floor_rc=0.0044,
        epsilon_0=np.nan,
        temperature=300.0,
        n_eff=n_eff,
        learned=1,
        epsilon_prior=0.0,
        sigma_prior=0.3,
        mg_epsilon=0.07,
        mg_sigma=0.31,
        distance=[0.41, 0.0, 0.0, 0.0, 0.0],
        rc_distance=0.0,
        rep=1e-6,
    )
    return df


def test_floor_and_patch():
    out, note = lj.n_eff_bond_floor(rows(), peptide())
    assert (out["n_eff"] == 4.0).all()  # O-O patch {O, C} x {O, C}
    patch = out["patch_p_md"].notna()
    assert set(zip(out.ai[patch], out.aj[patch])) == {("O_P_1", "C_P_6"), ("C_P_1", "O_P_6"), ("C_P_1", "C_P_6")}
    assert out.loc[patch, "patch_p_md"].eq(0.14).all()
    assert "1 enriched residue contacts" in note


def test_no_floor_when_n_eff_large_or_not_enriched():
    out, _ = lj.n_eff_bond_floor(rows(n_eff=5.0), peptide())
    assert (out["n_eff"] == 5.0).all() and out["patch_p_md"].isna().all()
    dep = rows()
    dep["rc_probability"] = 0.5  # depleted: nothing changes
    out, _ = lj.n_eff_bond_floor(dep, peptide())
    assert (out["n_eff"] == 1.0).all() and out["patch_p_md"].isna().all()


def test_energy_spread_keeps_total():
    p = argparse.Namespace(scale="temperature", logit=True)
    base = lj.set_sig_epsilon(rows(), p)
    eps_main = base.set_index(["ai", "aj"]).loc[("O_P_1", "O_P_6"), "epsilon"]
    floored, _ = lj.n_eff_bond_floor(rows(), peptide())
    new = lj.set_sig_epsilon(floored, p).set_index(["ai", "aj"])
    patch = [("O_P_1", "O_P_6"), ("O_P_1", "C_P_6"), ("C_P_1", "O_P_6"), ("C_P_1", "C_P_6")]
    # main pair starts from max(0, prior) = 0, the unmeasured patch pairs from the attractive mg prior (0.07)
    gain = new.loc[patch, "epsilon"].to_numpy() - np.array([0.0, 0.07, 0.07, 0.07])
    assert gain == pytest.approx([eps_main / 4] * 4)  # same change, kT / 4 each
    assert gain.sum() == pytest.approx(eps_main)  # total energy of the residue contact kept
    assert eps_main == pytest.approx(KT300 * lj.logit_change(0.14, 0.0, 0.0044, 0.0044) / abs(lj.logit(0.0044)))
    # patch pairs: energy only, sigma of the mg prior (the prior is not attractive); main: training distance
    assert new.loc[("O_P_1", "C_P_6"), "sigma"] == pytest.approx(0.31)
    assert new.loc[("O_P_1", "O_P_6"), "sigma"] == pytest.approx(0.41 / 2 ** (1 / 6))
    assert ("CA_P_1", "CA_P_6") not in new.index  # outside the patch: keeps the prior (dropped, epsilon 0)


def test_measured_patch_pair_keeps_own_change():
    floored, _ = lj.n_eff_bond_floor(rows(extra_learnable=True), peptide())
    assert np.isnan(floored.set_index(["ai", "aj"]).loc[("C_P_1", "C_P_6"), "patch_p_md"])
    new = lj.set_sig_epsilon(floored, argparse.Namespace(scale="temperature", logit=True)).set_index(["ai", "aj"])
    own = KT300 / 4 * lj.logit_change(0.02, 0.0, 0.0044, 0.0044) / abs(lj.logit(0.0044))
    assert new.loc[("C_P_1", "C_P_6"), "epsilon"] == pytest.approx(own)


def test_default_unchanged_and_validation():
    from multiego import arguments

    assert arguments.args_dict["--n_eff_floor"]["default"] == "none"
    assert arguments.args_dict["--n_eff_floor"]["choices"] == ["none", "bond"]
    # without patch columns set_sig_epsilon is unchanged
    p = argparse.Namespace(scale="temperature", logit=True)
    a = lj.set_sig_epsilon(rows(), p)
    b = lj.set_sig_epsilon(rows().assign(patch_p_md=np.nan, patch_p_rc=np.nan), p)
    pd.testing.assert_frame_equal(a[["ai", "aj", "epsilon", "sigma"]], b[["ai", "aj", "epsilon", "sigma"]])


def test_patch_never_below_what_the_pair_would_keep():
    # reference prior repulsive, mg prior an H-bond-like 1.725: the patch pair builds on 1.725, not on 0
    df = rows()
    df.loc[df.ai.eq("C_P_1") & df.aj.eq("O_P_6"), ["epsilon_prior", "mg_epsilon", "mg_sigma"]] = [-1e-6, 1.725, 0.25]
    floored, _ = lj.n_eff_bond_floor(df, peptide())
    new = lj.set_sig_epsilon(floored, argparse.Namespace(scale="temperature", logit=True)).set_index(["ai", "aj"])
    gain = KT300 / 4 * lj.logit_change(0.14, 0.0, 0.0044, 0.0044) / abs(lj.logit(0.0044))
    assert new.loc[("C_P_1", "O_P_6"), "epsilon"] == pytest.approx(1.725 + gain)
    assert new.loc[("C_P_1", "O_P_6"), "sigma"] == pytest.approx(0.25)


def test_depleted_neighbour_not_patched():
    df = rows()
    df.loc[df.ai.eq("C_P_1") & df.aj.eq("O_P_6"), ["probability", "rc_probability"]] = [0.0, 0.003]
    floored, _ = lj.n_eff_bond_floor(df, peptide())
    f = floored.set_index(["ai", "aj"])
    assert np.isnan(f.loc[("C_P_1", "O_P_6"), "patch_p_md"])  # seen less than in the reference: own rule
    assert f.loc[("O_P_1", "C_P_6"), "patch_p_md"] == 0.14


def test_local_residue_pairs_left_alone():
    df = rows()
    for col in ("ai", "aj"):
        df[col] = df[col].str.replace("_P_6", "_P_3")  # residues 1 and 3: |i - j| = 2
    floored, note = lj.n_eff_bond_floor(df, peptide())
    assert (floored["n_eff"] == 1.0).all() and floored["patch_p_md"].isna().all()


def test_tie_same_main_contact_in_both_orders():
    df = rows(p_main=1.0)
    df.loc[df.ai.eq("C_P_1") & df.aj.eq("C_P_6"), "probability"] = 1.0  # tie with O1-O6
    rev = df.rename(columns={"ai": "aj", "aj": "ai"})
    both = pd.concat([df, rev], ignore_index=True)
    floored, _ = lj.n_eff_bond_floor(both, peptide())
    keyed = floored.assign(k=[tuple(sorted(t)) for t in zip(floored.ai, floored.aj)])
    # each unordered pair gets the same n_eff and patch flag in both orders
    agg = keyed.groupby("k").agg(n=("n_eff", "nunique"), patch=("patch_p_md", lambda x: x.notna().nunique()))
    assert (agg["n"] == 1).all() and (agg["patch"] == 1).all()
