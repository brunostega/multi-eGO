"""
n_eff_weight energy: the correction of a residue contact shared in proportion to the prior energy of each pair.
"""

import numpy as np
import pandas as pd

from multiego import arguments, lj
from multiego.model_config import config
from test_local_pairs import peptide
from test_n_eff_floor import rows as floor_rows


def residue_pair(eps_prior, p=(0.6, 0.5, 0.4, 0.3)):
    """One residue pair (1, 6) with four learned atom pairs."""
    names = [("H_P_1", "O_P_6"), ("N_P_1", "O_P_6"), ("CA_P_1", "CB_P_6"), ("CB_P_1", "CB_P_6")]
    df = pd.DataFrame(names, columns=["ai", "aj"])
    return df.assign(
        molecule_name_ai="P",
        molecule_name_aj="P",
        same_chain=True,
        source="md",
        reference="ref",
        probability=list(p),
        rc_probability=[x / 2 for x in p],
        md_threshold=0.01,
        learned=1,
        epsilon_prior=list(eps_prior),
    )


def test_equal_weights_give_the_unweighted_n_eff():
    df = residue_pair([1.0, 1.0, 1.0, 1.0])
    base = lj.compute_n_eff(df)
    assert np.allclose(lj.compute_n_eff(df, weights=np.full(len(df), 3.7)), base)
    assert np.allclose(base, (0.6 + 0.5 + 0.4 + 0.3) / 0.6)


def test_weighted_n_eff_per_pair():
    df = residue_pair([3.0, 1.5, 0.0, -0.2])
    w = lj.n_eff_energy_weights(df)
    eps_min = config.epsilon_min
    assert np.allclose(w, [3.0 + eps_min, 1.5 + eps_min, eps_min, eps_min])  # repulsive prior -> floor only
    q = np.array([0.6, 0.5, 0.4, 0.3]) / 0.6  # same q in both simulations (p_rc = p / 2)
    expected = (w * q).sum() / w
    assert np.allclose(lj.compute_n_eff(df, weights=w), expected)
    n = lj.compute_n_eff(df, weights=w)
    assert n[0] < lj.compute_n_eff(df)[0] < n[3]  # the H-bond takes a larger share, the weak pairs a smaller one


def test_total_share_is_conserved():
    """sum_k q_k / n_eff_k = 1: the residue contact still receives one kB T x change in total."""
    df = residue_pair([3.0, 1.5, 0.2, 0.05])
    n = lj.compute_n_eff(df, weights=lj.n_eff_energy_weights(df))
    q = np.array([0.6, 0.5, 0.4, 0.3]) / 0.6
    assert np.isclose((q / n).sum(), 1.0)


def test_floor_scales_the_total_and_keeps_the_shares():
    df = floor_rows(n_eff=1.0)
    df["n_eff_res"] = 1.0
    df["n_eff"] = [1.0, 2.0, 4.0, 8.0, 8.0]  # energy-weighted shares
    out, _ = lj.n_eff_bond_floor(df, peptide())
    assert np.allclose(out["n_eff"], np.array([1.0, 2.0, 4.0, 8.0, 8.0]) * 4.0)  # floor 4 / unweighted 1
    # unweighted rows behave as before
    df2 = floor_rows(n_eff=1.0)
    df2["n_eff_res"] = df2["n_eff"]
    out2, _ = lj.n_eff_bond_floor(df2, peptide())
    assert (out2["n_eff"] == 4.0).all()


def test_argument_default_and_choices():
    assert arguments.args_dict["--n_eff_weight"]["default"] == "none"
    assert arguments.args_dict["--n_eff_weight"]["choices"] == ["none", "energy"]
