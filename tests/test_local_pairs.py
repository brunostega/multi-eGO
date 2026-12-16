"""
learn_local_pairs: which local pairs (4-5 bonds) depend on a backbone phi/psi torsion (ported from openmm2;
default "all" here, which keeps the current behaviour).
"""

import types

import pandas as pd
import pytest

from multiego import bonded

# Ace C, O | residue 2: N H CA CB C O, side chain CG CD CE CZ | residue 3: N H CA
ATOMS = [
    (1, "C", 1),
    (2, "O", 1),
    (3, "N", 2),
    (4, "H", 2),
    (5, "CA", 2),
    (6, "CB", 2),
    (7, "C", 2),
    (8, "O", 2),
    (9, "N", 3),
    (10, "H", 3),
    (11, "CA", 3),
    (12, "CG", 2),
    (13, "CD", 2),
    (14, "CE", 2),
    (15, "CZ", 2),
]
BONDS = [(1, 2), (1, 3), (3, 4), (3, 5), (5, 6), (5, 7), (7, 8), (7, 9), (9, 10), (9, 11), (6, 12), (12, 13)]
BONDS += [(13, 14), (14, 15)]


def ensemble():
    top = pd.DataFrame(
        {
            "molecule_name": "X",
            "number": [str(n) for n, _, _ in ATOMS],
            "sb_type": [f"{name}_X_{res}" for _, name, res in ATOMS],
            "name": [name for _, name, _ in ATOMS],
            "resnum": [str(res) for _, _, res in ATOMS],
        }
    )
    return types.SimpleNamespace(topology_dataframe=top, bond_pairs={"X": [(str(a), str(b)) for a, b in BONDS]})


@pytest.mark.parametrize(
    "a, b, expected",
    [
        ("O_X_1", "C_X_2", True),  # O(i-1)..C(i): phi
        ("H_X_2", "O_X_2", True),  # H(i)..O(i): phi, psi
        ("O_X_1", "O_X_2", True),  # O(i-1)..O(i), 5 bonds: phi, psi
        ("H_X_2", "H_X_3", True),  # H(i)..H(i+1), 5 bonds: phi, psi
        ("CB_X_2", "H_X_3", True),  # CB(i)..H(i+1): psi
        ("O_X_1", "CB_X_2", True),  # O(i-1)..CB(i): phi
        ("CD_X_2", "C_X_2", False),  # CD(i)..C(i): chi1, chi2 only
        ("CB_X_2", "CZ_X_2", False),  # within the side chain
    ],
)
def test_phipsi_dependent_pairs(a, b, expected):
    pairs = bonded.phipsi_dependent_pairs(ensemble())
    assert ((a, b) in pairs) is expected
    assert ((b, a) in pairs) is expected


def test_only_local_pairs():
    pairs = bonded.phipsi_dependent_pairs(ensemble())
    # 1-4 pairs (3 bonds) and pairs beyond max_bond_separation are not included
    assert ("O_X_2", "H_X_3") not in pairs  # 3 bonds
    assert ("O_X_1", "H_X_3") not in pairs  # 6 bonds


@pytest.mark.parametrize(
    "value, ok", [("no_phipsi", True), ("none", True), ("all", True), ("torsion", True), ("some", False)]
)
def test_option_validation(value, ok):
    from multiego import arguments

    args = arguments.build_parser().parse_args(["--system", "s", "--egos", "mg"])
    args.input_refs = []
    args = arguments.combine_configurations([{"learn_local_pairs": value}], args, arguments.args_dict_global)
    if ok:
        arguments.validate_args(args)
        assert args.learn_local_pairs == value
    else:
        with pytest.raises(ValueError, match="learn_local_pairs"):
            arguments.validate_args(args)


def test_default_is_all():
    from multiego import arguments

    assert arguments.build_parser().parse_args(["--system", "s", "--egos", "mg"]).learn_local_pairs == "all"


@pytest.mark.parametrize("mode, expected", [("all", [False, False, False]), ("none", [True, True, False])])
def test_local_frozen_mask_all_none(mode, expected):
    from multiego import lj

    df = pd.DataFrame(
        {
            "ai": ["O_X_1", "CD_X_2", "O_X_1"],
            "aj": ["C_X_2", "C_X_2", "C_X_2"],
            "same_chain": [True, True, False],
            "bond_distance": [4, 4, 4],
        }
    )
    assert lj.local_frozen_mask(df, ensemble(), mode).tolist() == expected


def test_local_frozen_mask_no_phipsi():
    from multiego import lj

    df = pd.DataFrame(
        {
            "ai": ["O_X_1", "CD_X_2", "CB_X_2"],
            "aj": ["C_X_2", "C_X_2", "CZ_X_2"],
            "same_chain": [True, True, True],
            "bond_distance": [4, 4, 4],
        }
    )
    assert lj.local_frozen_mask(df, ensemble(), "no_phipsi").tolist() == [True, False, False]


# ---------------------------------------------------------------- learn_local_pairs torsion
# Peptide of 6 residues: N H CA CB C O each; residue 3 carries a phenyl ring (CG CD1 CE1 CZ CE2 CD2).
def peptide(disulfide=False):
    atoms, bonds, n = [], [], 0
    idx = {}

    def add(name, res, resname):
        nonlocal n
        n += 1
        atoms.append((n, name, res, resname))
        idx[(name, res)] = n

    for r in range(1, 7):
        rn = "PHE" if r == 3 else ("CYS" if disulfide and r in (2, 5) else "ALA")
        for name in ("N", "H", "CA", "CB", "C", "O"):
            add(name, r, rn)
        bonds += [(idx[("N", r)], idx[("H", r)]), (idx[("N", r)], idx[("CA", r)]), (idx[("CA", r)], idx[("CB", r)])]
        bonds += [(idx[("CA", r)], idx[("C", r)]), (idx[("C", r)], idx[("O", r)])]
        if r > 1:
            bonds.append((idx[("C", r - 1)], idx[("N", r)]))
    ring = ["CG", "CD1", "CE1", "CZ", "CE2", "CD2"]
    for name in ring:
        add(name, 3, "PHE")
    bonds.append((idx[("CB", 3)], idx[("CG", 3)]))
    bonds += [(idx[(ring[k], 3)], idx[(ring[(k + 1) % 6], 3)]) for k in range(6)]
    if disulfide:
        add("SG", 2, "CYS")
        add("SG", 5, "CYS")
        bonds += [(idx[("CB", 2)], idx[("SG", 2)]), (idx[("CB", 5)], idx[("SG", 5)]), (idx[("SG", 2)], idx[("SG", 5)])]
    top = pd.DataFrame(
        {
            "molecule_name": "P",
            "number": [str(a[0]) for a in atoms],
            "sb_type": [f"{a[1]}_P_{a[2]}" for a in atoms],
            "name": [a[1] for a in atoms],
            "resnum": [str(a[2]) for a in atoms],
            "resname": [a[3] for a in atoms],
        }
    )
    return types.SimpleNamespace(topology_dataframe=top, bond_pairs={"P": [(str(a), str(b)) for a, b in bonds]})


@pytest.mark.parametrize(
    "a, b, cls, window",
    [
        ("CA_P_2", "CA_P_4", "A", None),  # 6 bonds, phi/psi of residue 3 only
        ("O_P_2", "H_P_4", "A", None),  # gamma-turn H-bond
        ("CD1_P_3", "O_P_3", "A", None),  # chi1, chi2, psi of residue 3
        ("CB_P_3", "CZ_P_3", "rigid", None),  # across the ring
        ("O_P_2", "N_P_5", "B", (3, 4)),  # i -> i+3 turn: residues 3, 4
        ("O_P_1", "H_P_5", "B", (2, 4)),  # i -> i+4 helical H-bond: residues 2-4
        ("CB_P_2", "N_P_4", "B", (2, 3)),  # side chain - neighbour backbone: psi 2, phi/psi 3
        ("CB_P_1", "N_P_5", "C", None),  # residues 1-4: span 4
    ],
)
def test_torsion_pair_classes(a, b, cls, window):
    classes = bonded.torsion_pair_classes(peptide())
    assert classes[(a, b)] == (cls, window)
    assert classes[(b, a)] == (cls, window)


def test_torsion_pair_classes_far_and_bonded():
    classes = bonded.torsion_pair_classes(peptide())
    assert ("O_P_1", "H_P_6") not in classes  # 5 residues apart: always C, not listed
    assert ("O_P_2", "H_P_3") not in classes  # 3 bonds: bonded


def test_torsion_pair_classes_disulfide_loop():
    # the backbone between residues 2 and 5 is part of the disulfide loop: no free torsion there
    classes = bonded.torsion_pair_classes(peptide(disulfide=True))
    assert classes[("CA_P_2", "CA_P_4")] == ("C", None)
    assert classes[("CA_P_5", "O_P_6")][0] in ("A", "B")  # outside the loop


def test_compute_n_eff_group_keys():
    from multiego import lj

    df = pd.DataFrame(
        {
            "ai": ["O_P_1", "O_P_2", "C_P_1"],
            "aj": ["H_P_5", "N_P_5", "N_P_4"],
            "molecule_name_ai": "P",
            "molecule_name_aj": "P",
            "same_chain": True,
            "source": "md",
            "reference": "ref",
            "probability": [0.4, 0.2, 0.3],
            "rc_probability": [0.0, 0.0, 0.0],
            "md_threshold": 0.01,
            "learned": 1,
        }
    )
    # by residue pair: three different pairs, n_eff 1 each; by window: one group, 0.9 / 0.4
    assert list(lj.compute_n_eff(df)) == [1.0, 1.0, 1.0]
    n = lj.compute_n_eff(df, group_keys=["w", "w", "w"])
    assert n == pytest.approx([0.9 / 0.4] * 3)


def _sse_rows(local_class):
    return pd.DataFrame(
        {
            "ai": ["O_P_1", "CB_P_1"],
            "aj": ["H_P_5", "CB_P_9"],
            "probability": [0.3, 0.3],
            "rc_probability": [0.001, 0.001],
            "md_threshold": 0.01,
            "p_floor": 0.001,
            "epsilon_0": 0.3,
            "temperature": 300.0,
            "n_eff": [2.0, 2.0],
            "n_eff_window": [8.0, float("nan")],
            "local_class": local_class,
            "epsilon_prior": [3.45, 0.1],
            "sigma_prior": [0.17, 0.4],
            "mg_epsilon": [3.45, 0.1],
            "mg_sigma": [0.17, 0.4],
            "distance": [0.18, 0.45],
            "rc_distance": [0.19, 0.46],
            "rep": 1e-6,
        }
    )


@pytest.mark.parametrize("scale", ["temperature", "epsilon0"])
def test_class_b_energy_only_window_shared(scale):
    import argparse
    from multiego import lj

    p = argparse.Namespace(scale=scale)
    normal = lj.set_sig_epsilon(_sse_rows(["C", "C"]), p)
    torsion = lj.set_sig_epsilon(_sse_rows(["B", "C"]), p)
    # class B: correction divided by n_eff_window instead of n_eff (8 vs 2), sigma of the prior
    d_normal = normal["epsilon"].iloc[0] - 3.45
    d_b = torsion["epsilon"].iloc[0] - 3.45
    assert d_b == pytest.approx(d_normal * 2.0 / 8.0)
    assert torsion["sigma"].iloc[0] == pytest.approx(0.17)
    assert normal["sigma"].iloc[0] == pytest.approx(0.18 / 2 ** (1 / 6))
    # class C row unchanged
    assert torsion["epsilon"].iloc[1] == pytest.approx(normal["epsilon"].iloc[1])
    assert torsion["sigma"].iloc[1] == pytest.approx(normal["sigma"].iloc[1])
