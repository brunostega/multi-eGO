"""
Learning of the hydrogen bond per donor/acceptor pair (``--hbond_learn``).

* the rule: depth offset eps_0 * x for same-chain H-O contacts seen in the training, plateau
  distance from d_MD/d_RC (or a global factor), donor/acceptor orientation, what is ignored;
* the OpenMM term: with no learned pairs the energy is unchanged; a learned offset and a learned
  plateau distance change exactly the energy of their pair.
"""

import json
import os

import numpy as np
import pandas as pd
import pytest

openmm = pytest.importorskip("openmm")
pytest.importorskip("h5py")

from multiego import hbond as hb  # noqa: E402
from multiego import lj  # noqa: E402
from multiego.openmm_backend import builder, paramfile  # noqa: E402

from test_openmm_hbond import BOX, energies, generate, positions  # noqa: E402

SETTINGS = hb.HBondSettings(10.0, 5.0)


def _prior():
    from multiego.nonbonded import TypePrior

    z = np.zeros((2, 2))
    prior = TypePrior(["H", "O"], np.zeros((2, 2), bool), z, z, z, z)
    prior.sb_role = {}
    for r in range(1, 21):
        for name in ("N", "H", "C", "O"):
            prior.sb_role[f"{name}_X_{r}"] = hb.ROLE_INDEX[name]
    return prior


def _rows():
    md_th, rc_th = 1e-3, 1e-4
    rows = [
        # ai, aj, same_chain, p_MD, p_RC, d_MD, d_RC
        ("H_X_5", "O_X_1", True, 0.5, 0.05, 0.17, 0.16),  # seen, reference forms it: r0 from the ratio
        ("O_X_2", "H_X_9", True, 0.2, 1e-5, 0.18, 0.0),  # reversed orientation, reference does not form it
        ("H_X_6", "O_X_2", True, 5e-4, 0.1, 0.17, 0.17),  # not seen in the training: not learned
        ("H_X_7", "O_X_3", False, 0.5, 0.1, 0.17, 0.17),  # other chain: not learned (intra-chain only)
        ("N_X_8", "O_X_3", True, 0.5, 0.1, 0.29, 0.29),  # N-O: not learned
    ]
    df = pd.DataFrame(
        rows, columns=["ai", "aj", "same_chain", "probability", "rc_probability", "distance", "rc_distance"]
    )
    return df.assign(md_threshold=md_th, rc_threshold=rc_th, epsilon_0=0.18)


def _x(p_md, p_rc, rc_th=1e-4):
    return np.log(p_md / max(p_rc, rc_th)) / np.log(1.0 / rc_th)


def test_rule_energy_and_distance():
    learned, summary = lj.learn_hbond_pairs(_rows(), _prior(), SETTINGS, "energy_distance")
    got = {(d, a): (de, r0) for d, a, de, r0 in learned}
    assert set(got) == {("H_X_5", "O_X_1"), ("H_X_9", "O_X_2")}  # donor first in both
    assert got[("H_X_5", "O_X_1")][0] == pytest.approx(0.18 * _x(0.5, 0.05))
    assert got[("H_X_9", "O_X_2")][0] == pytest.approx(0.18 * _x(0.2, 1e-5))
    # r0: ratio d_MD/d_RC where the reference forms the contact, else d_MD x r0 / median(d_RC)
    assert got[("H_X_5", "O_X_1")][1] == pytest.approx(SETTINGS.r0 * 0.17 / 0.16)
    assert got[("H_X_9", "O_X_2")][1] == pytest.approx(0.18 * SETTINGS.r0 / 0.16)
    assert "2 donor/acceptor pairs" in summary


def test_rule_options():
    rows, prior = _rows(), _prior()
    energy_only, _ = lj.learn_hbond_pairs(rows, prior, SETTINGS, "energy")
    assert all(np.isnan(r0) for *_, r0 in energy_only)
    own_eps0, _ = lj.learn_hbond_pairs(rows, prior, SETTINGS, "energy", epsilon_0=2.0)
    by_pair = {(d, a): de for d, a, de, _ in own_eps0}
    assert by_pair[("H_X_5", "O_X_1")] == pytest.approx(2.0 * _x(0.5, 0.05))
    assert lj.learn_hbond_pairs(rows, prior, SETTINGS, "none") == ([], "")


# ---------------------------------------------------------------------------
# OpenMM term
# ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def gb1(tmp_path_factory):
    path, _ = generate(tmp_path_factory.mktemp("hbl"), "hb", "--hbond", "--hbond_epsilon_local", "10")
    return paramfile.read(os.path.join(path, paramfile.DEFAULT_FILENAME))


def _with_learned(params, learned):
    attrs = dict(params.attrs)
    attrs.pop("hbond_learned", None)
    if learned is not None:
        attrs["hbond_learned"] = json.dumps(learned)
    return paramfile.MegoParameters(params.molecules, params.nonbonded, attrs, params.cmap)


def _pair_factors(x, mol, donor_res, acceptor_res, r0):
    """Distance factor and angular factors of one backbone hydrogen bond (numpy)."""
    names = [str(n) for n in mol.atoms["name"]]
    res = np.asarray(mol.atoms["resnum"], int)
    k = {(n, r): i for i, (n, r) in enumerate(zip(names, res))}
    n, h = x[k[("N", donor_res)]], x[k[("H", donor_res)]]
    o, c = x[k[("O", acceptor_res)]], x[k[("C", acceptor_res)]]

    def angle(a, b, c_):
        u, v = a - b, c_ - b
        return np.arccos(np.clip(u @ v / np.linalg.norm(u) / np.linalg.norm(v), -1, 1))

    def gauss(t, t0, w):
        return np.exp(-((t - np.deg2rad(t0)) ** 2) / (2 * np.deg2rad(w) ** 2)) * (t > np.pi / 2)

    s = SETTINGS
    radial = np.exp(-max(np.linalg.norm(h - o) - r0, 0) ** 2 / (2 * s.width**2))
    angular = gauss(angle(n, h, o), s.donor_theta0, s.donor_width) * gauss(
        angle(h, o, c), s.acceptor_theta0, s.acceptor_width
    )
    return radial, angular


def _helix_pair(params, x):
    """An i -> i-4 hydrogen bond of the GB1 helix that is formed in the structure."""
    mol = params.molecules["GB1"]
    for d in range(26, 37):
        radial, angular = _pair_factors(x, mol, d, d - 4, SETTINGS.r0)
        if radial * angular > 0.3:
            sb = {
                (str(n), int(r)): str(t)
                for n, r, t in zip(mol.atoms["name"], mol.atoms["resnum"], mol.atoms["sb_type"])
            }
            return d, sb[("H", d)], sb[("O", d - 4)], radial, angular
    raise AssertionError("no formed helical hydrogen bond in the test structure")


def test_no_learned_pairs_is_unchanged(gb1):
    x = positions()
    e0 = energies(builder.create_system_from_params(_with_learned(gb1, None), BOX), x)["H-bond"]
    e1 = energies(builder.create_system_from_params(_with_learned(gb1, []), BOX), x)["H-bond"]
    assert e1 == pytest.approx(e0, abs=1e-9)


def test_learned_offset_and_distance(gb1):
    x = positions()
    d, donor, acceptor, radial, angular = _helix_pair(gb1, x)
    base = energies(builder.create_system_from_params(_with_learned(gb1, None), BOX), x)["H-bond"]

    # depth offset only (r0 unchanged): the pair's energy changes by -d_eps x its geometric factor
    e = energies(builder.create_system_from_params(_with_learned(gb1, [[donor, acceptor, 2.5, float("nan")]]), BOX), x)
    assert e["H-bond"] - base == pytest.approx(-2.5 * radial * angular, rel=1e-6)

    # plateau distance only: the pair's distance factor changes, its depth (eps_local) does not
    r0 = 0.25
    radial_new, _ = _pair_factors(x, gb1.molecules["GB1"], d, d - 4, r0)
    e = energies(builder.create_system_from_params(_with_learned(gb1, [[donor, acceptor, 0.0, r0]]), BOX), x)
    assert e["H-bond"] - base == pytest.approx(-SETTINGS.epsilon_local * (radial_new - radial) * angular, rel=1e-6)
