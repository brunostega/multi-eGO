import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "tools", "cmap_builder"))

import lower_barriers as lb  # noqa: E402

KT = lb.KB * 300.0


def _frames(n=400_000, seed=1):
    """Synthetic phi/psi frames: alpha_R, PII and beta wells on a thin uniform background."""
    rng = np.random.default_rng(seed)
    parts = []
    for (p, s, w, f) in ((-65, -40, 15, 0.15), (-70, 145, 15, 0.45), (-125, 135, 15, 0.35)):
        k = int(n * f)
        parts.append(np.c_[rng.normal(p, w, k), rng.normal(s, w, k)])
    k = n - sum(len(x) for x in parts)
    parts.append(rng.uniform(-180, 180, (k, 2)))
    x = np.vstack(parts)
    x = (x + 180.0) % 360.0 - 180.0
    return x[:, 0], x[:, 1]


def test_ramp_is_monotone_and_bounded():
    x = np.linspace(-0.5, 1.5, 2001)
    r = lb.ramp(x)
    assert r[0] == 0.0 and r[-1] == 1.0
    assert np.all(np.diff(r) >= -1e-12)
    assert np.max(np.diff(r) / np.diff(x)) <= lb.RAMP_SLOPE + 1e-6


def test_ridge_mask_leaves_helical_core_and_pii_bottom_alone():
    phi, psi = np.meshgrid(np.arange(-100, -29, 5.0), np.arange(-67, -6, 5.0))
    assert np.all(lb.ridge_mask(phi, psi) == 0.0)
    assert lb.ridge_mask(np.array([-100.0]), np.array([60.0]))[0] == 1.0
    assert lb.ridge_mask(np.array([-70.0]), np.array([150.0]))[0] == 0.0
    # GLY: mirror image on the alpha_L side
    assert lb.ridge_mask(np.array([100.0]), np.array([-60.0]), mirror=True)[0] == 1.0


def test_lower_one_lowers_barrier_and_keeps_core():
    phi, psi = _frames()
    grid = np.zeros((72, 72))
    new, info = lb.lower_one(phi, psi, grid, KT, delta=3.0, min_barrier=KT)
    assert info["delta"] > 0.0
    assert info["barrier_after"][0] < info["barrier_before"][0] - 0.5 * info["delta"]
    # helical core population (index 0) is kept
    assert abs(info["pops_after"][0] - info["pops_before"][0]) < 1e-3
    assert np.all(np.isfinite(new))
