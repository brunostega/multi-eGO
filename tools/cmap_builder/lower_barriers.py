#!/usr/bin/env python3
"""
Lower the alpha_R <-> PII/beta barrier of existing backbone CMAPs without changing
their equilibrium basin populations.

Why
---
The maps reproduce the Choi & Pappu targets, but the target is essentially empty on the
ridge between alpha_R and the PII/beta region (psi ~ 50-70 deg), so the height of that
barrier is set by the fit regularisation, not by data. In the model the barrier comes
almost entirely from the map (+9 to +17 kJ/mol at the saddle; the surface without the
map goes downhill there). Lowering it changes the kinetics of single-residue flips but,
with the compensation below, not the populations.

What
----
For every residue::

    U'(phi, psi) = U - delta_res * G(phi, psi) * ramp(h(phi, psi)) + sum_k c_k W_k(phi, psi)

* G: geometric band around the ridge, 1 for 15 <= psi <= 110 deg (cosine tapers to 0 at
  psi = 0 and 130 deg) on the phi < 0 side (1 for -150 <= phi <= -30, tapers to 0 at -175
  and -5 deg). GLY also gets the mirror image G(-phi, -psi). It never reaches the
  Lifson-Roig helical box (psi <= -7 deg).
* ramp(h): the lowering depends on the height h = F - F_aR of the free-energy surface
  (unbiased dipeptide histogram, smoothed 10 deg, + map) above the alpha_R core. It is 0
  below H0 = max(min_barrier, B - 1.5 delta), where the population is, and reaches the full
  delta at the saddle height B; in between it is linear with quadratic ends. The surface
  stays monotonic along the path (no new barrier) because delta_res * max(ramp') <= B - H0.
  The broad ridge between alpha_R and PII (psi ~ 30-100 deg) is lowered as a whole: a lower
  plateau is what makes the crossing faster.
* delta_res = min(delta, (B - H0) / max(ramp')): residues whose barrier from alpha_R is
  small get less, so that at least ~min_barrier (default 1 kT) is left.
* W_k: smooth windows on the basin interiors away from the ridge (helical core, rest of
  alpha_R with psi < 0, PII and beta with psi > 110 or < -120, alpha_L; GLY: the mirror images
  instead of alpha_L). The constants c_k are solved by exact reweighting of the unbiased
  dipeptide frames so that the helical core keeps its absolute population (it sets the
  Lifson-Roig v) and the other interiors keep their ratios. The lowered ridge gains some
  population (it is counted in the README "alpha_R basin" for psi < 50 and in PII/beta for
  psi > 50); that mass comes from the other interiors in proportion.
* PRO is copied unchanged by default (--keep).

Usage::

    python tools/cmap_builder/lower_barriers.py --cmap-dir multi-ego-basic.ff/cmap \\
        --sim runs/ --delta 4.5 --out multi-ego-basic.ff/cmap_lowbarrier_4p5

``--sim`` holds the runs WITHOUT phi/psi potential that the maps were fitted on
(``<RES>.xvg``, the same as for build_cmap.py).
"""

import argparse
import datetime
import heapq
import os
import shutil
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(HERE)), "src"))
from multiego.openmm_backend.cmap import read_cmap, write_cmap  # noqa: E402
from cmap_math import KB, BicubicMap  # noqa: E402
from build_cmap import read_rama, max_curvature, dg_al_ar  # noqa: E402


# ------------------------------------------------------------------ smooth windows
def _dang(a, b):
    return (np.asarray(a, float) - b + 180.0) % 360.0 - 180.0


def taper(x, lo0, lo1, hi1, hi0):
    """1 on [lo1, hi1], cosine down to 0 at lo0 and hi0, 0 outside (x not wrapped)."""
    x = np.asarray(x, float)
    out = np.zeros_like(x)
    out[(x >= lo1) & (x <= hi1)] = 1.0
    m = (x > lo0) & (x < lo1)
    out[m] = 0.5 - 0.5 * np.cos(np.pi * (x[m] - lo0) / (lo1 - lo0))
    m = (x > hi1) & (x < hi0)
    out[m] = 0.5 + 0.5 * np.cos(np.pi * (x[m] - hi1) / (hi0 - hi1))
    return out


def ridge_mask(phi, psi, mirror=False):
    m = taper(psi, 0.0, 15.0, 110.0, 130.0) * taper(phi, -175.0, -150.0, -30.0, -5.0)
    if mirror:
        m = np.maximum(m, ridge_mask(-np.asarray(phi), -np.asarray(psi)))
    return m


def _wrap_psi_low(psi):
    """psi in (-180, 180] mapped so that the PII/beta band (psi > 50 or < -120) is contiguous."""
    psi = np.asarray(psi, float)
    return np.where(psi < -60.0, psi + 360.0, psi)


def windows(phi, psi, mirror=False):
    """
    Smooth windows on the basin interiors, away from the ridge: helical core, rest of
    alpha_R (psi < 0), PII, beta (psi > 110 or < -120) and alpha_L (GLY: the mirror
    images of the first four instead of alpha_L).
    """
    phi = np.asarray(phi, float)
    psi = np.asarray(psi, float)
    core = taper(phi, -110.0, -95.0, -35.0, -20.0) * taper(psi, -77.0, -62.0, -12.0, 3.0)
    ar = taper(phi, -175.0, -160.0, -10.0, 5.0) * taper(psi, -130.0, -115.0, -10.0, 5.0)
    up = taper(_wrap_psi_low(psi), 100.0, 115.0, 235.0, 250.0)
    pii = taper(phi, -110.0, -95.0, -10.0, 5.0) * up
    beta = taper(phi, -195.0, -180.0, -105.0, -90.0) * up
    beta = beta + taper(phi, 165.0, 180.0, 195.0, 210.0) * up  # phi = -180 seen from +180
    w = [core, np.clip(ar - core, 0.0, None), pii, beta]
    if mirror:
        return w + windows(-phi, -psi, mirror=False)
    al = taper(phi, -5.0, 10.0, 170.0, 185.0) * taper(psi, -100.0, -85.0, 85.0, 100.0)
    return w + [al]


# ------------------------------------------------------------------ populations
def interior_populations(phi, psi, weights, mirror=False):
    """Populations of the basin interiors (away from the ridge), as fractions."""
    def one(p, s):
        up = (s > 110) | (s < -120)
        core = (p >= -100) & (p <= -30) & (s >= -67) & (s <= -7)
        return [
            core,
            (p < 0) & (s > -120) & (s < 0) & ~core,
            (p >= -100) & (p < 0) & up,
            (p < -100) & up,
        ]
    masks = one(phi, psi)
    if mirror:
        masks += one(-phi, -psi)
    else:
        masks += [(phi >= 0) & (psi > -90) & (psi < 90)]
    tot = weights.sum()
    return np.array([weights[m].sum() / tot for m in masks])


def report_populations(phi, psi, weights):
    """Core, alpha_R basin, PII, beta, alpha_L (the CMAP README basins) as fractions."""
    up = (psi > 50) | (psi < -120)
    masks = [
        (phi >= -100) & (phi <= -30) & (psi >= -67) & (psi <= -7),
        (phi < 0) & ~up,
        (phi >= -100) & (phi < 0) & up,
        (phi < -100) & up,
        (phi >= 0) & (psi > -90) & (psi < 90),
    ]
    tot = weights.sum()
    return np.array([weights[m].sum() / tot for m in masks])


def al_ar(phi, psi, weights):
    up = (psi > 50) | (psi < -120)
    ar = weights[(phi < 0) & ~up].sum()
    al = weights[(phi >= 0) & (psi > -90) & (psi < 90)].sum()
    return {"aR": ar / weights.sum(), "aL": al / weights.sum()}


# ------------------------------------------------------------------ barrier
def free_energy_surface(phi, psi, grid, kt, n=72):
    edges = np.linspace(-180.0, 180.0, n + 1)
    c = 0.5 * (edges[1:] + edges[:-1])
    h0, _, _ = np.histogram2d(psi, phi, bins=[edges, edges])
    with np.errstate(divide="ignore"):
        f0 = -kt * np.log(h0 / h0.sum())
    psi_g, phi_g = np.meshgrid(c, c, indexing="ij")
    f = f0 + BicubicMap(grid).energy(phi_g, psi_g)
    f = np.where(np.isfinite(f), f, np.nanmax(f[np.isfinite(f)]) + 50.0)
    return f - f.min(), phi_g, psi_g


def _minimax(f, a, b):
    n0, n1 = f.shape
    best = np.full(f.shape, np.inf)
    heap = []
    for i, j in zip(*np.nonzero(a)):
        best[i, j] = f[i, j]
        heapq.heappush(heap, (f[i, j], i, j))
    while heap:
        v, i, j = heapq.heappop(heap)
        if v > best[i, j]:
            continue
        if b[i, j]:
            return v
        for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            p, q = (i + di) % n0, (j + dj) % n1
            nv = max(v, f[p, q])
            if nv < best[p, q]:
                best[p, q] = nv
                heapq.heappush(heap, (nv, p, q))
    return np.inf


def barrier_ar_up(phi, psi, grid, kt, well=2.5):
    """Free-energy barrier (kJ/mol) from the alpha_R core to the PII/beta region."""
    f, ph, ps = free_energy_surface(phi, psi, grid, kt)
    box_ar = (ph > -100) & (ph < -30) & (ps > -67) & (ps < -7)
    box_up = (ph < -50) & ((ps > 110) | (ps < -150))
    fa, fb = f[box_ar].min(), f[box_up].min()
    s = _minimax(f, box_ar & (f < fa + well), box_up & (f < fb + well))
    return s - fa, s - fb


# ------------------------------------------------------------------ main step
RAMP_END = 0.2  # fraction of the ramp taken by each quadratic end
RAMP_SLOPE = 1.0 / (1.0 - RAMP_END)  # largest slope of ramp(x)


def ramp(x, e=RAMP_END):
    """0 for x <= 0, 1 for x >= 1, linear in between with quadratic (C1) ends of width e."""
    x = np.clip(np.asarray(x, float), 0.0, 1.0)
    a = RAMP_SLOPE
    out = a * (x - e / 2)
    lo = x < e
    out[lo] = a * x[lo] ** 2 / (2 * e)
    hi = x > 1 - e
    out[hi] = 1 - a * (1 - x[hi]) ** 2 / (2 * e)
    return out


def node_free_energy(phi, psi, grid, kt, sigma_deg=10.0):
    """F = F_unbiased + U on the map nodes, Gaussian-smoothed (periodic) to keep the change smooth."""
    n = grid.shape[0]
    step = 360.0 / n
    edges = -180.0 - step / 2 + step * np.arange(n + 1)  # bins centred on the nodes
    ph = (np.asarray(phi) + 180.0 + step / 2) % 360.0 - 180.0 - step / 2
    ps = (np.asarray(psi) + 180.0 + step / 2) % 360.0 - 180.0 - step / 2
    h0, _, _ = np.histogram2d(ps, ph, bins=[edges, edges])
    p = h0 / h0.sum() + 1e-9
    k = np.arange(n)
    k = np.minimum(k, n - k) * step
    g = np.exp(-0.5 * (k / sigma_deg) ** 2)
    g /= g.sum()
    fft = np.fft.rfft2
    p = np.fft.irfft2(fft(p) * fft(np.outer(g, g)), s=p.shape)
    f0 = -kt * np.log(np.clip(p, 1e-12, None))
    return f0 - f0.min() + grid


def lower_one(phi, psi, grid, kt, delta, min_barrier, mirror=False, tol=2e-4, maxit=40):
    n = grid.shape[0]
    nodes = -180.0 + 360.0 / n * np.arange(n)
    psi_n, phi_n = np.meshgrid(nodes, nodes, indexing="ij")  # rows psi, cols phi

    b_ar, b_up = barrier_ar_up(phi, psi, grid, kt)

    # Height-dependent lowering on the ridge: below H0 above the alpha_R core nothing changes
    # (that is where the population is), the full delta applies from the saddle height B up.
    # F' = F - delta * ramp((F - F_aR - H0) / (B - H0)) stays monotonic in F (no new barrier)
    # as long as delta * RAMP_SLOPE <= B - H0.
    f_nodes = node_free_energy(phi, psi, grid, kt)
    core_n = (phi_n >= -100) & (phi_n <= -30) & (psi_n >= -67) & (psi_n <= -7)
    f_ar = f_nodes[core_n].min()
    h0 = max(min_barrier, b_ar - 1.5 * delta)
    d = float(np.clip(min(delta, (b_ar - h0) / RAMP_SLOPE), 0.0, None))
    r_nodes = ramp((f_nodes - f_ar - h0) / max(b_ar - h0, 1e-6))
    m_nodes = ridge_mask(phi_n, psi_n, mirror) * r_nodes
    # compensation acts on the basin interiors only, never where the map is lowered
    w_nodes = [wn * (1.0 - m_nodes) for wn in windows(phi_n, psi_n, mirror)]
    base = grid - d * m_nodes

    e0 = BicubicMap(grid).energy(phi, psi)
    w0 = np.exp(-(e0 - e0.min()) / kt)
    p0 = interior_populations(phi, psi, w0, mirror)

    # energies at the frames are linear in the node values, so evaluate each piece once
    e_base = BicubicMap(base).energy(phi, psi)
    e_win = np.array([BicubicMap(wn).energy(phi, psi) for wn in w_nodes])

    def pops(cvec):
        e = e_base + cvec @ e_win
        w = np.exp(-(e - e.min()) / kt)
        return interior_populations(phi, psi, w, mirror), w

    # The helical core (and for GLY its mirror) keeps its absolute population: it sets the
    # Lifson-Roig v. The other interiors keep their ratios to PII; the small mass the lowered
    # ridge gains is taken from them proportionally.
    cores = [0, 4] if mirror else [0]
    others = [k for k in range(len(p0)) if k not in cores and k != 2]

    def resid(p):
        lp, lp0 = np.log(p), np.log(p0)
        return np.concatenate([lp[cores] - lp0[cores], (lp[others] - lp[2]) - (lp0[others] - lp0[2])])

    c = np.zeros(len(w_nodes))
    for _ in range(maxit):
        p, _w = pops(c)
        r = resid(p)
        if np.max(np.abs(r)) < tol:
            break
        jac = np.empty((len(r), len(c)))
        h = 0.05
        for k in range(len(c)):
            cc = c.copy()
            cc[k] += h
            jac[:, k] = (resid(pops(cc)[0]) - r) / h
        step = np.linalg.lstsq(jac, r, rcond=None)[0]
        c = c - np.clip(step, -2.0, 2.0)  # damped Newton (kJ/mol)
    p, w = pops(c)
    new = base + np.tensordot(c, np.array(w_nodes), axes=1)
    new -= new.min()
    nb_ar, nb_up = barrier_ar_up(phi, psi, new, kt)
    return new, {
        "delta": d,
        "barrier_before": (b_ar, b_up),
        "barrier_after": (nb_ar, nb_up),
        "pops_before": report_populations(phi, psi, w0),
        "pops_after": report_populations(phi, psi, w),
        "c": c,
        "dg_al_ar": (dg_al_ar(al_ar(phi, psi, w0), kt), dg_al_ar(al_ar(phi, psi, w), kt)),
        "curvature": (max_curvature(grid), max_curvature(new)),
        "neff": w.sum() ** 2 / (w ** 2).sum(),
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cmap-dir", required=True, help="input maps (<RES>.cmap)")
    ap.add_argument("--sim", required=True, help="runs without phi/psi potential (<RES>.xvg)")
    ap.add_argument("--delta", type=float, required=True, help="barrier reduction in kJ/mol")
    ap.add_argument("--min-barrier", type=float, default=None,
                    help="smallest barrier left from the alpha_R core, kJ/mol (default 1 kT)")
    ap.add_argument("--temperature", type=float, default=300.0)
    ap.add_argument("--residues", default=None, help="comma-separated subset (default: all maps)")
    ap.add_argument("--keep", default="PRO",
                    help="comma-separated residues copied unchanged (default PRO: its ring fixes phi, so the "
                    "alpha_R -> PII path is a different, psi-only crossing)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)

    kt = KB * args.temperature
    min_b = kt if args.min_barrier is None else args.min_barrier
    os.makedirs(args.out, exist_ok=True)
    names = sorted(f[:-5] for f in os.listdir(args.cmap_dir) if f.endswith(".cmap"))
    if args.residues:
        names = [r for r in names if r in args.residues.split(",")]
    rows = []
    for res in names:
        meta, grid = read_cmap(os.path.join(args.cmap_dir, f"{res}.cmap"))
        sim = os.path.join(args.sim, f"{res}.xvg")
        if not os.path.exists(sim):
            print(f"{res}: no simulation in {args.sim}, skipped", flush=True)
            continue
        if res in (args.keep or "").split(","):
            shutil.copy(os.path.join(args.cmap_dir, f"{res}.cmap"), os.path.join(args.out, f"{res}.cmap"))
            print(f"{res}: copied unchanged", flush=True)
            continue
        phi, psi = read_rama(sim)
        new, info = lower_one(phi, psi, grid, kt, args.delta, min_b, mirror=(res == "GLY"))
        out_meta = {
            "base": f"{os.path.basename(os.path.normpath(args.cmap_dir))}/{res}.cmap ({meta.get('created', '?')})",
            "barrier lowering": (
                f"-{info['delta']:.2f} kJ/mol on the alpha_R <-> PII/beta ridge, height-dependent ramp "
                f"(band psi 15-110 deg, tapers 0/130; phi -150..-30, tapers -175/-5{'; and mirror' if res == 'GLY' else ''}); "
                f"core population kept, interiors keep their ratios (window constants "
                f"{np.array2string(info['c'], precision=3, max_line_width=200)})"
            ),
            "barrier alpha_R -> PII/beta": f"{info['barrier_before'][0]:.1f} -> {info['barrier_after'][0]:.1f} kJ/mol",
            "max curvature": f"{info['curvature'][1]:.0f} kJ/mol/rad^2",
            "temperature": f"{args.temperature} K",
            "created": datetime.date.today().isoformat(),
        }
        write_cmap(os.path.join(args.out, f"{res}.cmap"), res, new, out_meta)
        rows.append((res, info))
        pb, pa = info["pops_before"] * 100, info["pops_after"] * 100
        print(
            f"{res}: delta {info['delta']:.2f}, barrier aR->up {info['barrier_before'][0]:.1f} -> "
            f"{info['barrier_after'][0]:.1f} (from up {info['barrier_before'][1]:.1f} -> {info['barrier_after'][1]:.1f}); "
            f"core/aR/PII/beta/aL {pb[0]:.2f}/{pb[1]:.1f}/{pb[2]:.1f}/{pb[3]:.1f}/{pb[4]:.2f} -> "
            f"{pa[0]:.2f}/{pa[1]:.1f}/{pa[2]:.1f}/{pa[3]:.1f}/{pa[4]:.2f}; curvature {info['curvature'][1]:.0f}",
            flush=True,
        )
    write_report(os.path.join(args.out, "README.md"), rows, args, kt)


def write_report(path, rows, args, kt):
    lines = [
        f"# Backbone CMAPs with a lowered alpha_R <-> PII/beta barrier (delta = {args.delta} kJ/mol)",
        "",
        f"Built {datetime.date.today().isoformat()} with `tools/cmap_builder/lower_barriers.py` from "
        f"`{args.cmap_dir}` at {args.temperature} K. Select with `--cmap_dir` when generating the model.",
        "",
        "U' = U - delta_res * G * ramp(F - F_aR) + sum_k c_k W_k (see the docstring of lower_barriers.py): the "
        "ridge between alpha_R and PII/beta (psi 15-110 deg on the phi < 0 side, mirrored for GLY) is lowered by "
        "delta_res where the free energy is near the saddle height, not where the population is; the helical-core "
        "population is kept exactly and the other basin interiors keep their ratios. The lowered ridge gains some "
        "population, which shows up in the alpha_R basin column (psi < 50) and slightly in PII. "
        f"delta_res is limited so that at least {kt if args.min_barrier is None else args.min_barrier:.2f} kJ/mol "
        "of barrier is left without making a new one. Expected speed-up of alpha_R <-> PII/beta flips "
        f"(transition-state theory): exp(delta_res/kT), {np.exp(args.delta / kt):.1f} for the full delta. "
        f"Copied unchanged: {args.keep or 'none'}.",
        "",
        "Barriers are free energies (kJ/mol) on the unbiased-run histogram + map surface, from the alpha_R core "
        "(and from the PII/beta side). Populations in %: input -> new map. Core = Lifson-Roig box "
        "(phi -100..-30, psi -67..-7).",
        "",
        "| res | delta_res | barrier from aR | barrier from PII/beta | core | aR basin | PII | beta | dG(aL-aR) | max curvature | eff. frames |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for res, i in rows:
        pb, pa = i["pops_before"] * 100, i["pops_after"] * 100
        lines.append(
            f"| {res} | {i['delta']:.2f} | {i['barrier_before'][0]:.1f} -> {i['barrier_after'][0]:.1f} | "
            f"{i['barrier_before'][1]:.1f} -> {i['barrier_after'][1]:.1f} | {pb[0]:.2f} -> {pa[0]:.2f} | "
            f"{pb[1]:.1f} -> {pa[1]:.1f} | {pb[2]:.1f} -> {pa[2]:.1f} | {pb[3]:.1f} -> {pa[3]:.1f} | "
            f"{i['dg_al_ar'][0]:.2f} -> {i['dg_al_ar'][1]:.2f} | {i['curvature'][0]:.0f} -> {i['curvature'][1]:.0f} | "
            f"{i['neff']:,.0f} |"
        )
    with open(path, "w") as fh:
        fh.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
