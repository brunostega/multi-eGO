#!/usr/bin/env python3
"""
Backbone hydrogen-bond map of one simulation.

For every frame, a backbone H-bond NH(i) -> O(j) is counted when

    r(H...O) < --cutoff (nm)   and   angle N-H...O > --angle (deg)

(defaults 0.25 nm / 120 deg). Only backbone donors (amide H: H or HN; the
N-terminal NH3+ and prolines are skipped) and backbone acceptors (O, and
the C-terminal O1/O2/OT1/OT2/OC1/OC2) are used. Residues are numbered by
their order in the chain (all-atom and multi-eGO topologies give
directly comparable outputs).

Separations follow the multi-eGO H-bond term: local = |i-j| 3-4
(i -> i-4: alpha, i -> i-3: 3_10 / turn), non-local = |i-j| >= 5.

Outputs (prefix --out, default "hbond"):
  <out>_map.dat             probability matrix, rows = donor residue, cols = acceptor residue
  <out>_residue.dat         per residue (donor NH(i)):
                            p(i->i-4), p(i->i-3), p(i->i+4), p(i->i+3) and the
                            number of non-local H-bonds made by residue i
                            (as donor or acceptor), each with a block standard error
  <out>_summary.dat         mean H-bonds per frame by class
  <out>.png                 map, per-residue alpha / 3_10 / non-local,
                            non-local H-bonds by antiparallel (i+j) and parallel (j-i) register

Usage:
  python hbond_map.py --traj md.xtc --top md.pdb [--out hbond] [--show]

Topology: any file mdtraj reads with atom names (gro, pdb). A .tpr is
not readable by mdtraj: write a gro/pdb first (e.g. gmx editconf -f topol.tpr -o top.pdb).
Trajectories should have whole molecules (gmx trjconv -pbc mol).
Requires: numpy, matplotlib, mdtraj.
"""

import argparse
import sys

import numpy as np

DONOR_H = ("H", "HN")
ACCEPTORS = ("O", "O1", "O2", "OT1", "OT2", "OC1", "OC2", "OXT")
LOCAL = (3, 4)
NONLOCAL = 5


def parse():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--traj", required=True, help="trajectory (xtc, trr, dcd, ...)")
    p.add_argument("--top", required=True, help="topology with atom names (gro/pdb)")
    p.add_argument("--cutoff", type=float, default=0.25, help="H...O distance cutoff, nm (default 0.25)")
    p.add_argument("--angle", type=float, default=120.0, help="minimum N-H...O angle, deg (default 120)")
    p.add_argument("--begin", type=int, default=0, help="first frame (default 0)")
    p.add_argument("--end", type=int, default=None, help="last frame, exclusive (default: all)")
    p.add_argument("--skip", type=int, default=1, help="use one frame every SKIP (default 1)")
    p.add_argument("--chunk", type=int, default=1000, help="frames read at a time (default 1000)")
    p.add_argument("--blocks", type=int, default=5, help="blocks for the standard errors (default 5)")
    p.add_argument("--first-residue", type=int, default=1, help="number of the first residue (default 1)")
    p.add_argument("--out", default="hbond", help="output prefix (default hbond)")
    p.add_argument("--show", action="store_true", help="show the plot (the png is written anyway)")
    return p.parse_args()


def backbone_sites(top):
    """Donor triplets (N, H, residue) and acceptors (O, residue), residues by chain order."""
    residues = [r for r in top.residues if r.is_protein]
    if not residues:  # multi-eGO / unusual residue names: take every residue with a backbone N
        residues = [r for r in top.residues if any(a.name == "N" for a in r.atoms)]
    donors, acceptors = [], []
    for k, res in enumerate(residues):
        names = {a.name: a.index for a in res.atoms}
        h = next((names[x] for x in DONOR_H if x in names), None)
        if h is not None and "N" in names:  # N-terminal H1/H2/H3 and Pro have no H/HN
            donors.append((names["N"], h, k))
        for x in ACCEPTORS:
            if x in names:
                acceptors.append((names[x], k))
    return donors, acceptors, len(residues)


def hbond_series(traj, top, a):
    """Per-frame boolean H-bond matrix (frames, n_res, n_res), donor residue x acceptor residue."""
    import mdtraj as md

    topology = md.load_topology(top)
    donors, acceptors, nres = backbone_sites(topology)
    if not donors or not acceptors:
        sys.exit(f"{top}: no backbone donors/acceptors found (atom names H/HN, O)")
    # all donor-acceptor pairs, skipping the same residue
    pairs = [(d, ac) for d in donors for ac in acceptors if d[2] != ac[1]]
    ho = np.array([[d[1], ac[0]] for d, ac in pairs])
    nho = np.array([[d[0], d[1], ac[0]] for d, ac in pairs])
    di = np.array([d[2] for d, _ in pairs])
    aj = np.array([ac[1] for _, ac in pairs])
    cos_min = np.cos(np.deg2rad(a.angle))

    frames = []
    seen = 0
    for chunk in md.iterload(traj, top=topology, chunk=a.chunk):
        idx = np.arange(seen, seen + chunk.n_frames)
        seen += chunk.n_frames
        keep = (idx >= a.begin) & ((idx - a.begin) % a.skip == 0)
        if a.end is not None:
            keep &= idx < a.end
        if not keep.any():
            if a.end is not None and seen >= a.end:
                break
            continue
        chunk = chunk[np.where(keep)[0]]
        r = md.compute_distances(chunk, ho)
        ang = md.compute_angles(chunk, nho)  # angle at H
        hb = (r < a.cutoff) & (np.cos(ang) < cos_min)
        m = np.zeros((chunk.n_frames, nres, nres), dtype=bool)
        # several acceptor atoms of one residue (C-terminus): logical or
        for f in range(chunk.n_frames):
            sel = hb[f]
            m[f, di[sel], aj[sel]] = True
        frames.append(m)
        if a.end is not None and seen >= a.end:
            break
    if not frames:
        sys.exit(f"{traj}: no frames selected")
    return np.concatenate(frames), nres


def block_mean_se(x, nblocks):
    """Mean over frames (axis 0) and standard error from block averages."""
    mean = x.mean(axis=0)
    n = x.shape[0]
    if nblocks < 2 or n < 2 * nblocks:
        return mean, np.full_like(mean, np.nan, dtype=float)
    blocks = np.array([b.mean(axis=0) for b in np.array_split(x, nblocks)])
    return mean, blocks.std(axis=0, ddof=1) / np.sqrt(nblocks)


def per_residue(hb, nres):
    """Per-frame per-residue series: i->i-4, i->i-3, i->i+4, i->i+3, non-local count."""
    nf = hb.shape[0]
    out = {k: np.zeros((nf, nres)) for k in ("a_m4", "a_m3", "a_p4", "a_p3", "nonlocal")}
    for i in range(nres):
        for s, key in ((-4, "a_m4"), (-3, "a_m3"), (4, "a_p4"), (3, "a_p3")):
            if 0 <= i + s < nres:
                out[key][:, i] = hb[:, i, i + s]
    far = np.abs(np.subtract.outer(np.arange(nres), np.arange(nres))) >= NONLOCAL
    nl = hb & far
    out["nonlocal"] = nl.sum(axis=2) + nl.sum(axis=1)  # as donor + as acceptor
    return out


def classes(hb, nres):
    sep = np.abs(np.subtract.outer(np.arange(nres), np.arange(nres)))
    res = {}
    for name, mask in (
        ("i->i+-1,2", sep <= 2),
        ("i->i-3", np.tril(sep == 3)),
        ("i->i-4", np.tril(sep == 4)),
        ("i->i+3", np.triu(sep == 3)),
        ("i->i+4", np.triu(sep == 4)),
        ("non-local |i-j|>=5", sep >= NONLOCAL),
        ("all", sep >= 1),
    ):
        res[name] = (hb & mask).sum(axis=(1, 2))
    return res


def main():
    a = parse()
    hb, nres = hbond_series(a.traj, a.top, a)
    print(f"{a.traj}: {hb.shape[0]} frames, {nres} residues")
    resid = np.arange(nres) + a.first_residue

    pmap = hb.mean(axis=0)
    np.savetxt(
        f"{a.out}_map.dat",
        pmap,
        fmt="%.5f",
        header=f"P(NH(i) -> O(j)), rows i = donor residue, cols j = acceptor residue, first residue {a.first_residue}",
    )
    perres = {k: block_mean_se(v, a.blocks) for k, v in per_residue(hb, nres).items()}
    summ = {k: block_mean_se(v.astype(float), a.blocks) for k, v in classes(hb, nres).items()}

    cols = ["a_m4", "a_m3", "a_p4", "a_p3", "nonlocal"]
    names = {"a_m4": "p(i->i-4)", "a_m3": "p(i->i-3)", "a_p4": "p(i->i+4)", "a_p3": "p(i->i+3)", "nonlocal": "n_nonlocal"}
    with open(f"{a.out}_residue.dat", "w") as f:
        f.write("# resid " + " ".join(f"{names[c]}{s}" for c in cols for s in ("", "_se")) + "\n")
        for i in range(nres):
            row = [f"{resid[i]:d}"]
            for c in cols:
                m, se = perres[c]
                row += [f"{m[i]:.4f}", f"{se[i]:.4f}"]
            f.write(" ".join(row) + "\n")

    with open(f"{a.out}_summary.dat", "w") as f:
        f.write(f"# {a.traj}: {hb.shape[0]} frames\n")
        f.write("# mean number of backbone H-bonds per frame (block standard error)\n")
        for k, (m, se) in summ.items():
            f.write(f"{k:22s} {m:7.3f} ({se:.3f})\n")
    print(open(f"{a.out}_summary.dat").read())

    plot(a, pmap, perres, resid, nres)


def plot(a, pmap, perres, resid, nres):
    import matplotlib

    if not a.show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ext = [resid[0] - 0.5, resid[-1] + 0.5, resid[0] - 0.5, resid[-1] + 0.5]
    fig, axs = plt.subplots(3, 3, figsize=(15, 13))

    # map
    ax = axs[0, 0]
    im = ax.imshow(pmap.T, origin="lower", extent=ext, cmap="Greys", vmin=0, vmax=max(pmap.max(), 1e-9))
    ax.plot(ext[:2], ext[:2], lw=0.4, color="tab:red")
    ax.set_title("P(NH(i) → O(j))")
    ax.set_xlabel("donor residue i")
    ax.set_ylabel("acceptor residue j")
    fig.colorbar(im, ax=ax, fraction=0.046)

    # same map, log scale, to see the rare non-local H-bonds
    ax = axs[0, 1]
    with np.errstate(divide="ignore"):
        lg = np.log10(np.where(pmap > 0, pmap, np.nan))
    im = ax.imshow(lg.T, origin="lower", extent=ext, cmap="viridis", vmin=max(np.nanmin(lg), -4) if np.isfinite(lg).any() else -4, vmax=0)
    ax.plot(ext[:2], ext[:2], lw=0.4, color="tab:red")
    ax.set_title("log10 P(NH(i) → O(j))")
    ax.set_xlabel("donor residue i")
    ax.set_ylabel("acceptor residue j")
    fig.colorbar(im, ax=ax, fraction=0.046)

    def band(ax, key, title, color):
        m, se = perres[key]
        ax.plot(resid, m, color=color, lw=1.5)
        if np.isfinite(se).any():
            ax.fill_between(resid, m - se, m + se, color=color, alpha=0.25, lw=0)
        ax.set_title(title)
        ax.set_xlabel("residue")
        ax.set_xlim(resid[0] - 0.5, resid[-1] + 0.5)
        ax.set_ylim(bottom=0)

    band(axs[0, 2], "a_p4", "p(NH(i) → O(i+4)) (reverse)", "tab:gray")
    band(axs[1, 0], "a_m4", "α: p(NH(i) → O(i−4))", "tab:red")
    band(axs[1, 1], "a_m3", "3₁₀/turn: p(NH(i) → O(i−3))", "tab:orange")
    band(axs[1, 2], "nonlocal", "non-local H-bonds of residue i (|i−j| ≥ 5)", "tab:blue")
    axs[1, 2].set_ylabel("H-bonds per frame")

    # registers of the non-local H-bonds: antiparallel (constant i+j) and parallel (constant j-i)
    ii, jj = np.meshgrid(np.arange(nres), np.arange(nres), indexing="ij")
    m = pmap * (np.abs(ii - jj) >= NONLOCAL)
    s_anti = np.bincount((ii + jj).ravel(), weights=m.ravel(), minlength=2 * nres - 1)
    s_par = np.bincount((jj - ii + nres - 1).ravel(), weights=m.ravel(), minlength=2 * nres - 1)
    ax = axs[2, 0]
    ax.bar(np.arange(2 * nres - 1) + 2 * a.first_residue, s_anti, color="tab:blue", width=0.9)
    ax.set_title("non-local H-bonds by antiparallel register")
    ax.set_xlabel("i + j (hairpin turn centre ≈ (i+j)/2)")
    ax.set_ylabel("H-bonds per frame")
    ax = axs[2, 1]
    ax.bar(np.arange(2 * nres - 1) - (nres - 1), s_par, color="tab:purple", width=0.9)
    ax.set_title("non-local H-bonds by parallel register")
    ax.set_xlabel("j − i (acceptor − donor)")
    ax.set_ylabel("H-bonds per frame")
    for ax in axs[2, :2]:
        ax.set_ylim(0, max(ax.get_ylim()[1], 0.05))

    # summary by class
    ax = axs[2, 2]
    summ = {
        "α (i→i−4)": perres["a_m4"][0].sum(),
        "3₁₀ (i→i−3)": perres["a_m3"][0].sum(),
        "i→i+3/+4": perres["a_p3"][0].sum() + perres["a_p4"][0].sum(),
        "non-local": perres["nonlocal"][0].sum() / 2,
    }
    ax.bar(list(summ), list(summ.values()), color=["tab:red", "tab:orange", "tab:gray", "tab:blue"])
    ax.set_title("H-bonds per frame by class")
    ax.set_ylabel("H-bonds per frame")

    fig.suptitle(f"{a.traj}: backbone H-bonds (r(H···O) < {a.cutoff} nm, ∠N-H···O > {a.angle:.0f}°)")
    fig.tight_layout()
    fig.savefig(f"{a.out}.png", dpi=130)
    print(f"wrote {a.out}.png")
    if a.show:
        plt.show()


if __name__ == "__main__":
    main()
