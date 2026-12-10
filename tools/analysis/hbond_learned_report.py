#!/usr/bin/env python3
"""
Report the hydrogen bonds learned with --hbond_learn, from a mego_params.h5.

Prints, per class (i->i+3, i->i+4, non-local |dres| >= 5):
  - number of learned donor/acceptor pairs
  - depth offset d_eps (kJ/mol): range, median, how many stronger / weaker
  - plateau distance r0 (nm): range, median, how many longer / shorter than the default
  - the pairs with the largest changes
Writes <out>_pairs.dat (one line per learned pair) and <out>.png (residue x residue maps of
d_eps and r0 - default, plus histograms).

Usage:
  python hbond_learned_report.py mego_params.h5 [--out hbond_learned] [--top 10] [--show]
"""

import argparse
import json

import numpy as np


def parse():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("params", help="mego_params.h5 generated with --hbond_learn")
    p.add_argument("--out", default="hbond_learned", help="output prefix (default hbond_learned)")
    p.add_argument("--top", type=int, default=10, help="pairs listed with the largest changes (default 10)")
    p.add_argument("--tol", type=float, default=1e-4, help="nm; r0 changes below this count as unchanged")
    p.add_argument("--show", action="store_true", help="show the plot")
    return p.parse_args()


def resnum(sb):
    return int(str(sb).rsplit("_", 1)[1])


def main():
    a = parse()
    import h5py

    with h5py.File(a.params, "r") as f:
        raw = f.attrs.get("hbond_learned")
        settings = json.loads(f.attrs["hbond"]) if "hbond" in f.attrs else None
    if settings is None:
        raise SystemExit(f"{a.params}: no H-bond term (generated without --hbond)")
    if raw is None:
        raise SystemExit(f"{a.params}: no learned hydrogen bonds (generated without --hbond_learn, or none learned)")
    learned = json.loads(raw)
    r0_def = settings["r0"]
    eps_l, eps_nl, nl_sep = settings["epsilon_local"], settings["epsilon_nonlocal"], settings["nonlocal_separation"]

    rows = []
    for donor, acceptor, d_eps, r0 in learned:
        rd, ra = resnum(donor), resnum(acceptor)
        r0 = r0_def if (r0 is None or not np.isfinite(r0)) else r0
        sep = rd - ra
        cls = f"i->i{'-' if sep > 0 else '+'}{abs(sep)}" if abs(sep) < nl_sep else "non-local"
        base = eps_l if abs(sep) < nl_sep else eps_nl
        rows.append((donor, acceptor, rd, ra, cls, base, float(d_eps), float(r0)))

    print(f"{a.params}: {len(rows)} learned donor/acceptor pairs")
    print(f"default: eps_local {eps_l}, eps_nonlocal {eps_nl} kJ/mol, r0 {r0_def} nm\n")
    classes = sorted({r[4] for r in rows}, key=lambda c: (c == "non-local", c))
    print(f"{'class':10s} {'pairs':>5s}   {'d_eps median [min, max]':28s} {'stronger/weaker':>15s}   "
          f"{'r0 median [min, max]':28s} {'longer/shorter':>14s}")
    for c in classes + ["all"]:
        sel = [r for r in rows if c == "all" or r[4] == c]
        de = np.array([r[6] for r in sel])
        r0 = np.array([r[7] for r in sel])
        print(
            f"{c:10s} {len(sel):5d}   {np.median(de):+7.3f} [{de.min():+7.3f}, {de.max():+7.3f}]       "
            f"{(de > 0).sum():6d}/{(de < 0).sum():<6d}    {np.median(r0):.4f} [{r0.min():.4f}, {r0.max():.4f}]     "
            f"{(r0 > r0_def + a.tol).sum():6d}/{(r0 < r0_def - a.tol).sum():<6d}"
        )

    def show(title, key):
        print(f"\n{title}")
        for r in sorted(rows, key=key)[: a.top]:
            print(f"  NH({r[2]:3d}) -> O({r[3]:3d})  {r[4]:9s}  eps {r[5] + r[6]:6.2f} ({r[6]:+.3f})  r0 {r[7]:.4f} ({r[7] - r0_def:+.4f})")

    if any(r[6] != 0 for r in rows):
        show("largest depth increases:", lambda r: -r[6])
        show("largest depth decreases:", lambda r: r[6])
    if any(abs(r[7] - r0_def) > a.tol for r in rows):
        show("longest plateaus:", lambda r: -r[7])
        show("shortest plateaus:", lambda r: r[7])

    with open(f"{a.out}_pairs.dat", "w") as f:
        f.write("# donor acceptor res_donor res_acceptor class eps_default d_eps eps r0 r0-r0_default\n")
        for r in sorted(rows, key=lambda r: (r[2], r[3])):
            f.write(f"{r[0]} {r[1]} {r[2]} {r[3]} {r[4]} {r[5]:.3f} {r[6]:+.4f} {r[5] + r[6]:.4f} {r[7]:.4f} {r[7] - r0_def:+.4f}\n")
    print(f"\nwrote {a.out}_pairs.dat")

    import matplotlib

    if not a.show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import TwoSlopeNorm

    nres = max(max(r[2], r[3]) for r in rows)
    D = np.full((nres + 1, nres + 1), np.nan)
    R = np.full_like(D, np.nan)
    for r in rows:
        D[r[2], r[3]] = r[6]
        R[r[2], r[3]] = r[7] - r0_def
    fig, ax = plt.subplots(2, 2, figsize=(12, 10))
    ext = [0.5, nres + 0.5, 0.5, nres + 0.5]
    for k, (M, title, unit) in enumerate([(D, "depth offset d_eps", "kJ/mol"), (R, "r0 − default", "nm")]):
        lim = np.nanmax(np.abs(M)) if np.isfinite(M).any() and np.nanmax(np.abs(M)) > 0 else 1.0
        im = ax[0, k].imshow(M[1:, 1:].T, origin="lower", extent=ext, cmap="RdBu_r", norm=TwoSlopeNorm(0, -lim, lim))
        ax[0, k].plot(ext[:2], ext[:2], "k-", lw=0.4)
        ax[0, k].set_xlabel("donor residue (NH)")
        ax[0, k].set_ylabel("acceptor residue (O)")
        ax[0, k].set_title(f"{title} (blank = not learned)")
        fig.colorbar(im, ax=ax[0, k], fraction=0.046, label=unit)
    cols = {"non-local": "tab:gray"}
    for c in classes:
        de = [r[6] for r in rows if r[4] == c]
        dr = [r[7] - r0_def for r in rows if r[4] == c]
        col = cols.get(c, None)
        ax[1, 0].hist(de, bins=30, alpha=0.5, label=f"{c} ({len(de)})", color=col)
        ax[1, 1].hist(dr, bins=30, alpha=0.5, label=f"{c} ({len(dr)})", color=col)
    ax[1, 0].set_xlabel("d_eps (kJ/mol)")
    ax[1, 1].set_xlabel("r0 − default (nm)")
    for x in ax[1]:
        x.set_ylabel("pairs")
        x.axvline(0, color="k", lw=0.6)
        x.legend(fontsize=7)
    fig.suptitle(f"Learned hydrogen bonds: {a.params}")
    fig.tight_layout()
    fig.savefig(f"{a.out}.png", dpi=120)
    print(f"wrote {a.out}.png")
    if a.show:
        plt.show()


if __name__ == "__main__":
    main()
