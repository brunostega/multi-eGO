#!/usr/bin/env python3
"""
2D histogram of the radius of gyration against the number of backbone H-bonds.

Inputs (GROMACS .xvg files of the same trajectory):
    gyrate : gmx gyrate output, column 1 = Rg (nm)
    hbnum  : gmx hbond -num output, column 1 = number of H-bonds

Frames are matched by time (only times present in both files are used).

Output: rg_hbond_2d.png (always written; --png to change the name), with
the probability of each (Rg, n_hbond) bin and the mean number of H-bonds at
each Rg overlaid. --show also displays it. --fes plots -ln P (in kT) instead
of P.

To compare training and model on the same axes and bins, add a second pair
of files with --compare:

    python rg_hbond_2d.py gyrate-taf.xvg hbnum.xvg
    python rg_hbond_2d.py gyrate-taf.xvg hbnum.xvg --label training \\
        --compare model_gyrate.xvg model_hbnum.xvg --compare-label model --begin 100000
"""
import argparse
import sys

import numpy as np


def read_xvg(path, column):
    """Time and one data column of a .xvg file (lines starting with # or @ are skipped)."""
    rows = []
    with open(path) as fh:
        for line in fh:
            if not line.strip() or line.lstrip().startswith(("#", "@", "&")):
                continue
            rows.append([float(x) for x in line.split()])
    if not rows:
        sys.exit(f"{path}: no data")
    data = np.array(rows)
    if data.shape[1] <= column:
        sys.exit(f"{path}: has {data.shape[1]} columns, column {column} requested")
    return data[:, 0], data[:, column]


def matched(gyrate, hbnum, rg_col, hb_col, begin, end, decimals=3):
    """Rg and n_hbond at the times present in both files, within [begin, end]."""
    t1, rg = read_xvg(gyrate, rg_col)
    t2, hb = read_xvg(hbnum, hb_col)
    k1, k2 = np.round(t1, decimals), np.round(t2, decimals)
    common, i1, i2 = np.intersect1d(k1, k2, return_indices=True)
    if len(common) == 0:
        sys.exit(f"{gyrate} and {hbnum} have no common times")
    sel = common >= begin
    if end is not None:
        sel &= common <= end
    if not sel.any():
        sys.exit("no frames left after --begin/--end")
    dropped = max(len(t1), len(t2)) - len(common)
    if dropped:
        print(f"note: {dropped} frames without a matching time were skipped")
    return common[sel], rg[i1][sel], hb[i2][sel]


def histogram(rg, hb, rg_edges, hb_edges):
    h, _, _ = np.histogram2d(rg, hb, bins=[rg_edges, hb_edges])
    return h / h.sum()


def mean_hb_per_rg(rg, hb, rg_edges, min_count=5):
    centers = 0.5 * (rg_edges[:-1] + rg_edges[1:])
    idx = np.digitize(rg, rg_edges) - 1
    out = np.full(len(centers), np.nan)
    for k in range(len(centers)):
        sel = idx == k
        if sel.sum() >= min_count:
            out[k] = hb[sel].mean()
    return centers, out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("gyrate", nargs="?", default="gyrate-taf.xvg", help="gmx gyrate output (default gyrate-taf.xvg)")
    ap.add_argument("hbnum", nargs="?", default="hbnum.xvg", help="gmx hbond -num output (default hbnum.xvg)")
    ap.add_argument("--label", default=None, help="title of the first data set")
    ap.add_argument("--compare", nargs=2, metavar=("GYRATE", "HBNUM"), help="second data set, same axes")
    ap.add_argument("--compare-label", default=None, help="title of the second data set")
    ap.add_argument("--rg-col", type=int, default=1, help="Rg column in the gyrate file (default 1)")
    ap.add_argument("--hb-col", type=int, default=1, help="H-bond column in the hbnum file (default 1)")
    ap.add_argument("--begin", type=float, default=0.0, help="first time to use, in the units of the files")
    ap.add_argument("--end", type=float, default=None, help="last time to use")
    ap.add_argument("--rg-bins", type=int, default=50, help="number of Rg bins (default 50)")
    ap.add_argument("--fes", action="store_true", help="plot -ln P (kT) instead of the probability")
    ap.add_argument("--png", default="rg_hbond_2d.png", help="plot file (default rg_hbond_2d.png)")
    ap.add_argument("--show", action="store_true", help="also display the plot")
    a = ap.parse_args()

    sets = [(a.label or a.gyrate, *matched(a.gyrate, a.hbnum, a.rg_col, a.hb_col, a.begin, a.end))]
    if a.compare:
        sets.append((a.compare_label or a.compare[0],
                     *matched(a.compare[0], a.compare[1], a.rg_col, a.hb_col, a.begin, a.end)))

    # common bins: Rg uniform, H-bonds one bin per integer
    rg_all = np.concatenate([s[2] for s in sets])
    hb_all = np.concatenate([s[3] for s in sets])
    rg_edges = np.linspace(rg_all.min(), rg_all.max() + 1e-9, a.rg_bins + 1)
    hb_edges = np.arange(np.floor(hb_all.min()) - 0.5, np.ceil(hb_all.max()) + 1.5, 1.0)

    for name, t, rg, hb in sets:
        r = np.corrcoef(rg, hb)[0, 1] if rg.std() > 0 and hb.std() > 0 else np.nan
        print(f"{name}: {len(t)} frames, Rg {rg.mean():.3f} +- {rg.std():.3f} nm, "
              f"H-bonds {hb.mean():.2f} +- {hb.std():.2f}, correlation Rg-Hbond {r:.2f}")

    import matplotlib

    if not a.show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    hists = [histogram(s[2], s[3], rg_edges, hb_edges) for s in sets]
    if a.fes:
        with np.errstate(divide="ignore"):
            maps = [-np.log(h) for h in hists]
        finite = np.concatenate([m[np.isfinite(m)] for m in maps])
        maps = [m - finite.min() for m in maps]
        vmin, vmax, clabel, cmap = 0.0, np.percentile(finite - finite.min(), 99), "-ln P (kT)", "viridis"
    else:
        maps = [np.where(h > 0, h, np.nan) for h in hists]
        vmin, vmax, clabel, cmap = 0.0, max(np.nanmax(m) for m in maps), "probability", "magma_r"

    fig, axes = plt.subplots(1, len(sets), figsize=(5.2 * len(sets) + 1.0, 4.4), sharex=True, sharey=True,
                             squeeze=False)
    for ax, (name, t, rg, hb), m in zip(axes[0], sets, maps):
        im = ax.pcolormesh(rg_edges, hb_edges, m.T, cmap=cmap, vmin=vmin, vmax=vmax, shading="flat")
        centers, mean_hb = mean_hb_per_rg(rg, hb, rg_edges)
        ax.plot(centers, mean_hb, color="tab:cyan" if not a.fes else "white", linewidth=1.8,
                label="mean H-bonds at each Rg")
        ax.set_title(f"{name} ({len(t)} frames)", fontsize=10)
        ax.set_xlabel("radius of gyration (nm)")
        ax.legend(frameon=False, fontsize=8, loc="upper right")
    axes[0][0].set_ylabel("number of H-bonds")
    fig.colorbar(im, ax=axes[0].tolist(), label=clabel, shrink=0.9)
    fig.savefig(a.png, dpi=200, bbox_inches="tight")
    print(f"plot written to {a.png}")
    if a.show:
        plt.show()
    plt.close(fig)


if __name__ == "__main__":
    main()
