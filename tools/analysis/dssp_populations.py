#!/usr/bin/env python3
"""
Per-residue secondary-structure populations from a DSSP trajectory file.

Input: the output of ``gmx dssp -o dssp.dat`` (GROMACS 2023 and later): one
line per frame, one character per residue. Chain breaks are written as '='
and are skipped (they are not residues).

DSSP codes:
    H  alpha helix        G  3-10 helix        I  pi helix
    E  beta strand        B  beta bridge
    T  turn               S  bend              P  polyproline II (DSSP 4)
    ~  loop / coil (also ' ' or '-' in other DSSP writers)

Output: a text file (default dssp_residue.dat) with one row per residue:
    ri  H_alpha  G_310  I_pi  E_strand  B_bridge  T_turn  S_bend  P_ppII  coil  helix  beta
populations are fractions of the analysed frames (0-1); 'helix' = H+G+I and
'beta' = E+B. Any other character found in the file gets its own column.

The plot (default dssp_residue.png, always written) has three panels: helix
(H, G, I and their sum), beta (E, B and their sum) and the other codes
(turn, bend, PPII, coil, ...). With --show it is also displayed.

Convergence (always computed):
  * dssp_convergence.dat / dssp_convergence.png: for every structure, the
    fraction of residues in it per frame and its running (cumulative) average
    over time, with the average of each of --blocks consecutive blocks.
    A converged trajectory has a flat running average and block averages that
    agree within their spread.
  * dssp_blocks.dat: per-residue standard error of every population from the
    block averages (std of the block means / sqrt(n_blocks)); the totals
    (helix, beta) are drawn with this error band in dssp_residue.png.
  The blocks must be longer than the correlation time of the structures for
  the error to be meaningful: compare the error with 3-4 and 8-10 blocks.

Examples:
    python dssp_population.py dssp.dat
    python dssp_population.py dssp.dat --show --begin 1000 --first-residue 1
    python dssp_population.py dssp.dat -o ab42_ss.dat --png ab42_ss.png
"""
import argparse
import sys

import numpy as np

# (code, column name, label for the plot); coil collects '~', ' ' and '-'
CODES = [
    ("H", "H_alpha", "alpha helix (H)"),
    ("G", "G_310", "3-10 helix (G)"),
    ("I", "I_pi", "pi helix (I)"),
    ("E", "E_strand", "beta strand (E)"),
    ("B", "B_bridge", "beta bridge (B)"),
    ("T", "T_turn", "turn (T)"),
    ("S", "S_bend", "bend (S)"),
    ("P", "P_ppII", "PPII (P)"),
    ("~", "coil", "coil (~)"),
]
COIL_ALIASES = {" ", "-"}
BREAK = "="
HELIX = ("H", "G", "I")
BETA = ("E", "B")


def read_dssp(path, begin=0, end=None, skip=1):
    """Frames of a gmx dssp .dat file as a (frames, residues) array of characters."""
    frames = []
    with open(path) as fh:
        for line in fh:
            line = line.rstrip("\n").rstrip("\r")
            if not line.strip() or line.startswith(("#", "@")):
                continue
            frames.append(line)
    if not frames:
        sys.exit(f"{path}: no frames found")
    frames = frames[begin:end:skip]
    if not frames:
        sys.exit("no frames left after --begin/--end/--skip")
    lengths = {len(f) for f in frames}
    if len(lengths) != 1:
        sys.exit(f"{path}: frames have different lengths {sorted(lengths)}")
    ss = np.array([list(f) for f in frames])
    # chain breaks are columns that are '=' in every frame
    keep = ~np.all(ss == BREAK, axis=0)
    ss = ss[:, keep]
    ss[np.isin(ss, list(COIL_ALIASES))] = "~"
    return ss


def column_list(ss):
    """Output columns (code, name, label): the DSSP codes, then any other character found."""
    known = [c for c, _, _ in CODES]
    extra = sorted(set(np.unique(ss)) - set(known))
    return [(c, name, label) for c, name, label in CODES] + [(c, f"other_{c}", f"other ({c})") for c in extra]


def populations(ss, columns=None):
    """Per-residue fraction of frames for each code (and the helix/beta totals)."""
    if columns is None:
        columns = column_list(ss)
    pop = {name: np.mean(ss == c, axis=0) for c, name, _ in columns}
    pop["helix"] = sum(pop[name] for c, name, _ in columns if c in HELIX)
    pop["beta"] = sum(pop[name] for c, name, _ in columns if c in BETA)
    return pop, columns


def write_table(path, ri, pop, columns, nframes):
    names = [name for _, name, _ in columns] + ["helix", "beta"]
    with open(path, "w") as fh:
        fh.write(f"# per-residue secondary-structure populations from {nframes} frames (fractions 0-1)\n")
        fh.write("# helix = H+G+I, beta = E+B\n")
        fh.write("# " + " ".join(f"{n:>9s}" for n in ["ri"] + names)[2:] + "\n")
        for k, r in enumerate(ri):
            fh.write(f"{r:9d} " + " ".join(f"{pop[n][k]:9.4f}" for n in names) + "\n")


def block_errors(ss, columns, nblocks):
    """Per-residue population of each block, and the standard error of the mean over blocks."""
    edges = np.linspace(0, len(ss), nblocks + 1).astype(int)
    blocks = [populations(ss[a:b], columns)[0] for a, b in zip(edges[:-1], edges[1:])]
    names = [name for _, name, _ in columns] + ["helix", "beta"]
    sem = {n: np.std([blk[n] for blk in blocks], axis=0, ddof=1) / np.sqrt(nblocks) for n in names}
    return edges, blocks, sem


def time_series(ss, columns):
    """Fraction of residues in each structure per frame, and its running average."""
    names = [name for _, name, _ in columns]
    frac = {name: np.mean(ss == c, axis=1) for c, name, _ in columns}
    frac["helix"] = sum(frac[n] for c, n, _ in columns if c in HELIX)
    frac["beta"] = sum(frac[n] for c, n, _ in columns if c in BETA)
    steps = np.arange(1, len(ss) + 1)
    running = {n: np.cumsum(frac[n]) / steps for n in names + ["helix", "beta"]}
    return frac, running


def write_convergence(path, t, frac, running, columns, tunit):
    names = [name for _, name, _ in columns] + ["helix", "beta"]
    with open(path, "w") as fh:
        fh.write("# fraction of residues in each structure per frame, and its running average (_run)\n")
        head = [f"time_{tunit}"] + [x for n in names for x in (n, n + "_run")]
        fh.write("# " + " ".join(f"{h:>12s}" for h in head)[2:] + "\n")
        for k in range(len(t)):
            vals = [x for n in names for x in (frac[n][k], running[n][k])]
            fh.write(f"{t[k]:12.4f} " + " ".join(f"{v:12.5f}" for v in vals) + "\n")


def write_blocks(path, ri, sem, columns, nblocks, nframes):
    names = [name for _, name, _ in columns] + ["helix", "beta"]
    with open(path, "w") as fh:
        fh.write(f"# per-residue standard error of the populations from {nblocks} blocks")
        fh.write(f" of {nframes // nblocks} frames\n")
        fh.write("# " + " ".join(f"{n:>9s}" for n in ["ri"] + names)[2:] + "\n")
        for k, r in enumerate(ri):
            fh.write(f"{r:9d} " + " ".join(f"{sem[n][k]:9.4f}" for n in names) + "\n")


def _panels(columns):
    code_of = {name: c for c, name, _ in columns}
    names = list(code_of)
    return [
        ("helix", [n for n in names if code_of[n] in HELIX] + ["helix"]),
        ("beta", [n for n in names if code_of[n] in BETA] + ["beta"]),
        ("other", [n for n in names if code_of[n] not in HELIX + BETA]),
    ]


def _labels(columns):
    label = {name: lab for _, name, lab in columns}
    label["helix"] = "helix total (H+G+I)"
    label["beta"] = "beta total (E+B)"
    return label


def plot_convergence(t, frac, running, blocks, edges, columns, tunit, show, png):
    """Left: running average of each structure over time; right: the average of each block."""
    import matplotlib

    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    label = _labels(columns)
    fig, axes = plt.subplots(3, 2, figsize=(11.0, 7.5), gridspec_kw={"width_ratios": [3, 1.3]}, sharex="col")
    nb = len(blocks)
    bmid = 0.5 * (t[edges[:-1]] + t[np.minimum(edges[1:], len(t)) - 1])
    for row, (title, names) in enumerate(_panels(columns)):
        ax, axb = axes[row]
        handles = []
        for name in names:
            total = name in ("helix", "beta")
            kw = dict(color="black", linewidth=2.2) if total else dict(linewidth=1.2)
            (line,) = ax.plot(t, running[name], label=label[name], **kw)
            handles.append(line)
            # block averages: mean over residues of each block's per-residue population
            vals = [blk[name].mean() for blk in blocks]
            axb.plot(bmid, vals, marker="o", markersize=4, linewidth=1.0, color=line.get_color())
        for e in edges[1:-1]:
            ax.axvline(t[e], color="0.85", linewidth=0.8, zorder=0)
        ax.set_ylabel(f"{title}\n(fraction of residues)")
        axb.legend(
            handles, [label[n] for n in names], frameon=False, fontsize=8, loc="upper left", bbox_to_anchor=(1.02, 1.0)
        )
        for a in (ax, axb):
            a.spines[["top", "right"]].set_visible(False)
            a.set_ylim(bottom=0)
    axes[0, 0].set_title("running average", fontsize=10)
    axes[0, 1].set_title(f"block averages ({nb} blocks)", fontsize=10)
    axes[-1, 0].set_xlabel(f"time ({tunit})")
    axes[-1, 1].set_xlabel(f"time ({tunit})")
    fig.tight_layout()
    fig.savefig(png, dpi=200)
    print(f"convergence plot written to {png}")
    if show:
        plt.show()
    plt.close(fig)


def plot(ri, pop, columns, show, png, sem=None):
    """Three panels sharing the residue axis: helix (H, G, I, sum), beta (E, B, sum), the rest."""
    import matplotlib

    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    label = _labels(columns)
    panels = _panels(columns)

    fig, axes = plt.subplots(3, 1, sharex=True, figsize=(max(7.5, 0.12 * len(ri) + 3.5), 7.5))
    for ax, (title, names) in zip(axes, panels):
        max_appo = 0
        for name in names:
            total = name in ("helix", "beta")
            ax.plot(
                ri,
                pop[name],
                marker=None if total else "o",
                markersize=3,
                linewidth=2.2 if total else 1.2,
                color="black" if total else None,
                label=label[name],
            )
            max_appo = np.maximum(max_appo, np.max(pop[name]))
            if total and sem is not None:
                ax.fill_between(ri, pop[name] - sem[name], pop[name] + sem[name], color="0.75", linewidth=0,
                                label="block standard error")
        ax.set_ylabel(f"{title} population")
        ax.set_ylim(0, 1)#max_appo*1.2)
        ax.legend(frameon=False, fontsize=8, loc="upper left", bbox_to_anchor=(1.01, 1.0))
        ax.spines[["top", "right"]].set_visible(False)
    axes[-1].xaxis.set_major_locator(MaxNLocator(integer=True))
    axes[-1].set_xlabel("residue")
    axes[-1].set_xlim(ri[0] - 0.5, ri[-1] + 0.5)
    fig.tight_layout()
    fig.savefig(png, dpi=200)
    print(f"plot written to {png}")
    if show:
        plt.show()
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dssp", nargs="?", default="dssp.dat", help="gmx dssp output (default dssp.dat)")
    ap.add_argument("-o", "--out", default="dssp_residue.dat", help="output table (default dssp_residue.dat)")
    ap.add_argument("--show", action="store_true", help="show the plot of the populations per residue")
    ap.add_argument("--png", default="dssp_residue.png", help="plot file (default dssp_residue.png)")
    ap.add_argument("--blocks", type=int, default=5, help="blocks for the convergence analysis (default 5)")
    ap.add_argument("--dt", type=float, default=1.0, help="time between analysed frames in the input (default 1)")
    ap.add_argument("--time-unit", default="frame", help="unit of --dt for the axis labels (default frame)")
    ap.add_argument("--conv", default="dssp_convergence", help="prefix of the convergence outputs")
    ap.add_argument("--first-residue", type=int, default=1, help="number of the first residue (default 1)")
    ap.add_argument("--begin", type=int, default=0, help="first frame to analyse (0-based, default 0)")
    ap.add_argument("--end", type=int, default=None, help="last frame to analyse, excluded (default: all)")
    ap.add_argument("--skip", type=int, default=1, help="analyse every n-th frame (default 1)")
    a = ap.parse_args()

    ss = read_dssp(a.dssp, a.begin, a.end, a.skip)
    nframes, nres = ss.shape
    ri = np.arange(a.first_residue, a.first_residue + nres)
    columns = column_list(ss)
    pop, _ = populations(ss, columns)
    write_table(a.out, ri, pop, columns, nframes)
    print(f"{nframes} frames, {nres} residues; mean helix {pop['helix'].mean():.3f}, beta {pop['beta'].mean():.3f}")
    print(f"populations written to {a.out}")

    # convergence
    nblocks = min(max(a.blocks, 2), nframes)
    t = (a.begin + np.arange(nframes) * a.skip) * a.dt
    frac, running = time_series(ss, columns)
    edges, blocks, sem = block_errors(ss, columns, nblocks)
    write_convergence(a.conv + ".dat", t, frac, running, columns, a.time_unit)
    write_blocks("dssp_blocks.dat", ri, sem, columns, nblocks, nframes)
    print(f"convergence written to {a.conv}.dat, per-residue block errors to dssp_blocks.dat")
    print(f"  {'structure':22s} {'mean':>7s} {'block SE':>9s} {'1st half':>9s} {'2nd half':>9s}")
    half = nframes // 2
    label = _labels(columns)
    for name in [n for _, n, _ in columns] + ["helix", "beta"]:
        m = frac[name].mean()
        if m == 0:
            continue
        bse = np.std([blk[name].mean() for blk in blocks], ddof=1) / np.sqrt(nblocks)
        first, second = frac[name][:half].mean(), frac[name][half:].mean()
        print(f"  {label[name]:22s} {m:7.3f} {bse:9.3f} {first:9.3f} {second:9.3f}")

    plot(ri, pop, columns, a.show, a.png, sem)
    plot_convergence(t, frac, running, blocks, edges, columns, a.time_unit, a.show, a.conv + ".png")


if __name__ == "__main__":
    main()
