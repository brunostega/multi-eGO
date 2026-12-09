"""
Plot the exchanges of a run_remd.py simulation.

Reads the replica index file written by run_remd.py
(``<output>_replica_index.dat``: walker at each temperature after every
exchange) and, for the labels, the temperature file
(``<output>_temperatures.dat``), and makes an image (default: the index
file name with ``_exchanges.png``):

1. acceptance of every neighbour pair (from the swaps recorded in the index
   file; even pairs are attempted at odd exchange numbers and vice versa,
   as in run_remd.py)
2. transition matrix: how often a walker moved from temperature k to l
   between consecutive exchanges (only neighbours can swap; a healthy ladder
   has a uniform band along the diagonal)
3. running acceptance of every pair vs time (convergence / drift)
4. temperature index of a few walkers vs time (each walker should travel the
   whole ladder up and down)
5. occupancy: fraction of time each walker spent at each temperature
   (should be flat, 1/N, when the run has mixed)
6. round trips (T_min -> T_max -> T_min) per walker

It can be run while the simulation is going (the index file is complete up
to the last checkpoint).

Usage::

    python openmm/plot_remd.py --index runs/ab42_remd_replica_index.dat \
        [--temperatures runs/ab42_remd_temperatures.dat] [--png out.png] [--walkers 0,3,7] [--show]

If --temperatures is not given, the ``_temperatures.dat`` file next to the
index file is used when it exists; otherwise the temperatures are labelled
by their index.
"""

import argparse

import numpy as np


def parse():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--index", required=True, help="replica index file (<output>_replica_index.dat of run_remd.py)")
    p.add_argument(
        "--temperatures",
        default="",
        help="temperature file (<output>_temperatures.dat); default: the one next to the index file, if present",
    )
    p.add_argument("--walkers", default="", help="walkers to draw in panel 4 (default: up to 4, spread over ids)")
    p.add_argument(
        "--window", type=int, default=0, help="exchanges per point of the running acceptance (default: n/50)"
    )
    p.add_argument("--png", default="", help="output image (default: <index file>_exchanges.png)")
    p.add_argument("--show", action="store_true", help="show the plot")
    return p.parse_args()


def stem(index_path):
    base = index_path[:-4] if index_path.endswith(".dat") else index_path
    return base[: -len("_replica_index")] if base.endswith("_replica_index") else base


def load(index_path, temp_path):
    import os

    data = np.loadtxt(index_path, ndmin=2)
    exch = data[:, 0].astype(int)
    time = data[:, 1]
    walker = data[:, 2:].astype(int)  # walker[t, k] = walker at temperature k after exchange t
    n = walker.shape[1]
    if not temp_path:
        guess = stem(index_path) + "_temperatures.dat"
        temp_path = guess if os.path.exists(guess) else ""
    if temp_path:
        temps = np.loadtxt(temp_path, ndmin=2)[:, 1]
        if len(temps) != n:
            raise SystemExit(f"{temp_path} has {len(temps)} temperatures, {index_path} {n}")
        labels = [f"{t:.0f}" for t in temps]
        unit = "K"
    else:
        temps = np.arange(n, dtype=float)
        labels = [str(k) for k in range(n)]
        unit = "index"
    return exch, time, walker, temps, labels, unit


def analyse(exch, walker):
    n_rec, n = walker.shape
    # temperature of every walker after each exchange: position[t, w] = k
    position = np.argsort(walker, axis=1)
    # initial state: walker k at temperature k (run_remd.py), unless the file starts after a restart
    prev = np.vstack([np.arange(n)[None, :] if exch[0] == 1 else walker[:1], walker[:-1]])
    swapped = prev != walker  # per temperature
    attempts = np.zeros((n_rec, n - 1), dtype=bool)
    accepted = np.zeros((n_rec, n - 1), dtype=bool)
    for t in range(n_rec):
        start = (exch[t] - 1) % 2
        for i in range(start, n - 1, 2):
            attempts[t, i] = True
            accepted[t, i] = swapped[t, i] and swapped[t, i + 1] and prev[t, i] == walker[t, i + 1]
    prev_pos = np.argsort(prev, axis=1)
    trans = np.zeros((n, n))
    for t in range(n_rec):
        for w in range(n):
            trans[prev_pos[t, w], position[t, w]] += 1
    # round trips
    trips = np.zeros(n, dtype=int)
    last = np.full(n, -1)
    path = np.vstack([prev_pos[:1], position])  # include the state before the first exchange
    for t in range(n_rec + 1):
        for w in range(n):
            k = path[t, w]
            if k == n - 1:
                last[w] = 1
            elif k == 0:
                if last[w] == 1:
                    trips[w] += 1
                last[w] = 0
    occupancy = np.array([[np.mean(position[:, w] == k) for k in range(n)] for w in range(n)])
    return position, attempts, accepted, trans, trips, occupancy


def main():
    a = parse()
    exch, time, walker, temps, tlabels, tunit = load(a.index, a.temperatures)
    n_rec, n = walker.shape
    position, attempts, accepted, trans, trips, occupancy = analyse(exch, walker)
    acc = accepted.sum(0) / np.maximum(attempts.sum(0), 1)

    print(f"{n_rec} exchanges, {n} temperatures, time {time[0]:.1f}-{time[-1]:.1f} ps")
    for i in range(n - 1):
        print(
            f"  {tlabels[i]:>7s} <-> {tlabels[i + 1]:>7s} {tunit}: acceptance {acc[i]:.3f} ({attempts[:, i].sum()} attempts)"
        )
    print("  round trips per walker:", trips.tolist(), " total:", int(trips.sum()))

    import matplotlib

    if not a.show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axs = plt.subplots(2, 3, figsize=(16, 9.5))
    pair_labels = [f"{tlabels[i]}–{tlabels[i + 1]}" for i in range(n - 1)]

    ax = axs[0, 0]
    ax.bar(range(n - 1), acc, color="tab:blue")
    ax.axhspan(0.2, 0.4, color="tab:green", alpha=0.12, lw=0, label="20–40 %")
    ax.set_xticks(range(n - 1))
    ax.set_xticklabels(pair_labels, rotation=45, ha="right", fontsize=8)
    ax.set_ylabel("acceptance")
    ax.set_ylim(0, 1)
    ax.set_title("acceptance per neighbour pair")
    ax.legend(fontsize=8)

    ax = axs[0, 1]
    frac = trans / np.maximum(trans.sum(1, keepdims=True), 1)
    off = frac.copy()
    np.fill_diagonal(off, np.nan)
    im = ax.imshow(off, cmap="viridis", origin="lower", vmin=0)
    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(tlabels, rotation=90, fontsize=7)
    ax.set_yticklabels(tlabels, fontsize=7)
    ax.set_xlabel(f"to T ({tunit})")
    ax.set_ylabel(f"from T ({tunit})")
    ax.set_title("moves between temperatures per exchange\n(diagonal = stayed, not drawn)")
    fig.colorbar(im, ax=ax, fraction=0.046, label="fraction of exchanges")

    ax = axs[0, 2]
    win = a.window or max(10, n_rec // 50)
    nb = n_rec // win
    if nb >= 2:
        cmap = plt.get_cmap("coolwarm")
        for i in range(n - 1):
            at = attempts[: nb * win, i].reshape(nb, win).sum(1)
            ac = accepted[: nb * win, i].reshape(nb, win).sum(1)
            tt = time[: nb * win].reshape(nb, win).mean(1)
            ax.plot(tt, ac / np.maximum(at, 1), color=cmap(i / max(n - 2, 1)), lw=1, label=pair_labels[i])
        if n - 1 <= 12:
            ax.legend(fontsize=6, ncol=2)
    ax.set_xlabel("time (ps)")
    ax.set_ylabel("acceptance")
    ax.set_ylim(0, 1)
    ax.set_title(f"running acceptance ({win} exchanges per point)")

    ax = axs[1, 0]
    if a.walkers:
        ws = [int(w) for w in a.walkers.split(",")]
    else:
        ws = sorted(set(np.linspace(0, n - 1, min(n, 4)).round().astype(int).tolist()))
    for w in ws:
        ax.step(time, temps[position[:, w]], where="post", lw=0.8, label=f"walker {w}")
    ax.set_xlabel("time (ps)")
    ax.set_ylabel(f"temperature ({tunit})")
    ax.set_title("walkers in temperature space")
    ax.legend(fontsize=8)

    ax = axs[1, 1]
    im = ax.imshow(occupancy.T, origin="lower", aspect="auto", cmap="magma", vmin=0)
    ax.set_xlabel("walker")
    ax.set_ylabel(f"temperature ({tunit})")
    ax.set_yticks(range(n))
    ax.set_yticklabels(tlabels, fontsize=7)
    ax.set_xticks(range(n))
    ax.set_title(f"occupancy (flat = mixed, 1/N = {1 / n:.2f})")
    fig.colorbar(im, ax=ax, fraction=0.046, label="fraction of time")

    ax = axs[1, 2]
    ax.bar(range(n), trips, color="tab:purple")
    ax.set_xlabel("walker")
    ax.set_ylabel("round trips")
    ax.set_xticks(range(n))
    ax.set_title(f"round trips T_min → T_max → T_min (total {int(trips.sum())})")

    fig.suptitle(f"{a.index}: {n_rec} exchanges, {time[-1]:.0f} ps")
    fig.tight_layout()
    out = a.png or f"{stem(a.index)}_exchanges.png"
    fig.savefig(out, dpi=130)
    print("wrote", out)
    if a.show:
        plt.show()


if __name__ == "__main__":
    main()
