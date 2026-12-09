"""
Temperature replica exchange (parallel tempering) for a multi-eGO model with OpenMM.

Same input as ``run.py``: the parameter file written by ``multiego.py``
(``mego_params.h5``) and a starting ``.gro`` (or one per replica). N replicas
of the same system run at N temperatures; every ``--exchange-interval`` steps
neighbouring temperatures attempt to swap configurations with the Metropolis
criterion

    P(i <-> j) = min(1, exp[(1/kT_i - 1/kT_j) (U_i - U_j)])

(U_i: potential energy of the configuration currently at T_i). Even and odd
neighbour pairs alternate. On acceptance positions and velocities are swapped
and the velocities rescaled by sqrt(T_new / T_old), so each temperature keeps
its own thermostat, integrator and output files: the trajectory written at
T_min is already the canonical ensemble at T_min (no demultiplexing needed).

Dynamics, cut-off and minimisation defaults are those of ``run.py``
(``mdps/ff_aa.mdp``: Langevin, 5 fs, friction 0.04 ps^-1, rvdw 2.5 nm).
With tau_t = 25 ps the kinetic temperature relaxes slowly after a
minimisation, so each replica is first equilibrated at its own temperature
(``--equilibrate``, default 100 ps) before exchanges and output start.

Temperatures
------------
``--temperatures 300,310,321,...`` explicitly, or ``--tmin --tmax --nreplicas``
for a geometric ladder (constant ratio T_{k+1}/T_k, which gives roughly uniform
acceptance when the heat capacity does not change much with T). Aim for an
acceptance of 20-40 % between all neighbours: the summary printed at the end
(and written to ``<output>_remd_summary.dat``) gives the measured acceptance
of each pair, the energy mean and fluctuation at each temperature, and a
suggested ladder with the same number of replicas and the same T_min/T_max
that equalises the predicted acceptance. Run a short test, adjust, then run
the production.

Performance
-----------
All replicas run in one process, each in its own OpenMM context. With
``--parallel`` (default) the replicas are stepped from concurrent threads:
OpenMM releases the Python GIL during ``step()``, so on a GPU the kernels of
the different replicas overlap and a small protein uses the device much
better than a single simulation does. Several GPUs: ``--device 0,1`` assigns
the replicas round-robin. CPU platform: ``--threads`` is the total, divided
among the replicas.

Outputs (``<output>`` is the --output prefix, k = temperature index 0..N-1)
--------------------------------------------------------------------------
``<output>_T<k>.xtc``          trajectory at temperature k (canonical at T_k)
``<output>_T<k>.log``          energies, temperature, speed (CSV)
``<output>_T<k>_energy.csv``   energy of every term at temperature k
``<output>_T<k>_final.gro``    final configuration at temperature k
``<output>_T<k>.chk``          checkpoint of temperature k
``<output>_remd.json``         replica-exchange state (for ``--restart``)
``<output>_replica_index.dat`` for every exchange: time and the walker (replica
                               id) found at each temperature; use it to follow a
                               walker across temperatures (demultiplex) and to
                               count round trips
``<output>_temperatures.dat``  the temperature ladder
``<output>_remd_summary.dat``  acceptance per pair, <U>, sigma_U, round trips,
                               suggested ladder

Example
-------
::

    python openmm/run_remd.py --params outputs/ab42/production_2 --conf ab42.gro \\
        --tmin 300 --tmax 450 --nreplicas 12 --nsteps 20000000 \\
        --exchange-interval 400 --minimize --platform CUDA --output ab42_remd

    # continue
    python openmm/run_remd.py --params outputs/ab42/production_2 --conf ab42.gro \\
        --nsteps 20000000 --platform CUDA --output ab42_remd --restart
"""

import argparse
import json
import math
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import openmm as mm
import openmm.app as app
import openmm.unit as unit

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run as single  # noqa: E402  (run.py in the same folder: helpers and the multiego import)

builder = single.builder
paramfile = single.paramfile

KB = 0.00831446261815324  # kJ/mol/K
STATE_VERSION = 1


def parse_temperatures(args):
    if args.temperatures:
        temps = [float(t) for t in args.temperatures.split(",")]
    else:
        if not (args.tmin and args.tmax and args.nreplicas):
            raise SystemExit("give --temperatures, or --tmin, --tmax and --nreplicas")
        if args.nreplicas < 2:
            raise SystemExit("--nreplicas must be at least 2")
        temps = geometric_ladder(args.tmin, args.tmax, args.nreplicas)
    if len(temps) < 2:
        raise SystemExit("at least two temperatures are needed")
    if any(b <= a for a, b in zip(temps, temps[1:])):
        raise SystemExit("temperatures must be strictly increasing")
    return temps


def geometric_ladder(tmin, tmax, n):
    return [tmin * (tmax / tmin) ** (k / (n - 1)) for k in range(n)]


def build_parser():
    p = argparse.ArgumentParser(
        description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--params", required=True, help="mego_params.h5, or the multiego.py output folder")
    p.add_argument(
        "--conf",
        required=True,
        help="starting .gro; one file for all replicas, or a comma-separated list with one file per temperature",
    )
    p.add_argument("--output", required=True, help="prefix of the output files")
    p.add_argument("--molecules", default="", help="system composition NAME:COUNT,... (as in run.py)")
    g = p.add_argument_group("temperature ladder")
    g.add_argument("--temperatures", default="", help="comma-separated temperatures in K, increasing")
    g.add_argument("--tmin", type=float, default=0.0, help="lowest temperature (geometric ladder)")
    g.add_argument("--tmax", type=float, default=0.0, help="highest temperature (geometric ladder)")
    g.add_argument("--nreplicas", type=int, default=0, help="number of replicas (geometric ladder)")
    g = p.add_argument_group("replica exchange")
    g.add_argument("--nsteps", type=int, required=True, help="MD steps per replica (this run)")
    g.add_argument(
        "--exchange-interval", type=int, default=400, help="steps between exchange attempts (default 400 = 2 ps)"
    )
    g.add_argument(
        "--no-parallel",
        dest="parallel",
        action="store_false",
        help="step the replicas one after the other instead of from concurrent threads",
    )
    g.add_argument("--restart", action="store_true", help="continue from <output>_remd.json and the checkpoints")
    g = p.add_argument_group("dynamics (defaults of run.py / mdps/ff_aa.mdp)")
    g.add_argument("--dt", type=float, default=0.005, help="time step in ps")
    g.add_argument("--friction", type=float, default=1.0 / 25.0, help="Langevin friction in 1/ps")
    g.add_argument("--cutoff", type=float, default=builder.DEFAULT_CUTOFF, help="non-bonded cut-off in nm")
    g.add_argument("--minimize", action="store_true", help="minimise each replica before the dynamics")
    g.add_argument("--em-tolerance", type=float, default=10.0, help="minimisation tolerance in kJ/mol/nm")
    g.add_argument(
        "--equilibrate",
        type=int,
        default=20000,
        help="steps of dynamics at each temperature before exchanges and output start (default 20000 = 100 ps, "
        "4 x tau_t: with the weak ff_aa.mdp thermostat the kinetic temperature needs this long to relax "
        "after the minimisation; ignored with --restart)",
    )
    g.add_argument("--seed", type=int, default=0, help="random seed (0: random)")
    g = p.add_argument_group("output")
    g.add_argument("--xtc-interval", type=int, default=50000, help="steps between trajectory frames")
    g.add_argument("--log-interval", type=int, default=50000, help="steps between log lines")
    g.add_argument(
        "--checkpoint-interval",
        type=int,
        default=500000,
        help="steps between checkpoints (rounded up to a multiple of --exchange-interval)",
    )
    g = p.add_argument_group("platform")
    g.add_argument("--platform", default="", help="CUDA, OpenCL, CPU, Reference (default: fastest)")
    g.add_argument("--device", default="", help="CUDA/OpenCL: GPU indices, e.g. 0 or 0,1 (replicas round-robin)")
    g.add_argument("--precision", default="", choices=["", "single", "mixed", "double"], help="CUDA/OpenCL")
    g.add_argument("--threads", type=int, default=0, help="CPU: total threads, divided among the replicas")
    return p


def platform_for_replica(args, k, n):
    """Platform and properties for replica k (devices round-robin, CPU threads shared)."""
    if not args.platform:
        if args.device or args.precision or args.threads:
            raise SystemExit("--device, --precision and --threads require --platform")
        return []
    platform = mm.Platform.getPlatformByName(args.platform)
    props = {}
    if args.platform == "CPU":
        if args.device or args.precision:
            raise SystemExit("--device and --precision apply to CUDA/OpenCL")
        total = args.threads or os.cpu_count() or 1
        props["Threads"] = str(max(1, total // n))
    elif args.platform in ("CUDA", "OpenCL"):
        if args.threads:
            raise SystemExit("--threads applies to the CPU platform only")
        if args.device:
            devices = [d.strip() for d in args.device.split(",") if d.strip()]
            props["DeviceIndex"] = devices[k % len(devices)]
        if args.precision:
            props["Precision"] = args.precision
    return [platform, props]


class ReplicaExchange:
    def __init__(self, args):
        self.args = args
        self.temps = parse_temperatures(args) if not args.restart else None
        self.state_file = f"{args.output}_remd.json"
        saved = None
        if args.restart:
            if not os.path.exists(self.state_file):
                raise SystemExit(f"--restart: {self.state_file} not found")
            with open(self.state_file) as f:
                saved = json.load(f)
            if saved.get("version") != STATE_VERSION:
                raise SystemExit(f"{self.state_file}: unsupported version")
            self.temps = saved["temperatures"]
            if args.temperatures or args.tmin or args.tmax or args.nreplicas:
                print("--restart: the temperature ladder is taken from", self.state_file)
        self.n = len(self.temps)
        self.beta = np.array([1.0 / (KB * t) for t in self.temps])

        if args.exchange_interval < 1:
            raise SystemExit("--exchange-interval must be positive")
        self.interval = args.exchange_interval
        self.ckpt_every = max(1, math.ceil(args.checkpoint_interval / self.interval))

        # exchange bookkeeping
        if saved:
            self.walker = saved["walker"]  # walker[k] = replica id at temperature k
            self.n_exchange = saved["n_exchange"]
            self.attempts = np.array(saved["attempts"], dtype=int)
            self.accepts = np.array(saved["accepts"], dtype=int)
            self.last_end = saved["last_end"]  # per walker: -1 none, 0 visited T_min last, 1 visited T_max last
            self.round_trips = saved["round_trips"]
            self.u_sum = np.array(saved["u_sum"])
            self.u2_sum = np.array(saved["u2_sum"])
            self.u_count = np.array(saved["u_count"], dtype=int)
            self.rng = np.random.default_rng()
            self.rng.bit_generator.state = saved["rng"]
        else:
            self.walker = list(range(self.n))
            self.n_exchange = 0
            self.attempts = np.zeros(self.n - 1, dtype=int)
            self.accepts = np.zeros(self.n - 1, dtype=int)
            self.last_end = [-1] * self.n
            self.round_trips = [0] * self.n
            self.u_sum = np.zeros(self.n)
            self.u2_sum = np.zeros(self.n)
            self.u_count = np.zeros(self.n, dtype=int)
            self.rng = np.random.default_rng(args.seed or None)
        self._update_ends()

    # ------------------------------------------------------------------ setup
    def build(self):
        args = self.args
        params = paramfile.read(single.resolve_params(args.params))
        molecules = single.parse_molecules(args.molecules)
        confs = [c.strip() for c in args.conf.split(",") if c.strip()]
        if len(confs) not in (1, self.n):
            raise SystemExit(f"--conf: give 1 file or {self.n} files (one per temperature)")
        grofiles = [app.GromacsGroFile(c) for c in confs]
        box = grofiles[0].getPeriodicBoxVectors()
        box_nm = [v.value_in_unit(unit.nanometer) for v in box]
        self.topology = builder.create_topology_from_params(params, molecules, box_nm)

        os.makedirs(os.path.dirname(os.path.abspath(args.output)) or ".", exist_ok=True)
        self.sims = []
        for k, temp in enumerate(self.temps):
            system = builder.create_system_from_params(params, box_nm, molecules, cutoff=args.cutoff)
            gro = grofiles[k if len(grofiles) > 1 else 0]
            if system.getNumParticles() != len(gro.getPositions()):
                raise SystemExit(
                    f"{gro} has {len(gro.getPositions())} atoms, the system {system.getNumParticles()}: check --molecules"
                )
            seed = (args.seed + 1000 * k) if args.seed else None
            integrator = builder.create_integrator(temp, timestep=args.dt, friction=args.friction, seed=seed)
            sim = app.Simulation(self.topology, system, integrator, *platform_for_replica(args, k, self.n))
            self.sims.append(sim)
            if not args.restart:
                sim.context.setPositions(gro.getPositions())
                sim.context.setPeriodicBoxVectors(*gro.getPeriodicBoxVectors())

        used = self.sims[0].context.getPlatform()
        print(f"Platform: {used.getName()}, {self.sims[0].system.getNumParticles()} atoms, {self.n} replicas")
        single.describe(params, molecules)
        print("Temperatures (K):", " ".join(f"{t:.1f}" for t in self.temps))

        if args.restart:
            for k, sim in enumerate(self.sims):
                sim.loadCheckpoint(f"{args.output}_T{k}.chk")
            print(f"Restart: exchange {self.n_exchange}, step {self.sims[0].currentStep}")
        else:
            for k, sim in enumerate(self.sims):
                if args.minimize:
                    sim.minimizeEnergy(tolerance=args.em_tolerance * unit.kilojoule_per_mole / unit.nanometer)
                sim.context.setVelocitiesToTemperature(
                    self.temps[k] * unit.kelvin, *([args.seed + 1000 * k] if args.seed else [])
                )
            if args.equilibrate > 0:
                print(f"Equilibration: {args.equilibrate} steps at each temperature")
                self._step_all(args.equilibrate)
                for sim in self.sims:
                    sim.currentStep = 0
                    sim.context.setTime(0.0)
            with open(f"{args.output}_temperatures.dat", "w") as f:
                f.write("# index temperature_K\n")
                for k, t in enumerate(self.temps):
                    f.write(f"{k} {t:.4f}\n")
        self._add_reporters()

    def _add_reporters(self):
        args = self.args
        append = args.restart
        for k, sim in enumerate(self.sims):
            pre = f"{args.output}_T{k}"
            sim.reporters.append(app.XTCReporter(f"{pre}.xtc", args.xtc_interval, append=append))
            sim.reporters.append(
                app.StateDataReporter(
                    f"{pre}.log",
                    args.log_interval,
                    step=True,
                    time=True,
                    potentialEnergy=True,
                    kineticEnergy=True,
                    temperature=True,
                    speed=True,
                    append=append,
                )
            )
            sim.reporters.append(single.EnergyTermReporter(f"{pre}_energy.csv", args.log_interval, sim.system, append))
        self.index_file = open(f"{args.output}_replica_index.dat", "a" if append else "w")
        if not append:
            self.index_file.write("# exchange time_ps  walker id at temperature index 0.." + str(self.n - 1) + "\n")

    # -------------------------------------------------------------- dynamics
    def _step_all(self, nsteps):
        if self.args.parallel and self.n > 1:
            with ThreadPoolExecutor(max_workers=self.n) as pool:
                list(pool.map(lambda s: s.step(nsteps), self.sims))
        else:
            for sim in self.sims:
                sim.step(nsteps)

    def _energies(self):
        return np.array(
            [
                s.context.getState(getEnergy=True).getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)
                for s in self.sims
            ]
        )

    def _swap(self, i, j):
        """Swap configurations (positions, velocities) between temperatures i and j."""
        si = self.sims[i].context.getState(getPositions=True, getVelocities=True, enforcePeriodicBox=False)
        sj = self.sims[j].context.getState(getPositions=True, getVelocities=True, enforcePeriodicBox=False)
        fi = math.sqrt(self.temps[j] / self.temps[i])  # configuration i goes to T_j
        self.sims[j].context.setPositions(si.getPositions(asNumpy=True))
        self.sims[j].context.setVelocities(si.getVelocities(asNumpy=True) * fi)
        self.sims[i].context.setPositions(sj.getPositions(asNumpy=True))
        self.sims[i].context.setVelocities(sj.getVelocities(asNumpy=True) / fi)
        self.walker[i], self.walker[j] = self.walker[j], self.walker[i]

    def _update_ends(self):
        """Round trips: a walker going T_min -> T_max -> T_min counts one."""
        w_low, w_high = self.walker[0], self.walker[-1]
        self.last_end[w_high] = 1
        if self.last_end[w_low] == 1:
            self.round_trips[w_low] += 1
        self.last_end[w_low] = 0

    def exchange(self):
        u = self._energies()
        self.u_sum += u
        self.u2_sum += u * u
        self.u_count += 1
        start = self.n_exchange % 2  # alternate even (0-1, 2-3, ...) and odd (1-2, 3-4, ...) pairs
        for i in range(start, self.n - 1, 2):
            j = i + 1
            delta = (self.beta[i] - self.beta[j]) * (u[i] - u[j])
            self.attempts[i] += 1
            if delta >= 0 or self.rng.random() < math.exp(delta):
                self.accepts[i] += 1
                self._swap(i, j)
                u[i], u[j] = u[j], u[i]
        self.n_exchange += 1
        self._update_ends()
        t = self.sims[0].context.getState().getTime().value_in_unit(unit.picosecond)
        self.index_file.write(f"{self.n_exchange} {t:.1f} " + " ".join(map(str, self.walker)) + "\n")

    def save(self):
        for k, sim in enumerate(self.sims):
            sim.saveCheckpoint(f"{self.args.output}_T{k}.chk")
        state = {
            "version": STATE_VERSION,
            "temperatures": self.temps,
            "walker": self.walker,
            "n_exchange": self.n_exchange,
            "attempts": self.attempts.tolist(),
            "accepts": self.accepts.tolist(),
            "last_end": self.last_end,
            "round_trips": self.round_trips,
            "u_sum": self.u_sum.tolist(),
            "u2_sum": self.u2_sum.tolist(),
            "u_count": self.u_count.tolist(),
            "rng": self.rng.bit_generator.state,
            "exchange_interval": self.interval,
            "dt_ps": self.args.dt,
        }
        tmp = self.state_file + ".tmp"
        with open(tmp, "w") as f:
            json.dump(state, f)
        os.replace(tmp, self.state_file)
        self.index_file.flush()

    def run(self):
        nsteps = self.args.nsteps
        n_cycles, rest = divmod(nsteps, self.interval)
        if rest:
            print(f"--nsteps rounded down to {n_cycles * self.interval} (multiple of --exchange-interval)")
        t0 = time.time()
        report_every = max(1, n_cycles // 20)
        for c in range(n_cycles):
            self._step_all(self.interval)
            self.exchange()
            if (c + 1) % self.ckpt_every == 0:
                self.save()
            if (c + 1) % report_every == 0:
                done = (c + 1) / n_cycles
                el = time.time() - t0
                ns_day = (c + 1) * self.interval * self.args.dt / 1000.0 / (el / 86400.0)
                acc = " ".join(f"{a:.2f}" for a in self.acceptance())
                print(f"{100 * done:5.1f}%  {ns_day:7.1f} ns/day per replica  acceptance: {acc}", flush=True)
        self.save()
        print(f"{n_cycles} exchange cycles ({n_cycles * self.interval} steps per replica) in {time.time() - t0:.1f} s")
        for k, sim in enumerate(self.sims):
            st = sim.context.getState(getPositions=True, enforcePeriodicBox=False)
            single.write_gro(
                f"{self.args.output}_T{k}_final.gro", self.topology, st.getPositions(), st.getPeriodicBoxVectors()
            )
        self.summary()

    # -------------------------------------------------------------- analysis
    def acceptance(self):
        return np.where(self.attempts > 0, self.accepts / np.maximum(self.attempts, 1), np.nan)

    def suggested_ladder(self):
        """
        Ladder with the same T_min, T_max and N that equalises the predicted acceptance.

        Gaussian energy distributions (Rathore, Chopra, de Pablo, J. Chem. Phys.
        122, 024111 (2005)): A ~ erfc( (<U>_b - <U>_a) / (sqrt(2) (sigma_a + sigma_b)) ).
        <U> and sigma are interpolated in T from the measured values and the
        temperatures are moved so that the argument is the same for all
        neighbour pairs.
        """
        if self.u_count.min() < 10:
            return None, None
        mean = self.u_sum / self.u_count
        sigma = np.sqrt(np.maximum(self.u2_sum / self.u_count - mean**2, 1e-12))
        temps = np.array(self.temps)
        fine = np.linspace(temps[0], temps[-1], 2000)
        m = np.interp(fine, temps, mean)
        s = np.interp(fine, temps, sigma)
        # "distance" in units of the energy width: d(x) = dU / (sqrt(2) * 2 sigma)
        dist = np.concatenate([[0.0], np.cumsum(np.diff(m) / (2.0 * math.sqrt(2.0) * s[1:]))])
        targets = np.linspace(0.0, dist[-1], self.n)
        new = np.interp(targets, dist, fine)
        step = dist[-1] / (self.n - 1)
        predicted = math.erfc(step)
        return new, predicted

    def summary(self):
        acc = self.acceptance()
        mean = np.where(self.u_count > 0, self.u_sum / np.maximum(self.u_count, 1), np.nan)
        sigma = np.sqrt(np.maximum(self.u2_sum / np.maximum(self.u_count, 1) - mean**2, 0.0))
        lines = [f"# replica exchange: {self.n} temperatures, {self.n_exchange} exchange cycles"]
        lines.append("# k  T_K  <U>_kJ/mol  sigma_U  acceptance(k,k+1)")
        for k in range(self.n):
            a = f"{acc[k]:.3f}" if k < self.n - 1 else "-"
            lines.append(f"{k:3d} {self.temps[k]:8.2f} {mean[k]:12.2f} {sigma[k]:9.2f}  {a}")
        lines.append(f"# round trips (T_min -> T_max -> T_min) per walker: {self.round_trips}")
        lines.append(f"# total round trips: {sum(self.round_trips)}")
        new, pred = self.suggested_ladder()
        if new is not None:
            lines.append(
                f"# suggested ladder, same N and range, predicted acceptance ~{pred:.2f}: "
                + ",".join(f"{t:.1f}" for t in new)
            )
            if pred < 0.15:
                lines.append("# predicted acceptance is low: add replicas or reduce T_max")
        text = "\n".join(lines)
        print(text)
        with open(f"{self.args.output}_remd_summary.dat", "w") as f:
            f.write(text + "\n")


def main(argv=None):
    args = build_parser().parse_args(argv)
    remd = ReplicaExchange(args)
    remd.build()
    remd.run()


if __name__ == "__main__":
    main()
