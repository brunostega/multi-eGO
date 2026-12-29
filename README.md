# Multi-*e*GO: data-driven force fields for molecular dynamics simulations

[![Version](https://img.shields.io/badge/Version-beta.6-blue)](https://github.com/multi-ego/multi-eGO/releases)
[![License: GPL v3](https://img.shields.io/badge/License-GPL%20v3-blue.svg)](http://www.gnu.org/licenses/gpl-3.0)
[![Code style: black](https://img.shields.io/badge/code%20style-black-000000.svg)](https://github.com/psf/black)
[![Multi-eGO test](https://github.com/multi-ego/multi-eGO/actions/workflows/test.yml/badge.svg)](https://github.com/multi-ego/multi-eGO/actions/workflows/test.yml)
[![cmdata](https://github.com/multi-ego/multi-eGO/actions/workflows/cmdata.yml/badge.svg)](https://github.com/multi-ego/multi-eGO/actions/workflows/cmdata.yml)
[![CodeQL](https://github.com/multi-ego/multi-eGO/actions/workflows/github-code-scanning/codeql/badge.svg)](https://github.com/multi-ego/multi-eGO/actions/workflows/github-code-scanning/codeql)
[![Web](https://img.shields.io/badge/Web-multi--eGO-blue)](https://multi-ego.github.io/multi-eGO/)

Multi-*e*GO is a framework for building data-driven, atomic-resolution force fields for molecular dynamics simulations. It learns pairwise Lennard-Jones interactions directly from contact probability distributions, producing force fields that faithfully reproduce structural ensembles, thermodynamics and kinetics — including protein folding, aggregation, and ligand binding — at a fraction of the computational cost of all-atom simulations.

**→ [multi-ego.github.io/multi-eGO](https://multi-ego.github.io/multi-eGO/)** — interactive documentation, config builder, setup assistant, and Colab simulation notebook.

## Table of Contents

- [How it works](#how-it-works)
- [Requirements](#requirements)
- [Installation](#installation)
- [Workflow overview](#workflow-overview)
- [Step-by-step guide](#step-by-step-guide)
  - [1. Prepare the system topology](#1-prepare-the-system-topology)
  - [2. Analyse a training simulation](#2-analyse-a-training-simulation)
  - [3. Generate the molten-globule prior (`mg`)](#3-generate-the-molten-globule-prior-mg)
  - [4. Run and analyse the reference simulation](#4-run-and-analyse-the-reference-simulation)
  - [5. Generate the production force field](#5-generate-the-production-force-field)
- [Developers](#developers)
- [Cite us](#cite-us)

---

## How it works

Multi-*e*GO constructs an atomistic Lennard-Jones force field in two stages:

1. **Molten-globule (`mg`) prior** — a baseline transferable force field derived from a combination of physico-chemical and statistical properties of proteins.
2. **Production force field** — the prior is refined following Bayes, learning contact probabilities from one or more training dataset (obtained from structures, MD simulations, conformational ensemble resulting from integrative/AI approches).

The result is a force field encoded in standard GROMACS `ffnonbonded.itp` and `topol_mego.top` files, compatible with any GROMACS workflow.

---

## Requirements

- Python ≥ 3.10
- [GROMACS](https://www.gromacs.org) > 2022 (required for running simulations)
- The `cmdata` tool for extracting contact histograms from trajectories — this requires recompiling GROMACS from source; see [its README](tools/cmdata/README.md) for instructions

---

## Installation

### 1. Create the Python environment

With conda (recommended):

```bash
conda env create -f conda/environment.yml
conda activate meGO
```

Or with pip:

```bash
pip install -r requirements.txt
```

### 2. Install multi-eGO as a package (optional)

Installing the package makes the `mego` command available anywhere on your system without needing to be in the repository root:

```bash
pip install -e .
```

After installation you can run multi-eGO as either:

```bash
mego --system SYSTEM_NAME --egos mg          # installed command, run from anywhere
python multiego.py --system SYSTEM_NAME --egos mg  # root script, run from repo root
```

Both are equivalent. The editable install (`-e`) means the source code in `src/` is used directly, so any local changes take effect immediately without reinstalling.

For the `cmdata` trajectory analysis tool, follow the separate [installation instructions](tools/cmdata/README.md).

---

## Workflow overview

The full workflow from a PDB structure to a production simulation involves five steps:

1. Prepare a GROMACS topology using the `multi-ego-basic.ff` force field
2. Run a training simulation with your all-atom force field and extract contact data
3. Generate the `mg` prior force field and run a reference (molten-globule) simulation
4. Analyse the reference simulation to obtain contact probabilities
5. Generate the production force field by learning from the training data against the reference

---

## Step-by-step guide

### 1. Prepare the system topology

Before running `pdb2gmx`, tell GROMACS where to find the `multi-ego-basic.ff` force field by setting `GMXLIB` to the root of the repository:

```bash
export GMXLIB=/path/to/multi-eGO
```

You can add this line to your shell profile (e.g. `~/.bashrc` or `~/.zshrc`) so it is set automatically in every session.

Then generate a GROMACS topology from your PDB file:

```bash
gmx pdb2gmx -f your_structure.pdb -ignh
```

Select the `multi-ego-basic` force field when prompted. This produces a `.gro` coordinate file and a `topol.top` topology.

Create the input directory structure:

```
inputs/
└── SYSTEM_NAME/
    └── topol.top
```

### 2. Analyse a training simulation

Given an existing all-atom MD trajectory, first extract contact histograms using `cmdata`:

```bash
cmdata -f trajectory.xtc -s topology.tpr
```

Then convert the histograms into contact matrices using `make_mat.py`:

```bash
python tools/make_mat/make_mat.py \
    --histo     MD_DIRECTORY/histo/ \
    --target_top MD_DIRECTORY/topol.top \
    --mego_top   inputs/SYSTEM_NAME/topol.top \
    --out        inputs/SYSTEM_NAME/md_ensemble
```

Copy the topology and force field into the training folder:

```
inputs/
└── SYSTEM_NAME/
    ├── topol.top
    └── md_ensemble/
        ├── topol.top
        ├── intramat_1_1.ndx.h5
        └── all-atom.ff/
```

> **Note:**  The `moleculetype` name in all topology files must be consistent. The program will exit with an error if names do not match.

### 3. Generate the molten-globule prior (`mg`)

The `mg` prior provides generic local interactions and is used as the starting point for the reference simulation. Generate it with:

```bash
mego --system SYSTEM_NAME --egos mg
# or, from the repository root:
python multiego.py --system SYSTEM_NAME --egos mg
```
> **Note:** before running, ensure that the `moleculetype` name in all topology files is consistent. The program will exit with an error if names do not match.

Output files are written to `outputs/SYSTEM_NAME/mg_#/` and contain:

- `ffnonbonded.itp` — copy into your simulation directory
- `topol_mego.top` — copy into your simulation directory
- `meGO.log` — a log including the detail of the generated force field 

Run the reference simulation using the provided `mdp` files in order:

```
1. ff_em.mdp       (energy minimisation)
2. ff_cg.mdp       (energy minimisation)
3. ff_aa-posre.mdp (restrained all-atom equilibration)
4. ff_aa.mdp       (production reference run)
```

### 4. Run and analyse the reference simulation

Once the reference simulation is complete, extract its contact data exactly as in step 2, but write the output into the `reference/` folder:

```bash
cmdata -f reference_trajectory.xtc -s reference_topology.tpr

python tools/make_mat/make_mat.py \
    --histo      RC_DIRECTORY/histo/ \
    --target_top RC_DIRECTORY/topol.top \
    --mego_top   inputs/SYSTEM_NAME/topol.top \
    --out        inputs/SYSTEM_NAME/reference
```

The final input directory should look like:

```
inputs/
└── SYSTEM_NAME/
    ├── topol.top
    ├── reference/
    │   ├── topol.top
    │   ├── intramat_1_1.ndx.h5
    │   ├── ffnonbonded.itp
    │   └── topol_mego.top 
    └── md_ensemble/
        ├── topol.top
        ├── intramat_1_1.ndx.h5
        └── all-atom.ff/
```

### 5. Generate the production force field

```bash
mego --system SYSTEM_NAME --egos production --epsilon 0.3 --train md_ensemble
# or, from the repository root:
python multiego.py --system SYSTEM_NAME --egos production --epsilon 0.3 --train md_ensemble
```

`--epsilon` sets the largest energy (in kJ/mol) that the reweighting adds on top of the prior interaction of a contact pair; 0.3 kJ/mol is a reasonable starting value for most proteins. A learned contact becomes attractive only if its epsilon exceeds `epsilon_min` (0.07 kJ/mol).

The reweighting rule can be tuned with these options, on the command line or in the config file:

- `scale: epsilon0` (default) adds `epsilon * ln(p_MD/P) / |ln p_floor|` to the prior epsilon; `scale: epsilon0_minus_min` uses `epsilon - epsilon_min` instead of `epsilon` (the previous rule).
- `scale: temperature` uses `kB T / n_eff` instead of `epsilon`, contact by contact: `T` is the temperature (K) of the training, given as `temperature` in each reference in place of `epsilon`, and `n_eff` is the mean number of atom contacts formed when the residue pair is in contact (at least 1). The terminal output and `meGO.log` give the equivalent `epsilon` for `scale: epsilon0`, `kB T / mean(n_eff)`.
- `logit` (off by default) uses the change of contact log-odds instead of the log ratio: `logit(p_MD*) - logit(p_RC*)`, with `p* = max(p, t) * (1 - t)`, `t` the probability threshold of the training (`t_MD`, for `p_MD`) and of the reference (`t_RC`, for `p_RC`), normalised by `|logit(t_RC)|`. With `t_RC = t_MD`, rare contacts get the same energy as with the log ratio; frequent contacts also get the `(1 - p)` terms, so a contact going from `p_RC = 0.5` to `p_MD = 1` gains about the full scale. The terminal output and `meGO.log` give both thresholds.
- `p_rc_th` (off by default) gives the reference its own probability threshold `t_RC`, from the cumulative distribution of the reference probabilities as `md_threshold` is from the training ones (`md_threshold` if they are all 0). `t_RC` floors the reference probability and sets the normalisation, `|ln t_RC|` (or `|logit(t_RC)|` with `logit`). Without it `t_RC = t_MD`.
- `hbond_learn: learn` (default) learns the distance of every attractive pair from the training; `hbond_learn: fixed` keeps the prior distance (sigma) for the backbone H-bond triplet pairs H-O, N-O and C-H, so the H-bond geometry does not change (their epsilon is learned as usual). If the reference prior of a pair is not attractive, the sigma of the mg prior is used.
- `distance_mode: softmin` (default) uses make_mat's `distance` (an exponential soft-minimum of the in-contact distances, close to their 5th percentile) for the sigma of attractive pairs, as before; `pmf` uses the minimum of the in-contact potential of mean force (make_mat column `distance_pmf`, maximum of the smoothed p(r)/r^2) and `pmf_window` the same minimum searched within [softmin, softmin + 0.03 nm] (`distance_pmf_window`), so that a population further out inside the cutoff does not take it. The pmf modes need training matrices written by make_mat from this version; walls keep the soft-min distance of the reference.
- `learn_local_pairs: all` (default) learns every local intramolecular pair (4-5 bonds apart, written in `[ pairs ]`), as before; `no_phipsi` does not learn those whose distance depends on a backbone phi/psi torsion, leaving the Ramachandran distribution to the dihedrals / CMAPs; `none` learns no local pair; `torsion` classifies pairs at any bond distance by the torsions that set their distance: rigid pairs and class A (the torsions of one residue, both atoms within that residue ± 1, i.e. what a single-residue CMAP or side-chain term already sets) are not learned, class B (the torsions of 2-3 consecutive residues: turns, helix nucleation, side chain–neighbour backbone) learns only the energy (prior sigma) with one correction shared per torsion window, class C is learned as usual. Pairs that are not learned keep the mg prior.
- `n_eff_floor: none` (default) floors n_eff at 1, as before; `n_eff_floor: bond` (scale temperature only) floors it at the bonded neighbourhood of the main atom contact of each enriched residue contact: with (a, b) the atom pair of largest training probability and N(x) = x plus the heavy atoms bonded to it, a residue contact with n_eff below |N(a)| |N(b)| (O-O 4, N-CA 12, CA-CA 16) gets n_eff = |N(a)| |N(b)|, and the pairs of N(a) x N(b) below md_threshold are learned with the main contact's change (energy only, prior sigma). The residue contact keeps its total energy, spread over the atoms that are necessarily close whenever (a, b) is, instead of all of it on one pair (e.g. two carbonyl oxygens at the edge of their cutoffs).
- `sigma_rule: absolute` (default) sets the sigma of learned attractive pairs from the training distance, sigma_train = d_train / 2^(1/6), as before; `sigma_rule: gated` pulls the prior sigma towards sigma_train by the fraction of the probability change used by the energy step, sigma = sigma_prior + a (sigma_train - sigma_prior) with a = min(1, |change| / N), when the reference probability is above its threshold and the prior is attractive, and uses sigma_train otherwise. Pairs whose probabilities already agree keep their sigma, a contact the reference never forms takes the training distance, and sigma never moves beyond the training value, so it does not drift over iterations. `sigma_rule: damped` corrects the prior sigma by the measured change, sigma = sigma_prior + lambda (sigma_train - sigma_ref) with lambda = (1 - t_MD/p_MD)(1 - t_RC/p_RC), only for pairs whose prior epsilon is at least one share of a residue contact (the others keep the prior sigma), and never moves sigma further from sigma_train than |mean b| + sd b or its current distance, whichever is larger, b = sigma_ref - sigma_prior being the estimator bias of the reference in the pair's class (pair type x prior-epsilon bin); its fixed point under iteration is d_ref = d_train. `sigma_rule: resolved` learns the training sigma only for pairs whose training and reference distances (same `distance_mode`) differ by more than `sigma_resolve_c` (default 1) pooled spreads of the in-contact distance, the spread of each matrix being d_pmf - d_softmin (floored at 0.01 nm); the other pairs keep the prior sigma, so training equal to reference returns the prior, and pairs whose distance does differ get a fixed target that does not drift over iterations.
- `n_eff_weight: none` (default) shares the correction of a residue contact equally among its atom pairs (kB T / n_eff each), as before; `n_eff_weight: energy` (scale temperature only) shares it in proportion to the energy each pair carries in the prior, w_k = max(epsilon_prior, 0) + epsilon_min, i.e. a per-pair n_eff_k = sum_l w_l q_l / w_k (floored at 1). The residue contact keeps its total, but the pairs that hold its energy (e.g. the backbone H-bond triplet H-O, N-O, C-H) take most of the correction and weak companions little. With `n_eff_floor: bond` the floor scales the residue pair's total and keeps the shares.
- `train_cap` (off by default) caps a learned epsilon at the energy its training probability alone would give (the previous rule).
- `band_promotion` (off by default): learned contacts with `0 < epsilon <= epsilon_min` are not dropped; the strongest of them are set to `epsilon_min`, down to a threshold chosen so that the `p_MD`-weighted attraction of the whole band is kept (as on the openmm2 branch).

`scale: epsilon0_minus_min` together with `train_cap` reproduces the previous rule. Example config with the temperature scale:

```yaml
- system: GB1
- egos: production
- scale: temperature
- band_promotion
- input_refs:
  - reference: reference
    train: md_ensemble
    matrix: intramat_1_1
    temperature: 300
```

Output is written to `outputs/SYSTEM_NAME/production_#/`. Copy `ffnonbonded.itp` and `topol_mego.top` to your simulation directory as before, and run using `ff_aa.mdp` as the production mdp file.

> **Note:** before running, ensure that the `moleculetype` name in all topology files is consistent. The program will exit with an error if names do not match.

When learning from multiple training simulations or multiple reference conditions simultaneously, use a YAML configuration file instead of command-line arguments:

```bash
mego --config config.yml
# or, from the repository root:
python multiego.py --config config.yml
```

A typical config file looks like:

```yaml
- system: SYSTEM_NAME
- egos: production
- symmetry: 
  - ARG NH1 NH2
  - ASP OD1 OD2
  - GLU OE1 OE2
  - PHE CD1 CD2
  - PHE CE1 CE2
  - TYR CD1 CD2
  - TYR CE1 CE2
  - CTER O1 O2
- input_refs:
  - reference: reference_a
    train: native_MD
    matrix: intramat_1_1
    epsilon: 0.25
  - reference: reference_b
    train: fibril
    matrix: intramat_1_1
    epsilon: 0.25
  - reference: reference_b
    train: fibril
    matrix: intermat_1_1
    epsilon: 0.25
```

Each entry under `input_refs` defines one training/reference pair. Intra- and inter-molecular contacts can be learned simultaneously by listing both matrix types.

---

## Developers

- Fran Bacic Toplek
- Carlo Camilloni
- Riccardo Capelli
- Bruno Stegani

---

## Cite us

If you use multi-*e*GO in your work, please cite the relevant papers:

### Method
1. Scalone, E., et al. [Multi-eGO: An in silico lens to look into protein aggregation kinetics at atomic resolution.](https://www.pnas.org/doi/10.1073/pnas.2203181119) *Proc. Natl. Acad. Sci. USA* 119, e2203181119 (2022). ([preprint](https://www.biorxiv.org/content/10.1101/2022.02.18.481033v2))
2. Bacic Toplek, F., Scalone, E., et al. [Multi-eGO: model improvements towards the study of complex self-assembly processes.](https://doi.org/10.1021/acs.jctc.3c01182) *J. Chem. Theory Comput.* 20, 459–468 (2024). ([preprint](https://doi.org/10.26434/chemrxiv-2023-67255))

### Applications
3. Pennacchietti, V., et al. [A PDZ tandem repeat folds and unfolds via different pathways.](https://dx.doi.org/10.1002/pro.5203) *Protein Sci.* 33, e5203 (2024).
4. Stegani, B., et al. [Estimation of Ligand Binding Free Energy Using Multi-eGO.](https://doi.org/10.1021/acs.jcim.4c01545) *J. Chem. Inf. Model.* 65, 351–362 (2025). ([preprint](https://doi.org/10.26434/chemrxiv-2024-jcmgc-v2))
5. Stegani, B. and Capelli, R. [Kinetic rate calculation via non-equilibrium dynamics.](https://doi.org/10.1063/5.0277524) *J. Chem. Phys.* 163, 104103 (2025).
6. Kulshrestha, A., et al. [Multiscale Simulations Elucidate the Mechanism of Polyglutamine Aggregation and the Role of Flanking Domains in Fibril Polymorphism](https://pubs.acs.org/doi/10.1021/acs.jpcb.5c06627) *J. Phys. Chem. B* 129, 43, 11205 (2025)
