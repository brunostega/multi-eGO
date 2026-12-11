# multi-eGO data files

- `coil_cmap_300K.npz`: the transferable coil CMAP library used by `multiego/cmap.py`.
  - 8,820 grids of 24×24 points in kJ/mol, keyed `L|X|R`.
  - Adapted from the Neighbor-Dependent Ramachandran Distributions (NDRD, https://dunbrack.fccc.edu/lab/ndrd; Ting et al., PLoS Comput Biol 6:e1000763, 2010), which are distributed under CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/). The NDRD TCB densities were smoothed and combined with bare multi-eGO distributions into potentials.
  - How it was made, the licence and the attribution requirements are in `tools/coil_cmap/README.md`.
  - Current version (Dec 2026): refitted with Gly CA as a backbone atom and the chi1-corrected prior, then max-ent
    reweighted against backbone J couplings (GxG/GxyG peptides and blocked amino acids; theta 0.3, helix shift kept in
    full, residue ranking of the helix propensities kept) with the correction switched off on phi > 0 so the alpha-L
    populations stay as before. It goes with the backbone H-bond PAIR_EPS x1.5 of type_definitions.py.
- `sidechain_pairs.json`: scale factors of the side-chain/backbone repulsions of the chi rotamer correction
  (`multiego/sidechain.py`; the chi dihedrals of the same fit are in `multi-ego-basic.ff/aminoacids.rtp`).
- `backbone_terminal_cosines.json`: the backbone φ/ψ cosines of multi-ego-basic.ff before the coil CMAP. They are used for the chain-terminal torsions.

## openmm2 (port of Dec 2026)

These files come from `mg-lownuc-sidechain` (5c38d734). In openmm2 they are used through `--backbone`:
`coil` uses the coil CMAP and the side-chain CMAPs; every mode uses the terminal terms (`terminal_300K.npz`,
`backbone_terminal_cosines.json`), and `gromos` puts the cosines of `backbone_terminal_cosines.json` on every residue.
The coil and side-chain CMAPs were fitted with the mg prior of `mg-lownuc-sidechain` (Gly CA rules, ATT_SIGMA rrep,
the softer 1-5 O(i)-C(i+1) / C(i)-N(i+2) repulsions and the LJ backbone H-bond PAIR_EPS), which openmm2 does not
use: populations and helix propensities obtained with the openmm2 prior and `--hbond` must be re-checked.
GROMACS reads at most 19 characters per atom type in `[ cmaptypes ]`: with long molecule names (e.g.
`Protein_chain_A`) the sb_types are longer and grompp fails with "Unknown atomtype"; rename the molecule in the input
topology (the OpenMM output is not affected).
