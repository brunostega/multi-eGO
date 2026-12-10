# Backbone CMAPs with a lowered alpha_R <-> PII/beta barrier (delta = 6.5 kJ/mol)

Built 2026-12-10 with `tools/cmap_builder/lower_barriers.py` from `multi-ego-basic.ff/cmap` at 300.0 K. Select with `--cmap_dir` when generating the model.

U' = U - delta_res * G * ramp(F - F_aR) + sum_k c_k W_k (see the docstring of lower_barriers.py): the ridge between alpha_R and PII/beta (psi 15-110 deg on the phi < 0 side, mirrored for GLY) is lowered by delta_res where the free energy is near the saddle height, not where the population is; the helical-core population is kept exactly and the other basin interiors keep their ratios. The lowered ridge gains some population, which shows up in the alpha_R basin column (psi < 50) and slightly in PII. delta_res is limited so that at least 2.49 kJ/mol of barrier is left without making a new one. Expected speed-up of alpha_R <-> PII/beta flips (transition-state theory): exp(delta_res/kT), 13.5 for the full delta. Copied unchanged: PRO.

Barriers are free energies (kJ/mol) on the unbiased-run histogram + map surface, from the alpha_R core (and from the PII/beta side). Populations in %: input -> new map. Core = Lifson-Roig box (phi -100..-30, psi -67..-7).

| res | delta_res | barrier from aR | barrier from PII/beta | core | aR basin | PII | beta | dG(aL-aR) | max curvature | eff. frames |
|---|---|---|---|---|---|---|---|---|---|---|
| ALA | 6.50 | 10.9 -> 5.3 | 17.7 -> 11.5 | 8.36 -> 8.36 | 10.4 -> 15.6 | 59.0 -> 53.5 | 29.9 -> 30.4 | 7.64 -> 9.13 | 290 -> 455 | 31,294 |
| ARG | 5.47 | 9.3 -> 4.1 | 17.8 -> 12.3 | 4.84 -> 4.84 | 6.8 -> 9.7 | 52.5 -> 49.8 | 40.0 -> 39.8 | 5.99 -> 7.13 | 305 -> 472 | 69,496 |
| ASN | 2.70 | 5.9 -> 3.2 | 18.9 -> 16.2 | 1.78 -> 1.78 | 2.8 -> 3.6 | 32.5 -> 32.2 | 64.0 -> 63.5 | 3.71 -> 4.31 | 507 -> 507 | 10,303 |
| ASP | 3.52 | 6.9 -> 5.3 | 17.6 -> 15.9 | 3.50 -> 3.50 | 5.4 -> 7.0 | 39.8 -> 39.0 | 53.9 -> 53.2 | 5.35 -> 6.08 | 504 -> 504 | 23,216 |
| CYS | 1.77 | 4.7 -> 3.0 | 16.5 -> 14.8 | 2.05 -> 2.05 | 4.0 -> 4.5 | 39.1 -> 38.8 | 56.2 -> 56.0 | 4.86 -> 5.19 | 458 -> 458 | 61,715 |
| GLN | 5.95 | 9.9 -> 4.3 | 17.3 -> 11.3 | 5.58 -> 5.58 | 7.8 -> 11.1 | 43.3 -> 41.2 | 48.2 -> 46.9 | 6.09 -> 7.25 | 291 -> 434 | 103,320 |
| GLU | 5.63 | 9.5 -> 4.1 | 18.5 -> 12.9 | 3.94 -> 3.94 | 5.3 -> 7.5 | 57.1 -> 55.0 | 37.1 -> 37.0 | 6.14 -> 7.20 | 277 -> 421 | 68,390 |
| GLY | 6.50 | 13.2 -> 7.9 | 8.2 -> 1.9 | 16.47 -> 16.46 | 32.2 -> 31.4 | 8.5 -> 9.5 | 9.3 -> 9.1 | -0.01 -> -0.24 | 106 -> 383 | 22,668 |
| HIS | 4.52 | 8.1 -> 3.8 | 19.3 -> 15.0 | 1.37 -> 1.37 | 4.3 -> 4.8 | 38.4 -> 38.2 | 57.0 -> 56.7 | 7.33 -> 7.69 | 441 -> 441 | 39,498 |
| ILE | 3.18 | 6.5 -> 3.3 | 19.0 -> 15.9 | 1.61 -> 1.61 | 3.2 -> 3.6 | 49.5 -> 49.3 | 47.2 -> 47.1 | 10.78 -> 11.07 | 357 -> 379 | 105,751 |
| LEU | 4.69 | 8.4 -> 3.9 | 15.6 -> 10.9 | 6.72 -> 6.72 | 10.2 -> 13.0 | 60.3 -> 57.0 | 28.9 -> 29.5 | 7.52 -> 8.36 | 217 -> 418 | 107,078 |
| LYS | 5.44 | 9.3 -> 4.0 | 19.2 -> 13.7 | 3.39 -> 3.39 | 4.7 -> 6.6 | 53.2 -> 51.6 | 41.4 -> 41.2 | 5.30 -> 6.26 | 288 -> 408 | 69,215 |
| MET | 4.03 | 7.5 -> 3.6 | 19.0 -> 15.0 | 2.37 -> 2.37 | 3.7 -> 4.7 | 51.8 -> 51.0 | 44.2 -> 43.9 | 6.53 -> 7.25 | 412 -> 412 | 52,075 |
| PHE | 4.16 | 7.7 -> 3.7 | 16.5 -> 12.3 | 3.99 -> 3.99 | 6.0 -> 8.0 | 43.4 -> 42.2 | 50.1 -> 49.4 | 6.80 -> 7.67 | 434 -> 434 | 42,412 |
| SER | 5.10 | 8.9 -> 3.9 | 18.2 -> 13.1 | 2.77 -> 2.77 | 4.3 -> 6.0 | 48.6 -> 47.4 | 46.4 -> 45.9 | 5.61 -> 6.55 | 302 -> 387 | 43,507 |
| THR | 4.48 | 8.1 -> 3.7 | 19.2 -> 14.7 | 2.05 -> 2.05 | 4.3 -> 4.9 | 39.3 -> 39.0 | 56.4 -> 56.0 | 11.50 -> 11.90 | 406 -> 406 | 68,151 |
| TRP | 3.68 | 7.1 -> 3.5 | 20.2 -> 16.6 | 1.53 -> 1.53 | 2.4 -> 3.0 | 52.5 -> 52.0 | 44.9 -> 44.7 | 6.43 -> 7.04 | 510 -> 510 | 16,235 |
| TYR | 5.24 | 9.0 -> 4.0 | 17.5 -> 12.3 | 4.85 -> 4.85 | 7.1 -> 9.9 | 45.7 -> 43.8 | 46.7 -> 45.9 | 7.18 -> 8.24 | 351 -> 490 | 74,465 |
| VAL | 3.80 | 7.2 -> 3.5 | 19.7 -> 15.9 | 1.75 -> 1.75 | 3.2 -> 3.7 | 49.4 -> 49.1 | 47.3 -> 47.2 | 11.39 -> 11.82 | 376 -> 387 | 75,116 |
