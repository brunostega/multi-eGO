# Backbone CMAPs with a lowered alpha_R <-> PII/beta barrier (delta = 2.5 kJ/mol)

Built 2026-12-10 with `tools/cmap_builder/lower_barriers.py` from `multi-ego-basic.ff/cmap` at 300.0 K. Select with `--cmap_dir` when generating the model.

U' = U - delta_res * G * ramp(F - F_aR) + sum_k c_k W_k (see the docstring of lower_barriers.py): the ridge between alpha_R and PII/beta (psi 15-110 deg on the phi < 0 side, mirrored for GLY) is lowered by delta_res where the free energy is near the saddle height, not where the population is; the helical-core population is kept exactly and the other basin interiors keep their ratios. The lowered ridge gains some population, which shows up in the alpha_R basin column (psi < 50) and slightly in PII. delta_res is limited so that at least 2.49 kJ/mol of barrier is left without making a new one. Expected speed-up of alpha_R <-> PII/beta flips (transition-state theory): exp(delta_res/kT), 2.7 for the full delta. Copied unchanged: PRO.

Barriers are free energies (kJ/mol) on the unbiased-run histogram + map surface, from the alpha_R core (and from the PII/beta side). Populations in %: input -> new map. Core = Lifson-Roig box (phi -100..-30, psi -67..-7).

| res | delta_res | barrier from aR | barrier from PII/beta | core | aR basin | PII | beta | dG(aL-aR) | max curvature | eff. frames |
|---|---|---|---|---|---|---|---|---|---|---|
| ALA | 2.50 | 10.9 -> 8.5 | 17.7 -> 15.2 | 8.36 -> 8.36 | 10.4 -> 11.1 | 59.0 -> 58.2 | 29.9 -> 30.0 | 7.64 -> 7.87 | 290 -> 290 | 22,152 |
| ARG | 2.50 | 9.3 -> 6.9 | 17.8 -> 15.2 | 4.84 -> 4.84 | 6.8 -> 7.3 | 52.5 -> 52.0 | 40.0 -> 40.0 | 5.99 -> 6.22 | 305 -> 329 | 59,426 |
| ASN | 2.50 | 5.9 -> 3.4 | 18.9 -> 16.4 | 1.78 -> 1.78 | 2.8 -> 3.5 | 32.5 -> 32.3 | 64.0 -> 63.5 | 3.71 -> 4.25 | 507 -> 507 | 10,260 |
| ASP | 2.50 | 6.9 -> 5.3 | 17.6 -> 15.9 | 3.50 -> 3.50 | 5.4 -> 6.3 | 39.8 -> 39.4 | 53.9 -> 53.5 | 5.35 -> 5.76 | 504 -> 504 | 22,269 |
| CYS | 1.77 | 4.7 -> 3.0 | 16.5 -> 14.8 | 2.05 -> 2.05 | 4.0 -> 4.5 | 39.1 -> 38.8 | 56.2 -> 56.0 | 4.86 -> 5.19 | 458 -> 458 | 61,715 |
| GLN | 2.50 | 9.9 -> 7.5 | 17.3 -> 14.8 | 5.58 -> 5.58 | 7.8 -> 8.2 | 43.3 -> 43.0 | 48.2 -> 48.0 | 6.09 -> 6.26 | 291 -> 294 | 85,518 |
| GLU | 2.50 | 9.5 -> 7.1 | 18.5 -> 16.0 | 3.94 -> 3.94 | 5.3 -> 5.6 | 57.1 -> 56.7 | 37.1 -> 37.1 | 6.14 -> 6.34 | 277 -> 277 | 60,713 |
| GLY | 2.50 | 13.2 -> 11.0 | 8.2 -> 5.8 | 16.47 -> 16.47 | 32.2 -> 31.8 | 8.5 -> 8.7 | 9.3 -> 9.5 | -0.01 -> -0.06 | 106 -> 353 | 19,297 |
| HIS | 2.50 | 8.1 -> 5.9 | 19.3 -> 17.0 | 1.37 -> 1.37 | 4.3 -> 4.4 | 38.4 -> 38.4 | 57.0 -> 56.9 | 7.33 -> 7.42 | 441 -> 441 | 38,142 |
| ILE | 2.50 | 6.5 -> 4.0 | 19.0 -> 16.5 | 1.61 -> 1.61 | 3.2 -> 3.4 | 49.5 -> 49.4 | 47.2 -> 47.1 | 10.78 -> 10.98 | 357 -> 357 | 105,067 |
| LEU | 2.50 | 8.4 -> 5.9 | 15.6 -> 13.1 | 6.72 -> 6.72 | 10.2 -> 10.9 | 60.3 -> 59.4 | 28.9 -> 29.1 | 7.52 -> 7.75 | 217 -> 322 | 93,056 |
| LYS | 2.50 | 9.3 -> 6.8 | 19.2 -> 16.7 | 3.39 -> 3.39 | 4.7 -> 5.1 | 53.2 -> 52.9 | 41.4 -> 41.4 | 5.30 -> 5.48 | 288 -> 290 | 63,042 |
| MET | 2.50 | 7.5 -> 5.1 | 19.0 -> 16.5 | 2.37 -> 2.37 | 3.7 -> 4.1 | 51.8 -> 51.5 | 44.2 -> 44.1 | 6.53 -> 6.83 | 412 -> 412 | 50,090 |
| PHE | 2.50 | 7.7 -> 5.2 | 16.5 -> 14.0 | 3.99 -> 3.99 | 6.0 -> 6.7 | 43.4 -> 42.9 | 50.1 -> 49.8 | 6.80 -> 7.15 | 434 -> 434 | 39,120 |
| SER | 2.50 | 8.9 -> 6.4 | 18.2 -> 15.7 | 2.77 -> 2.77 | 4.3 -> 4.7 | 48.6 -> 48.4 | 46.4 -> 46.3 | 5.61 -> 5.82 | 302 -> 302 | 39,954 |
| THR | 2.50 | 8.1 -> 5.6 | 19.2 -> 16.7 | 2.05 -> 2.05 | 4.3 -> 4.4 | 39.3 -> 39.2 | 56.4 -> 56.3 | 11.50 -> 11.61 | 406 -> 406 | 66,143 |
| TRP | 2.50 | 7.1 -> 4.6 | 20.2 -> 17.7 | 1.53 -> 1.53 | 2.4 -> 2.7 | 52.5 -> 52.2 | 44.9 -> 44.8 | 6.43 -> 6.74 | 510 -> 510 | 15,929 |
| TYR | 2.50 | 9.0 -> 6.6 | 17.5 -> 15.0 | 4.85 -> 4.85 | 7.1 -> 7.6 | 45.7 -> 45.3 | 46.7 -> 46.6 | 7.18 -> 7.41 | 351 -> 353 | 64,249 |
| VAL | 2.50 | 7.2 -> 4.8 | 19.7 -> 17.2 | 1.75 -> 1.75 | 3.2 -> 3.4 | 49.4 -> 49.3 | 47.3 -> 47.3 | 11.39 -> 11.58 | 376 -> 376 | 73,920 |
