# Time-uniform phase-error estimation and adaptive stopping for finite-key decoy-state quantum key distribution

Anurag Kumar Thakur and Ravishankar Mehta

Department of Computer Science and Engineering, Birla Institute of Technology, Mesra, Ranchi, India

This repository holds the code, the notebooks with their printed outputs, the result tables, the Monte Carlo outputs and the figures of the paper. A finite-key BB84 session usually fixes its block size before it starts. The paper bounds the phase-error rate with time-uniform martingale bounds that stay valid at any stopping time, so a session can check its counts as they arrive, stop once the target key length is certified, or abort early when the error rate leaves no room for a key. The bounds also cover decoy-state BB84 with weak coherent pulses, over fibre and over satellite passes.

![Failure probability of the bounds under optional stopping](figures/fig2_coverage.png)

Checked at every look, the binomial bound failed in 4.13% to 5.05% of simulated sessions, and the martingale bounds stayed below the 1% target (Fig. 2 of the paper).

## Folders

| Folder or file | Content |
|---|---|
| `code/seqqkd.py` | time-uniform mixture bounds, phase-error bound and key length (Sections 4 and 5), baseline bounds (Appendix A) |
| `code/seqqkd_decoy.py` | decoy-state bounds (Section 6), fibre channel and satellite-pass model (Section 7.7) |
| `code/reproduce.py` | reruns the experiments and draws Figs. 1 to 6 |
| `notebooks` | the analysis with its printed outputs |
| `results/tables` | the CSV tables behind the figures and tables of the paper |
| `results/summaries` | JSON summaries of the Monte Carlo experiments |
| `results/raw` | per-session Monte Carlo outputs as NumPy `.npz` files |
| `figures` | Figs. 1 to 6 as PNG files |
| `literature` | the screening of 90 papers from 2023 to 2026, their arXiv records and themes, and the checks of the reference list |

## From notebook to paper

| Notebook | Content | Paper | Step of `reproduce.py` |
|---|---|---|---|
| `01_literature_screening` | screening of 90 arXiv papers from 2023 to 2026 | Section 2 | |
| `02_bounds_and_tightness` | key length at fixed block sizes, smallest block with a key, check of the quadrature | Section 7.2, Fig. 1, Tables 1 and 2, Appendix B | `tightness` |
| `03_coverage_under_optional_stopping` | failure rates when the bounds are checked at every look | Section 7.3, Fig. 2 | `coverage` |
| `04_target_key_stopping` | stopping at a target key length against block designs | Section 7.5, Fig. 3, Table 4 | `target` |
| `05_early_abort` | early abort of attacked sessions and false aborts of honest ones | Section 7.6, Fig. 4 | `abort` |
| `06_stress_tests` | public error-correction leak, dense looks, iterative sifting, a failure target of 0.001 and a target-aware attack | Section 7.4, Table 3 | `gaps` |
| `07_decoy_states_and_satellite` | decoy-state key over fibre and over satellite passes | Section 7.7, Figs. 5 and 6 | `decoy`, `satellite` |
| `08_figures` | Figs. 1 to 6 as printed | Figs. 1 to 6 | |
| `09_reproducibility_checks` | runs of `reproduce.py` and checks of the numbers quoted in the text | Section 7 | |
| `10_citation_checks` | DOI and citation checks of the reference list | References | |

## Requirements

Python 3.13 with the package versions in `requirements.txt`:

    pip install -r requirements.txt

## Run

    python code/reproduce.py --out reproduced

reruns every step at the paper's settings and writes the result tables and Figs. 1 to 6 to `reproduced/` in about half an hour on two CPU cores.

    python code/reproduce.py --quick --out quick_test

reruns every step with small trial counts in about 12 minutes. `--skip` leaves out steps by the names in the last column above.

The random seeds are those used for the paper, so a full run with these package versions reproduces its Monte Carlo numbers. Three tables come from the notebooks alone: `tightness_selected.csv` (Table 1) and `quadrature_check.csv` (Appendix B) from notebook 02, and `target_key_variants.csv` (Table 4) from notebook 04. The notebooks are a record of the analysis. They call helper functions for paper and DOI look-ups, for the screening and for figure styling. These functions are not part of this repository, and the lines that loaded them are left out. `code/reproduce.py` is the standalone way to regenerate the results.

## Licence

MIT License, see `LICENSE`.

## Citation

`CITATION.cff` holds the citation data.

![DOI](https://zenodo.org/badge/1511436652.svg)

## Acknowledgement

The arXiv records in `literature` were retrieved through the arXiv API. Thank you to arXiv for use of its open access interoperability.
