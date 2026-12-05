# Coordinated-statcom-bess-reactive-support — Research Code and Results

This repository contains computational research materials: analysis scripts, benchmark input, tabular outputs, and generated figures. Manuscript text and manuscript-editing/build scripts are intentionally excluded.

## Repository structure

- `src/`: Python analysis scripts (Stages 1–6) and figure-generation script.
- `benchmarks/`: PGLib IEEE 30-bus MATPOWER benchmark file.
- `data/input/`: separately preserved Stage 5 CSV inputs supplied with the source archive.
- `data/results/`: prepared Stage 1–6 result tables (CSV/JSON).
- `figures/`: generated research figures (PNG).

## Environment

Python 3.10+ is recommended. The source README lists these core packages:
`pandapower`, `numpy`, `scipy`, `pandas`, `matplotlib`.
Some scripts may use additional packages depending on the selected analysis path.

Install core dependencies:

```bash
python -m pip install pandapower numpy scipy pandas matplotlib
```

## Running the analyses

Run commands from the repository root. The scripts use local imports and/or paths that were originally designed around the `working/` folder. For the original stage scripts, change into `src/` before running, for example:

```bash
cd src
python ac_opf_screen.py
```

The Stage 6 BESS active-power sweep is:

```bash
cd src
python bess_p_sweep.py
```

The figure-generation script expects result CSV files in the original project layout (`working/results/`). The published figure files are included in `figures/`; the script is preserved for provenance but may require path adjustment if run from this reorganized repository.

## Important interpretation notes

- The Stage 1–5 result CSVs are supplied outputs; rerunning optimization can produce numerical differences depending on software versions and solver behavior.
- The source notes explicitly distinguish the `case30`, `case_ieee30`, and `pglib_ieee30_v2307` network datasets. Do not combine their element counts, numerical outputs, or feasibility claims.
- Voltage limits in the configuration are study limits, not a certification claim.
- The supplied source README states that cost, SoC, and dynamic security validation are not included.
- Stage 5 source CSVs are retained under `data/input/` separately from the similarly named prepared result files to preserve their provenance.

## Scope

This repository is intended to make the computational work inspectable. Check the source scripts and result metadata before making claims about validation or reproducibility.
