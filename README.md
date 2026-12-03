# XRR fitting coursework

This repository contains the data-analysis workflow used for the XRR midterm report in *Materials Analysis and Characterization*.

## Model and fitting logic

- Structure: air / homogeneous carbon film / semi-infinite Si substrate.
- Radiation: Cu Kα, wavelength 0.15406 nm.
- Fixed substrate density: 2.329 g cm⁻³.
- Reflectivity: Parratt recursion.
- Roughness: Névot–Croce correction at the air/film and film/Si interfaces.
- Instrument response: Gaussian angular-resolution convolution.
- B–G low-angle curves: footprint correction.
- Optimisation: differential-evolution global search followed by bounded nonlinear least squares.
- Objective: residuals in log10 reflectivity space.

## Files

- `xrr_analysis.py`: complete fitting, diagnostics and plotting workflow.
- `data/`: the three course data files used in the report.
- `results/fit_results.json`: archived numerical results used for the report.
- `requirements.txt`: tested Python package versions.

## Reproduce the analysis

```bash
python -m venv .venv
python -m pip install -r requirements.txt
python xrr_analysis.py
```

Figures and a fresh `fit_results.json` are written to `outputs/`. The global-search seeds are fixed in the script so that the optimisation is reproducible.

## Interpretation note

For the micrometre-scale thick films, the available angular range does not directly resolve the dense Kiessig fringes. Their reported thicknesses are therefore model-dependent equivalent thicknesses. The thin-film result is additionally checked by a linear fit of fringe order against the normal scattering vector `qz`.

This repository is public so that the analysis steps and reported numerical results can be inspected and reproduced directly from the archived code and data.
