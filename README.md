# NCD-Pred (MDPI *Forecasting*)

Research code for **NCD-Pred: Forecasting Multichannel Shipboard Electrical Power Demand Using Neighborhood-Constrained VMD** ([Fazzini et al., 2025](https://doi.org/10.3390/forecast7030044)).

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24820139.svg)](https://doi.org/10.5281/zenodo.24820139)

This repository isolates the implementation that lived under `MULTIVARIATEVMD_GI/` in [VMD-based-Studies-INM](https://github.com/pfaz69/VMD-based-Studies-INM). **NCD-Pred** corresponds to the **`NCVMD`** decomposition branch plus the shared LSTM mode-level forecasting pipeline.

## Repository layout

```
ncd-pred/
├── main_mp.py              # Main experiment driver (decomposition + forecasting)
├── ncvmd.py, mvmd.py       # NCVMD and MVMD
├── VMD_pers.py, VMD_extended.py
├── forecasting.py, models.py, partitions.py
├── granger_causality.py    # Granger / MSC analyses (paper figures)
├── plot_results.py, latex_gen*.py
├── data_setup.py           # Data loading (see data/)
├── scripts/run_main.sh     # Paper default (fincantieri, 4 channels)
├── data/fincantieri/       # Place shipboard CSV here (not redistributed)
└── Results/, Latex/        # Created at run time
```

## Requirements

- Python 3.10+ recommended  
- TensorFlow 2.x, NumPy, SciPy, pandas, scikit-learn, matplotlib, statsmodels  

See `requirements.txt`. For bit-reproducible CPU runs, the original project used a conda env named `prediction` (see `docs/reproducibility.md`).

## Data

The **fincantieri** experiment expects:

`data/fincantieri/TimeSeries-HV_Distribution-SHARED_Data_Only.csv`

Column names used by default:

- `Acc. Substation Trafo #131` … `#232` (P1–P4 in the paper)

Details: `data/README.md`. Override the data root with `NCD_PRED_DATA_DIR`.

## Quick start

```bash
cd ncd-pred
pip install -r requirements.txt

# After placing the CSV under data/fincantieri/
python3 main_mp.py --chosen_dataset=fincantieri --tau=0.0 --init=4 --epochs=15

# Or use the helper script
./scripts/run_main.sh
```

### Methods

Benchmarks from the paper (default):

```bash
python3 main_mp.py --methods=VMD,MVMD,VMDMS,NCVMD
```

`NCVMD` is **NCD-Pred**. Run a subset with e.g. `--methods=NCVMD`.

## Citation

Cite the **article** (method and evaluation):

```bibtex
@article{fazzini2025ncdpred,
  author  = {Fazzini, Paolo and La Tona, Giuseppe and Montuori, Marco and Diez, Matteo and Di Piazza, Maria Carmela},
  title   = {{NCD-Pred}: Forecasting Multichannel Shipboard Electrical Power Demand Using Neighborhood-Constrained {VMD}},
  journal = {Forecasting},
  year    = {2025},
  volume  = {7},
  number  = {3},
  pages   = {44},
  doi     = {10.3390/forecast7030044}
}
```

Cite the **software** (this repository / reproducibility):

```bibtex
@software{fazzini2025ncd_pred_code,
  author       = {Fazzini, Paolo and La Tona, Giuseppe and Montuori, Marco and Diez, Matteo and Di Piazza, Maria Carmela},
  title        = {NCD-Pred: Forecasting code (Neighborhood-Constrained {VMD})},
  year         = {2025},
  publisher    = {Zenodo},
  version      = {v0.1.1},
  doi          = {10.5281/zenodo.24820139},
  url          = {https://github.com/pfaz69/ncd-pred}
}
```

Software archive: [10.5281/zenodo.24820139](https://doi.org/10.5281/zenodo.24820139) · See also `CITATION.cff`.

## License

MIT — see `LICENSE`.

## Related software

Decomposition-only reference implementation: [pfaz69/ncvmd](https://github.com/pfaz69/ncvmd).