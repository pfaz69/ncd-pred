# Datasets

This repository does **not** ship the shipboard electrical load CSV (third-party / project data).

## Fincantieri (paper default)

1. Obtain `TimeSeries-HV_Distribution-SHARED_Data_Only.csv` from your project archive or the authors.
2. Place it here:

   ```
   data/fincantieri/TimeSeries-HV_Distribution-SHARED_Data_Only.csv
   ```

3. Run `main_mp.py` or `scripts/run_main.sh`.

## Custom data directory

```bash
export NCD_PRED_DATA_DIR=/path/to/your/data_root
```

The loader then expects the same subfolder layout, e.g. `fincantieri/TimeSeries-HV_Distribution-SHARED_Data_Only.csv` under that root.

## Other loaders

`data_setup.load_data()` still supports synthetic `Test_1D`, `Artificial2D_1`, and optional paths for IHEPC, IOWA, and solar-radiation sets if you add the corresponding files under `data/`.