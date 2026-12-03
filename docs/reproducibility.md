# Reproducibility notes

These notes mirror the original development setup in `MULTIVARIATEVMD_GI/notes_on_conda_envs.txt`.

## Conda environments (original)

| Environment       | GPU | Reproducibility                         |
|-------------------|-----|-----------------------------------------|
| `prediction`      | No  | Replicable (single- and multi-process)  |
| `forecasting-gpu` | Yes | Not fully replicable in multi-process   |

`main_mp.py` calls `setup_deterministic_environment(force_CPU=True)` by default for CPU-focused runs.

## Paper-related defaults

- Dataset: `fincantieri`, four transformer channels (P1–P4)
- Decomposition methods: `VMD`, `MVMD`, `VMDMS`, `NCVMD` (`NCVMD` = NCD-Pred)
- NCVMD: `beta = (0, 1200, 1200, 1200)`, `tau` from CLI (often `0.0` for NCVMD)
- Mode count `K = 12`, LSTM mode-level forecasting (`forecasting.py`)

Adjust `--epochs`, `--tau`, and `--init` to match the exact grid used in the article tables if needed.