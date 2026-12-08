# Medical Imaging AI Lab

**Automated Whole-Liver Segmentation Using 2D U-Net**

[简体中文](README.zh-CN.md) · [日本語](README.ja.md)

An undergraduate-led study evaluated a locked 2D U-Net on all 20 held-out MSD Task03 Liver cases. Mean test Dice was **0.9188** (case-bootstrap 95% CI 0.8631–0.9502). Epoch 40 maximized mean Dice on the 19 validation cases (**0.9335**). The fixed split was 92/19/20. This was an internal holdout from the same dataset. External multicenter validation remains open.

## Final held-out results

[Test protocol](docs/assets/final/TEST_PROTOCOL.md) · [Executive summary](docs/assets/final/Executive_Summary_EN.pdf) · [Portfolio](docs/assets/final/Research_Project_Portfolio_EN.pdf) · [Metrics](docs/assets/final/test_summary.csv)

## Reproduce the local environment

Use Windows x64, Python 3.12 and a CUDA-capable NVIDIA GPU. The recorded environment used PyTorch 2.14.1 with its CUDA 12.6 runtime and MONAI 1.6.2.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r outputs\requirements-lock.txt
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -m pytest -q tests
```

Acquire Task03 Liver from the [official MSD distribution](https://medicaldecathlon.com/dataaws/). Verify the archive MD5 `a90ec6c4aa7f6a3d087205e23d4e6397` and extract it to `data/raw/Task03_Liver/`. The official compressed archive and extracted contents together require about 58 GB. Run `scripts/verify_environment.py` and `scripts/verify_dataset.py` using the venv Python. Preserve `configs/splits.json`.

Run `start_app.bat` and select 中文, English or 日本語. The nine pages support data review, visualization, training, evaluation, inference and run management. Historical logs and machine-generated diagnostics use their original language.

Reproduction settings are in `configs/baseline.yaml` and the completed run's frozen `config.yaml`. The formal runner `python -m scripts.baseline001` starts training. `--resume path/to/last_checkpoint.pt` resumes a separately authorized experiment with the existing model and optimizer states. Source release excludes weights, so reproducing a checkpoint requires running the protocol or obtaining an authorized checkpoint separately.

Data source: Antonelli et al., [The Medical Segmentation Decathlon](https://doi.org/10.1038/s41467-022-30695-9). Dataset and adapted CT panels: [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).

