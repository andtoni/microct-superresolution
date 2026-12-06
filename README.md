# microct-superresolution

[![CI](https://github.com/andtoni/microct-superresolution/actions/workflows/ci.yml/badge.svg)](https://github.com/andtoni/microct-superresolution/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-black.svg)](LICENSE)

3D deep-learning super-resolution, memory-bounded volumetric registration, and downstream morphometry equivalence testing for laboratory micro-CT scans of porous vascular scaffolds.

Public sanitised mirror of a doctoral research workstream at the Cardiovascular Research Unit, University of Cape Town. Raw micro-CT volumes, trained weights, and unpublished quantitative results are excluded until manuscript submission.

## Architecture

```mermaid
flowchart LR
  A["Micro-CT Ingest"] --> B["ctalign: Memory-Bounded 3D FFT-NCC Registration"]
  B --> C["3D SR Models: SR3DNet + 5 Baselines + Topology Losses"]
  C --> D["3-Seed Tiled Ensemble Inference"]
  D --> E["Shared nnU-Net v2 Segmentation"]
  E --> F["Morphometry & Transport (PoreSpy, OpenPNM, TauFactor)"]
  F --> G["Blinded TOST Equivalence (R / lme4)"]
```

## Repository Layout

- `ctalign/`: 14-module memory-bounded 3D FFT-NCC registration package streaming 16-slice chunks under an RSS memory watchdog (`docs/ctalign.md`).
- `models/`: `SR3DNet` (`sr_model.py`), five 3D comparator baselines (`sr_baselines.py`: `SRCNN3D`, `EDSR3D`, MONAI `BasicUNet`/`SwinUNETR`, 3D PatchGAN), and differentiable 3D topology losses (`topo_losses.py`: `porosity_loss`, `soft_cldice`, `soft_euler`, `granulometry`).
- `pipeline/`: Measured-degradation pair synthesis (`fit_degradation.py`), training (`train_sr_v3.py`), 3-seed seam-blended ensemble inference (`sr_final.py`, `seam.py`, `infer_sr.py`), blinding (`blind.py`), and pore-network/transport comparison (`transport.py`, `pnm_compare.py`, `tau_blocks.py`, `lbm_batch.py`).
- `stats/`: Pre-registered TOST equivalence and specimen-level bootstrap analysis (`stats_primary.R`).
- `schemas/` & `tests/`: JSON manifest validation, atomic I/O, and synthetic CPU 3D forward/backward & margin unit tests.
- `MODEL_CARD.md`: Full architecture, evaluation protocol, leakage controls, and limitations.

## 60-Second CPU Verification

```bash
pip install --index-url https://download.pytorch.org/whl/cpu torch
pip install numpy scipy pyyaml jsonschema pytest
python tests/test_smoke.py
pytest -v tests/test_models_cpu.py tests/test_compare_margins.py
```

## Design Tradeoffs & Limitations

- **Memory vs speed in 3D registration (`ctalign/`):** Naive full-volume FFT registration OOMed at 45 to 102 GB on 2000-cubed micro-CT volumes. Streaming 16-slice slabs with an explicit RSS watchdog cut peak RAM to 2.5 to 4.7 GiB at the cost of extra disk passes.
- **Downstream physics over PSNR:** Standard L1/L2 losses can improve PSNR while closing narrow inter-pore throats. We pair edge-aware and differentiable topology losses (`soft_cldice`, `soft_euler`) with identical-model segmentation and blinded TOST equivalence on physical transport endpoints.
- **Embargo boundary:** Trained checkpoints and raw scaffold volumes are held privately until publication; CI verifies model graphs, differentiable topology losses, schema contracts, and equivalence margin logic on synthetic CPU tensors.

## Citation & Licence

MIT Licence (`LICENSE`). Citation metadata is provided in `CITATION.cff`.
