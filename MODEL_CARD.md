# Model Card: 3D Micro-CT Super-Resolution & Topology-Aware Pipelines

## Model Overview
- **Primary Architecture:** `SR3DNet` (`models/sr_model.py`), a 3D residual channel-attention network (RCAN-lite) designed for pre-upsampling super-resolution of low-resolution (LR) laboratory micro-CT volumes to match high-resolution (HR) reference scans.
- **Comparator Baselines (`models/sr_baselines.py`):** Five 3D reference architectures implemented under a shared interface: `SRCNN3D`, `EDSR3D`, MONAI `UNetSR` (`BasicUNet`), MONAI `SwinSR` (`SwinUNETR`), and a 3D PatchGAN discriminator/generator configuration.
- **Differentiable 3D Topology Losses (`models/topo_losses.py`):** Differentiable 3D `porosity_loss`, `soft_cldice` (skeleton connectivity), `soft_euler` (Euler characteristic proxy), and differentiable morphological `granulometry`.
- **Ensemble & Tiled Inference (`pipeline/sr_final.py`, `pipeline/seam.py`, `infer_sr.py`):** 3-seed ensemble tiled inference with Hann/linear overlap blending to eliminate tile-boundary seams on large 3D volumes (`2000^3` voxels).
- **Registration Companion (`ctalign/`):** 14-module memory-bounded 3D FFT-NCC registration package streaming 16-slice chunks under an RSS memory watchdog (`memguard.py`), reducing peak RAM from 45–102 GB to 2.5–4.7 GiB on full-scale micro-CT volumes.

## Training & Evaluation Protocol
- **Paired & Measured-Degradation Regimes:** Supports paired physical LR/HR volumes registered via `ctalign/` as well as measured-degradation synthetic pair generation (`pipeline/fit_degradation.py`, `pipeline/train_sr_v3.py`).
- **Leakage Control:** Strict specimen-level splitting (leave-one-architecture-out and locked held-out test specimens) so no sub-volume from a test scaffold appears in training or validation.
- **Downstream Validation Metrics:**
  - Image fidelity: PSNR, SSIM.
  - Identical-model segmentation (`nnU-Net v2`): Dice, clDice, ASSD.
  - Quantitative scaffold morphometry & transport: bulk porosity, local pore/strut thickness, pore-network connectivity (`OpenPNM`/`PoreSpy`), tortuosity (`TauFactor`), Stokes permeability, and Euler/Betti topology.
  - Statistical equivalence: Pre-registered Two One-Sided Tests (TOST) with specimen-level bootstrap and mixed-effects modelling (`stats/stats_primary.R`).

## Intended Use & Limitations
- **Intended Use:** Research on porous biomedical scaffolds and 3D laboratory micro-CT super-resolution where downstream physical morphometry and transport equivalence matter more than visual sharpness alone.
- **Out-of-Scope / Limitations:** Not cleared for clinical diagnosis. Super-resolution cannot recover true sub-voxel features below the physical contrast-transfer limit of the LR acquisition; downstream morphometry equivalence must be re-validated for new scanner optics, voxel ratios, or material contrast regimes.

## Data & Weights Availability
Trained model weights (`.pt`/`.pth`), locked test manifests, and raw micro-CT scaffold volumes are held private pending peer-reviewed manuscript submission and will be released with a permanent Zenodo DOI upon publication.
