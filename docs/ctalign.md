# ctalign: HR/LR micro-CT pair alignment

`ctalign` co-registers a high-resolution (HR) micro-CT scan with a lower-resolution (LR) scan of
the same specimen and writes a training- or validation-ready pair on the HR voxel grid. It
replaces `align_pair.py` (v1), which stays in the repository as the reference baseline.

The tool uses open software only: NumPy, SciPy, scikit-image, tifffile and SimpleITK.

## Quick start

```bash
uv run python -m ctalign --hr HR_DIR_OR_TIF --lr LR_DIR_OR_TIF --name sample --out aligned \
    [--hr-voxel 0.9696 --lr-voxel 2.4442]
uv run python prep_pair.py --dir aligned/sample      # unchanged downstream step
```

```python
from ctalign import AlignConfig, align_pair
res = align_pair("hr/", "lr/", "aligned/sample", AlignConfig(refine="rigid"))
res.verdict        # "PASS" | "REVIEW" | "FAIL"
res.reasons        # why, in plain words
res.hr_to_lr       # 4x4 affine: raw HR (z,y,x um) -> raw LR (z,y,x um)
```

Inputs can be a folder of slice TIFFs, a multipage TIFF or a `.npy` file. Volumes are streamed
in 16-slice chunks (memory-mapped where possible) and binned on read, the LR window is cropped
before any full-resolution read, and the work is done in float32. `--max-mem` (default 8G) is
a hard bound: memory is estimated up front, and a watchdog on anonymous RSS exits with status
4 and writes `ALIGN_FAILED` before the machine starts swapping.

Measured on the P2 new batch:
- 20X HR against 4X, 0.4X and 20X-rescan LR scans of up to 2000x2032x1992 voxels;
- peak anonymous RSS 2.5-4.7 GiB per pair (total RSS 5.5-8.9 GB including the memory-mapped
  input pages);
- 3-5 min per pair at nice 19.

The same pairs under v1 reached 45-102 GB and were OOM-killed.

## Method

1. **Voxel sizes.** These come from the CLI, a sidecar JSON (`PixelSize`), TIFF tags (ImageJ,
   OME or resolution) or a `0.9696um` token in the file name, in that order. All the sources
   found are recorded and compared, and a disagreement above 0.5% is reported. There is no
   silent default: if no source is found, the tool stops.
2. **Masks.** The reconstruction cylinder (the constant fill value outside the field of view)
   is detected in both scans and excluded. An optional `--hr-mask` removes holders or glue.
3. **Coarse search, stage A.** Both scans are binned so that the HR spans about 36 voxels. For
   every rotation in the set, the HR is resampled into a rotation-invariant cube, and the
   masked normalised cross-correlation (Padfield 2012) is computed for every translation in
   one FFT pass. That pass includes placements where the HR only partly overlaps the LR (at
   least `--min-overlap` of the template). The score is weighted by the overlap fraction.
   - **Template.** The template is a central cylinder with the HR's full height and 0.6 of
     its inscribed radius. This is the v1 interior-prism idea: many voxels for a sharp peak,
     with some tolerance to rotation sampling.
   - **Rotation sets.**
     - `legacy`: the v1 space of 4 flips x z-rotations, 144 poses. Recommended when the
       mounts are known to be upright.
     - `axial` (API default): all 48 signed axis permutations (flips, mirrors and 90-degree
       reslices) x 10-degree steps about the LR z axis, 432 poses.
     - `full`: super-Fibonacci SO(3) samples (Alexa 2022), with every rotation within
       `--rot-step` of a sample, plus mirror images.
   - **Stage prior.** When both inputs have Zeiss TXM sidecars (`YPosition {first, mean}`,
     `XPosition`, `ZPosition`, as written by `p2/decode_batch.py`), the HR centre is
     constrained to its stage-predicted LR slice ±150 µm. It is also constrained to within
     the stage X/Z offset (+150 µm) of the LR axis. That window is then searched exhaustively
     at the finer stage-B scale, because coarse grids alias periodic lattices: on the cylinder
     4X scan, the true cell scores 0.70 at 29 µm but 0.88 at 15 µm. Turn this off with
     `--no-stage-prior`.
4. **Coarse search, stage B.** The best distinct candidates are re-scored at twice the
   resolution. A pattern search over ±5°, ±2.5° and ±1.25° about all three axes recovers tilt,
   with the translation re-searched in a window. The best score at a different location is
   kept as an ambiguity measure, for example a second sample on the same mount.
5. **Refinement.** SimpleITK multi-resolution rigid registration (shrink 4/2/1, physical
   smoothing, Mattes MI, about 200k random samples per level with a fixed seed). It starts
   from the top `--starts` candidates plus `--restarts` seeded perturbations of the best
   (±3°, ±1.5 LR voxels). The winner has the lowest metric on a common evaluation. The metric
   gradient-image caches are disabled, and images are binned to at most `--max-work-voxels`.
6. **Scale check.** A similarity refinement always runs. Its scale is the voxel-size ratio
   error, so a scale of 1.012 means the stated voxel sizes are about 1.2% inconsistent.
   `--refine similarity` or `--refine affine` applies the refinement only within
   `--max-scale-dev`.
7. **Checks.** Five checks feed the verdict:
   - inverse consistency (a reverse registration composed with the forward one; RMS
     displacement over the HR FOV);
   - agreement across restarts;
   - the v1 peak-sharpness "locked" test;
   - blur-matched NCC and normalised MI;
   - overlap.
8. **Outputs.** The full-resolution outputs are streamed in z-slabs. The HR target is only
   ever flipped losslessly, never interpolated, and the LR is resampled once with the
   composed transform.

## Verdict

`FAIL` is raised when any of these holds:
- overlap is below `--min-overlap`;
- blur-matched NCC is below 0.08;
- nudging the LR improves the fit (not a local optimum);
- `|scale-1|` exceeds `--max-scale-dev`;
- inverse consistency exceeds 3 LR voxels.

A FAIL writes `ALIGN_FAILED` and exits with status 2, so `ctalign ... && prep_pair ...` stops.

`REVIEW` is raised when any of these holds:
- the peak is not locked;
- `|scale-1|` is above 0.5%;
- inverse consistency is between 1 and 3 LR voxels;
- fewer than 2 restarts agree;
- another location scores within 10% of the best.

Inspect `align_qc.png` before using a REVIEW pair. `--strict` exits 3 on REVIEW. `confidence`
(0-1) summarises the same evidence.

## Outputs (`<out>/<name>/`)

| file | content |
|---|---|
| `hr_target.tif` | HR in the matched orientation, normalised to [0, 1] (lossless flips only) |
| `lr_input.tif` | real LR resampled onto the HR grid (the model input) |
| `overlap_mask.tif` | where real LR data backs each voxel |
| `hr_to_lr.tfm` | ITK affine: hr_target physical -> raw LR physical (self-contained) |
| `align_meta.json` | every parameter, voxel-size sources, candidates, restarts, scale, checks, timings, both 4x4 affines, verdict and reasons; the v1 keys are kept |
| `align_qc.png` | axial/coronal/sagittal HR, LR, overlay, checkerboard, residual map, line profiles and metrics |
| `ALIGN_FAILED` | present only on FAIL or a memory-guard abort, listing the reasons |

`--outputs qc` writes everything except the three volumes, and `--outputs none` writes only the
metadata.

## Tests and benchmark

- `tests/test_ctalign_units.py` covers the rotation sets, masked FFT NCC (including partial
  overlap), the scipy-rotate replica used by the v1 reconstruction, and voxel-size resolution.
- `tests/test_ctalign_synthetic.py` runs end to end on phantoms: known poses (v1 space, and
  mirrored, resliced and tilted), partial overlap, the FAIL flag, determinism, full outputs,
  and the v1 transform reconstruction.
- `benchmarks/align_bench.py` builds synthetic cases from real HR scans (PSF, area-averaging,
  contrast change, Poisson and Gaussian noise, decoy samples, phase-contrast fringes, a
  7.4x factor, a 1.5% voxel-size error) and compares v1 and v2. It also re-aligns the five v1
  pairs from raw data against `tests/fixtures/v1_alignments`.

## References

- Padfield D. Masked object registration in the Fourier domain. IEEE TIP 21:2706-2718, 2012.
- Guizar-Sicairos M, Thurman ST, Fienup JR. Efficient subpixel image registration algorithms.
  Opt Lett 33:156-158, 2008.
- Alexa M. Super-Fibonacci spirals: fast, low-discrepancy sampling of SO(3). CVPR 2022.
- Mattes D et al. PET-CT image registration in the chest using free-form deformations.
  IEEE TMI 22:120-128, 2003.
- Studholme C, Hill DLG, Hawkes DJ. An overlap invariant entropy measure of 3D medical image
  alignment. Pattern Recognit 32:71-86, 1999.
- Klein S et al. elastix: a toolbox for intensity-based medical image registration.
  IEEE TMI 29:196-205, 2010.
- Yaniv Z et al. SimpleITK image-analysis notebooks. J Digit Imaging 31:290-303, 2018.
- Christensen GE, Johnson HJ. Consistent image registration. IEEE TMI 20:568-582, 2001.
- Latham S, Varslot T, Sheppard A. Automated registration for augmenting micro-CT 3D images.
  ANZIAM J 50:C534-C548, 2008. This paper used multi-start search and a similarity transform
  to absorb about 3% voxel-size error.
