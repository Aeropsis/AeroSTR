# AeroSTR: Geometry-Guided Metric Depth Recovery and Refinement for UAV Imagery

Official implementation, evaluation scripts, verified benchmark tables, split manifests, and pre-trained Stage-II weights for **AeroSTR** (*IEEE Journal of Selected Topics in Applied Earth Observations and Remote Sensing*, submitted).

**Authors:** Zhenghui Guo¹, Wei Sun¹\*, Ruofei He², Yuanchao Ma²  
¹ School of Aerospace Science and Technology, Xidian University, Xi'an 710071, China  
² 365th Research Institute, Northwestern Polytechnical University, Xi'an 710072, China  
\* Corresponding author: `wsun@xidian.edu.cn`

---

## Overview

**AeroSTR** is a causal two-stage framework that recovers metric scale from frozen monocular depth foundation models and refines local 3-D geometry in posed UAV imagery without external DEMs or inertial sensors:

- **Stage I (`AeroSTR-Geo`, training-free):** Uses causal four-frame posed windows with frozen monocular depth and SuperPoint/LightGlue tracks to triangulate sparse 3-D points $\{X_j^0, q_j^0\}$, estimate global log-scale $\ell_t$ via photometric scale calibration (PSC, truncated-$L_1$ search) or two-step Huber-IRLS anchor alignment (for severely offset priors such as Depth Pro), and diffuse quality-weighted anchor residuals into an initial metric prior $D_t^{\mathrm{geo}}$.
- **Stage II (`AeroSTR`, 278,897 trainable parameters):** Branches independently from the shared triangulated tracks via $8\times 8$ spatial stratification ($\le 512$ anchors) and integrates multi-scale image context, a prior-guided seven-plane log-depth epipolar sweep ($\delta_m \in \{-0.09, -0.06, -0.03, 0, +0.03, +0.06, +0.09\}$), a fixed target-frame 3-D $k=8$ anchor graph with three-round edge-gated message passing and learned outlier reliability, and image-plane bilateral aggregation (up to 8 nearest anchors, no hard radius cutoff). Predictions are modulated by a bounded gate $\alpha_t \in [0.08, 1]$ under a zero-mean log-depth residual constraint:
  $$\widehat{D}_t(p) = D_t^{\mathrm{geo}}(p)\exp(r_t(p)), \qquad \frac{1}{|\Omega_t|}\sum_{p\in\Omega_t} r_t(p) = 0,$$
  preserving frame-wise geometric-mean depth $\mathrm{GM}(\widehat{D}_t) = \mathrm{GM}(D_t^{\mathrm{geo}})$ over the valid support $\Omega_t$. Note that $L_{\max}=0.24$ bounds the pre-centering gated field $L_t(p)$, whereas the exact post-centering bound is $|r_t(p)| \le 2\alpha_t(p)L_{\max} \le 0.48$.

### Key Results Summary (Verified CSVs in `results/`)

| Benchmark | Split / Protocol | Stage I (`AeroSTR-Geo`) | Full `AeroSTR` |
|---|---|---:|---:|
| **UAVScenes** (5,538 frames) | 4-site leave-one-site-out (3-seed) | `0.0508` AbsRel | **`0.0494` AbsRel** (vs. `0.1869` UniDepthV2; $-2.7\%$ vs. Stage I, 95% CI $[-0.00241, -0.00047]$) |
| **UseGeo** (828 frames) | Zero-shot official depth (full refit, 3-seed) | `0.0181` AbsRel | **`0.0171` AbsRel** ($-5.9\%$) |
| **UseGeo 3-D Point Clouds** | Visible-LiDAR-supported, `0.1 m` voxel fusion | `0.6462` F@0.5 m / `0.591` m sym. / `0.441` m pt-to-plane | **`0.6874 ± 0.0027` F@0.5 m** / **`0.546 ± 0.005` m sym.** / **`0.399 ± 0.005` m pt-to-plane** (4-fold CV: `0.6716 ± 0.0297` F@0.5 m) |
| **UseGeo Multi-Threshold** | F@0.2 m / F@0.5 m / F@1.0 m | `0.2955` / `0.6462` / `0.8568` | **`0.3211` / `0.6874` / `0.8785`** |
| **Mid-Air** (713 frames) | Zero-shot 8 trajectories (full refit, 3-seed) | `0.3667` AbsRel / `0.1204` ShapeMAE | **`0.3407` AbsRel** / **`0.1143` ShapeMAE** ($-5.0\%$) |
| **TartanAir V2** (2,912 frames) | Zero-shot 5 environments (full refit, 3-seed) | `0.2528` AbsRel | **`0.2419` AbsRel** ($-4.3\%$) |
| **UseGeo + Depth Pro** | Zero-shot collapsed backbone (retrained, single seed) | — | **`0.0593` AbsRel** (vs. `0.9572` raw) |
| **RTX 4090 Runtime** | `AMvalley03` ($857\times 1024$), rolling cache | `1956.7 ms` | **`2006.7 ms`** end-to-end (`19.0 ms` Stage-II GPU modules, `1.18 GiB` peak VRAM) |

*Note:* On UseGeo, median inter-view 3-D discrepancy between overlapping predicted frames increases from `1.054 m` (Stage I) to `1.161 m` (full model) despite improved accuracy against survey LiDAR. On Mid-Air, surface-normal angular error increases from `35.67°` to `40.49°`. Full breakdowns appear in `results/` and the manuscript.

---

## Repository Structure

```text
AeroSTR/
├── src/
│   ├── aerostr/                       # Core Stage-I/II modules, trainer, evaluator & controls
│   ├── stage1_training_free/          # Standalone Stage-I prior scripts
│   └── tools/                         # Dataset wrappers & 3-D geometry/point-cloud evaluation tools
├── tests/                             # Unit and invariance tests (16 tests: centering, positive depth, transport)
├── checkpoints/
│   ├── UAVScenes_full_refit/          # Full-UAVScenes refit weights (seeds 17, 29, 43)
│   └── SHA256SUMS.txt                 # Checksums for checkpoint files
├── manifests/                         # Four-fold split definitions & dataset target selection configs
├── results/
│   ├── B1_Main_UAVScenes/             # 4-site CV summary, per-flight metrics, paired bootstrap CIs
│   ├── B2_External_3D_Diag/           # UseGeo/Mid-Air/TartanAir V2, E06-E18 diagnostics & runtime
│   ├── B3_Ablation_8Variants/         # AMtown 8-variant ablation archive
│   ├── B4_DepthPro/                   # Depth Pro adaptation tables
│   ├── C1_Supervision/                # Sparse LiDAR supervision sweep
│   ├── C2_DepthCov/                   # DepthCov-Residual baseline tables
│   ├── C3_PatchmatchFT/               # Fine-tuned PatchmatchNet baseline tables
│   ├── JSTARS_Extended_Controls/      # Added continuous streaming, 4-site ablations, sensitivity & 3-D diagnostics
│   │   ├── exp1_temporal_continuous/  # Windowed vs. continuous PTC-Depth & VDA-Metric tables + UseGeo E18
│   │   ├── exp2_multisite_ablation/   # 4-site core ablations, per-site/flight tables & fold E18 summaries
│   │   ├── exp3_sensitivity/          # Loss-weight sensitivity sweep (lambda_cross, lambda_rel)
│   │   ├── diagnostics/               # Multi-threshold E18 scenes (seeds 17/29/43) & JSON diagnostics summary
│   │   └── SHA256SUMS.txt             # SHA-256 verification sums for JSTARS extended tables
│   └── manifest_sha256.csv
├── requirements.txt
└── LICENSE
```

---

## Checkpoints: Full-Refit vs. Four-Fold Cross-Validation

- **`checkpoints/UAVScenes_full_refit/`** stores the three **full-dataset UAVScenes refit** checkpoints (`seed-17`, `seed-29`, `seed-43`, trained for 11 epochs on all 5,538 UAVScenes frames, checksums in `checkpoints/SHA256SUMS.txt`). These weights are used for zero-shot evaluation on **UseGeo**, **Mid-Air**, and **TartanAir V2**.
- **Four-fold leave-one-site-out cross-validation** on UAVScenes follows the splits defined in `manifests/splits.json` (`holdout_AMtown`, `holdout_AMvalley`, `holdout_HKairport`, `holdout_HKisland`) and can be reproduced with `src/aerostr/train_aerostr_v2_4090.py`.

---

## Paper-to-Codebase Variant Name Mapping

Main manuscript tables use descriptive academic labels; the corresponding repository and CSV identifiers are:

| Manuscript Label | Repository / CSV Identifier |
|---|---|
| `AeroSTR (full)` | `AeroSTR-V2.3` (`v2`, seeds `17`, `29`, `43`) |
| `AeroSTR-Geo (Stage I)` | `AeroSTR-Geo (RQ)` |
| `AeroSTR (ungated)` | `AeroSTR-V1` |
| `Uncentered residual (joint)` | `v2-direct` |
| `Without residual gating` | `v2-no-gate` |
| `Matched-anchor refinement` | `Ctrl-V2` (`v2-fixed-anchors-psc`) |
| `UniDepthV2 (pred. K)` | `UniDepthV2-noK` |
| `Ground-truth K` | `True-K` |

---

## Quick Start & 3-D Point-Cloud Evaluation

```bash
pip install -r requirements.txt
pytest tests/
```

Point `--root` (or environment variable `AEROSTR_ROOT`) to a local data folder formatted per `manifests/splits.json`.

To reproduce the **visible-LiDAR-supported 3-D point-cloud evaluation** on UseGeo (`src/tools/aerostr_eval/pointclouds.py`):
- Depths are back-projected in the native survey coordinate reference system (no post-hoc ICP alignment).
- Pixels are sampled on a four-pixel stride grid intersected with visible LiDAR returns (`34.87M` valid sampled correspondences before fusion).
- Points are voxel-fused at `0.1 m` (`24.26M` fused reference points) and evaluated via bidirectional nearest-neighbor distances at tolerances `0.2 m`, `0.5 m` (primary), and `1.0 m` (averaged equally across the three survey blocks).

---

## Third-Party Datasets, Models & Licenses

| Resource | Role | License / Source |
|---|---|---|
| **UAVScenes** | Real UAV LiDAR benchmark (4 sites, 11 flights) | Original provider license |
| **UseGeo** | Real UAV photogrammetric & LiDAR benchmark (3 blocks) | Original provider license |
| **Mid-Air** | Synthetic low-altitude UAV depth & normals | Original provider license |
| **TartanAir V2** | Synthetic multi-environment transfer benchmark | Original provider license |
| **UniDepthV2**, **Depth Pro** | Frozen monocular depth foundation models | Original provider licenses |
| **SuperPoint**, **LightGlue** | Frozen local feature detection and matching | Original provider licenses |
| **PTC-Depth**, **Video Depth Anything Metric**, **PatchmatchNet** | External temporal and MVS baselines | Original provider licenses |
| **DepthCov** | Adapted as `DepthCov-Residual` baseline | Non-commercial academic research license only |

Our original source code is released under the MIT License (`LICENSE`).

---

## Citation

If you find this repository useful, please cite:

```bibtex
@article{guo2026aerostr,
  title   = {{AeroSTR}: Geometry-Guided Metric Depth Recovery and Refinement for {UAV} Imagery},
  author  = {Guo, Zhenghui and Sun, Wei and He, Ruofei and Ma, Yuanchao},
  journal = {IEEE Journal of Selected Topics in Applied Earth Observations and Remote Sensing},
  year    = {2026},
  note    = {Submitted}
}
```
