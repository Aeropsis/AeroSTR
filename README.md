<div align="center">

<h1>AeroSTR: Geometry-Guided Metric Depth Recovery and Refinement for UAV Imagery</h1>

<p>
  <a href="https://www.grss-ieee.org/publications/jstars/"><img src="https://img.shields.io/badge/IEEE%20JSTARS-Submitted-00629B?style=flat-square" alt="IEEE JSTARS"/></a>
  <img src="https://img.shields.io/badge/PyTorch-Implementation-EE4C2C?style=flat-square&logo=pytorch&logoColor=white" alt="PyTorch"/>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-green?style=flat-square" alt="MIT License"/></a>
</p>

<p>
  <strong>Zhenghui Guo</strong><sup>1</sup>,
  <strong>Wei Sun</strong><sup>1,*</sup>,
  <strong>Ruofei He</strong><sup>2</sup>,
  <strong>Yuanchao Ma</strong><sup>2</sup>
</p>

<p>
  <sup>1</sup> School of Aerospace Science and Technology, Xidian University, Xi'an 710071, China<br/>
  <sup>2</sup> 365th Research Institute, Northwestern Polytechnical University, Xi'an 710072, China<br/>
  <sup>*</sup> Corresponding author: <a href="mailto:wsun@xidian.edu.cn">wsun@xidian.edu.cn</a>
</p>

<br/>

<img src="assets/architecture.png" width="100%" alt="Overview of the two-stage AeroSTR framework"/>

<p><em><strong>Overview of AeroSTR.</strong> (a) Training-free geometric scale calibration and sparse residual propagation produce an initial metric depth map. (b) Prior-guided epipolar matching, a reliability-aware 3-D anchor graph, and bilateral aggregation refine local depth under a zero-mean log-depth residual constraint.</em></p>

</div>

---

## Method Summary

**AeroSTR** recovers metric depth from fixed monocular depth foundation models in posed UAV imagery without external DEMs or inertial sensors:

- **Stage I (`AeroSTR-Geo`, training-free):** Triangulates sparse 3-D feature tracks across a four-frame window, estimates global scale via photometric consistency (or Huber-IRLS for large scale offsets such as Depth Pro), and propagates confidence-weighted residuals to form an initial metric depth map.
- **Stage II (`AeroSTR`, 278,897 parameters):** Performs narrow-band epipolar matching around the Stage-I depth map, updates anchor depths and outlier reliability on a 3-D *k*-NN graph, and propagates corrections via bilateral aggregation while preserving the framewise geometric mean depth.

---

## Visual Highlights

<table>
  <tr>
    <td width="50%" align="center" valign="top">
      <img src="assets/teaser.png" width="100%" alt="Qualitative depth error comparison on unseen UseGeo Block 1"/>
      <br/><sub><strong>Unseen UseGeo Block 1.</strong> Depth error drops sharply from UniDepthV2 to Stage I (AeroSTR-Geo), with further local refinement in Stage II (AeroSTR).</sub>
    </td>
    <td width="50%" align="center" valign="top">
      <img src="assets/transport_graph.png" width="100%" alt="Ray-aligned depth updates and 3-D anchor reliability graph"/>
      <br/><sub><strong>3-D Anchor Graph.</strong> Ray-aligned updates keep target projections fixed while learned reliability scores weight anchor contributions during bilateral aggregation.</sub>
    </td>
  </tr>
</table>

<p align="center">
  <img src="assets/usegeo_3d.png" width="100%" alt="Zero-shot 3-D point cloud reconstruction on UseGeo compared against airborne LiDAR"/>
  <br/><sub><strong>Zero-Shot 3-D Reconstruction on UseGeo.</strong> Compared with Stage I against airborne LiDAR (no additional training on UseGeo), Stage II reduces AbsRel from <code>0.0181</code> to <code>0.0170</code> and improves point cloud F@0.5 m from <code>0.6462</code> to <code>0.6874</code>.</sub>
</p>

<p align="center">
  <img src="assets/midair_geometry.png" width="100%" alt="Local depth and surface normal error comparison on Mid-Air"/>
  <br/><sub><strong>Cross-Domain Geometry on Mid-Air.</strong> Error reductions, surface normal changes, and a horizontal depth profile on an unseen synthetic trajectory (<code>trajectory_0000</code>).</sub>
</p>

<table>
  <tr>
    <td width="52%" align="center" valign="top">
      <img src="assets/uavscenes_flights.png" width="100%" alt="Per-flight AbsRel change across 11 UAVScenes flights"/>
      <br/><sub><strong>UAVScenes (4 Sites, 11 Flights).</strong> Per-flight AbsRel change (AeroSTR minus AeroSTR-Geo) under leave-one-site-out cross-validation.</sub>
    </td>
    <td width="48%" align="center" valign="top">
      <img src="assets/efficiency.png" width="100%" alt="Accuracy versus processing time and runtime breakdown on RTX 4090"/>
      <br/><sub><strong>Efficiency Profile (RTX 4090).</strong> AbsRel vs. median per-frame runtime (marker area = peak VRAM) and stage-by-stage timing breakdown.</sub>
    </td>
  </tr>
</table>

---

## Quick Start

```bash
pip install -r requirements.txt
pytest tests/
```

Set `--root` (or environment variable `AEROSTR_ROOT`) to your local dataset directory following `manifests/splits.json`.

### Repository Layout

```text
AeroSTR/
├── assets/          # Figures displayed in this README
├── src/             # Stage-I/II modules, training, inference, and 3-D evaluation tools
├── tests/           # Unit and invariance tests
├── checkpoints/     # Pre-trained full-UAVScenes Stage-II weights (with SHA256SUMS.txt)
├── manifests/       # Cross-validation splits and evaluation target lists
└── results/         # Verified per-site, per-flight, per-block, ablation, and diagnostic CSVs
```

<details>
<summary><strong>Paper-to-Codebase Variant Mapping &amp; Full Results Archive</strong></summary>

All quantitative tables, bootstrap confidence intervals, ablations, sensitivity sweeps, and multi-threshold 3-D diagnostics are stored as CSV files under [`results/`](results/) (including `B1_Main_UAVScenes/`, `B2_External_3D_Diag/`, `B3_Ablation_8Variants/`, `B4_DepthPro/`, `C1_Supervision/`, `C2_DepthCov/`, `C3_PatchmatchFT/`, and `JSTARS_Extended_Controls/`).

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

Checkpoints in `checkpoints/UAVScenes_full_refit/` are trained on all four UAVScenes sites for zero-shot evaluation on UseGeo, Mid-Air, and TartanAir V2. Four-fold cross-validation splits are defined in `manifests/splits.json`.

</details>

---

## Citation

```bibtex
@article{guo2026aerostr,
  title   = {{AeroSTR}: Geometry-Guided Metric Depth Recovery and Refinement for {UAV} Imagery},
  author  = {Guo, Zhenghui and Sun, Wei and He, Ruofei and Ma, Yuanchao},
  journal = {IEEE Journal of Selected Topics in Applied Earth Observations and Remote Sensing},
  year    = {2026},
  note    = {Submitted}
}
```

## License & Acknowledgments

Original AeroSTR code is released under the [MIT License](LICENSE). Third-party benchmarks (UAVScenes, UseGeo, Mid-Air, TartanAir V2) and pre-trained backbones/baselines (UniDepthV2, Depth Pro, SuperPoint, LightGlue, PTC-Depth, Video Depth Anything, PatchmatchNet) remain governed by their original licenses; DepthCov-Residual adapts components from DepthCov for academic research under its original noncommercial license.
