# Temporal PhysIR-Splat

## Method Overview

Temporal PhysIR-Splat extends PhysIR-Splat to continuous-time thermal-field reconstruction. Geometry, material assignments, material-shared effective in-band emissivity, effective IR optical thickness, and the environmental thermal field remain time-invariant within a sequence; only Gaussian temperatures evolve. Each temperature follows equivalent first-order thermal dynamics with a Gaussian-specific time constant and a low-rank harmonic equilibrium-temperature offset. Shared temporal modes and Gaussian-specific weights couple the thermal evolution across Gaussians, while a closed-form solution supports evaluation at arbitrary timestamps without numerical ODE integration.

The same environmental temperature governs thermal relaxation and the isotropic component of ambient reflection. Time-varying temperatures enter the original PhysIR-Splat renderer through Planck-based self-emission, combined with ambient reflection, atmospheric transmittance, infrared opacity and visibility compositing, and a monotonic radiometric response. The model is fitted to training observations and evaluated at future timestamps without test-time optimization.

## CFE-20 Evaluation Protocol

We evaluate future thermal-image synthesis given scene geometry and target cameras on ten RHD scenes introduced by ETGS (Wang et al., 2026), using **Chronological Future Extrapolation (CFE-20, also denoted E20)**. For each scene, retain only frames with both a thermal image and a released COLMAP pose. Parse image filenames as `HHMMSSmmm` timestamps and sort chronologically. For `N` valid frames, set `n = floor(0.8N)`: frames `0, ..., n-1` form the training set and frames `n, ..., N-1` form the test set. The split is based on frame count, with no random shuffling or temporal subsampling.

| RHD scene | Training images | Test images |
|---|---:|---:|
| cooling_bench | 176 | 44 |
| cooling_checkboard | 174 | 44 |
| cooling_dumbbels | 168 | 42 |
| cooling_ebike | 252 | 63 |
| heat_transfer | 200 | 50 |
| heating_workpieces | 179 | 45 |
| warming_bottles | 167 | 42 |
| warming_cups | 179 | 45 |
| warming_peaches | 203 | 51 |
| warming_workpieces | 190 | 48 |
| **Total** | **1,888** | **474** |

All methods use **512 × 410** images and share the split, released COLMAP camera intrinsics and poses, initial point clouds, fixed temperature encoding, and ambient-temperature metadata. Geometry and target cameras are provided as inputs. The image `cooling_bench/160634031.png` is excluded because it has no released COLMAP pose.

Time is measured in seconds from the first valid frame, preserving the recorded sampling intervals. Where normalized time is required, use `u_i = (t_i - t_0) / (t_(n-1) - t_0)`. Future test timestamps consequently exceed 1; do not clamp them or normalize by the full sequence duration.

## Training and test rendering

From the repository root, build the CUDA extensions with Python 3.7 and the CUDA 11.7 toolkit.

```bash
python -m pip install -r requirements.txt
python setup.py build_ext --inplace
```

Set the data path to the RHD directory containing `<scene>/thermal/`. Train each scene and evaluate its held-out future frames under CFE-20.

```bash
python train.py --data /path/to/RHD --output output
```

Render and score the test frames again from the saved scene checkpoints.

```bash
python train.py --data /path/to/RHD --output output --evaluate-only
```

Test images are written to `output/<scene>/renders/` and scene-averaged results to `output/summary.json`.

## Acknowledgements

This work builds on 3D Gaussian Splatting infrastructure and is inspired by recent thermal 3DGS work. We thank the authors of:

```bibtex
@article{wang2026etgs,
  title={ETGS: Explicit Thermodynamics Gaussian Splatting for Dynamic Thermal Reconstruction},
  author={Wang, Zhongwen and Ling, Han and Zhang, Weihao and Sun, Yinghui and Sun, Quansen},
  journal={International Conference on Learning Representations},
  year={2026}
}

@inproceedings{luthermalgaussian,
  title={ThermalGaussian: Thermal 3D Gaussian Splatting},
  author={Lu, Rongfeng and Chen, Hangyu and Zhu, Zunjie and Qin, Yuhang and Lu, Ming and Yan, Chenggang and others},
  booktitle={International Conference on Learning Representations},
  year={2025}
}

@inproceedings{chen2024thermal3d,
  title={Thermal3D-GS: Physics-Induced 3D Gaussians for Thermal Infrared Novel-View Synthesis},
  author={Chen, Qian and Shu, Shihao and Bai, Xiangzhi},
  booktitle={European Conference on Computer Vision},
  pages={253--269},
  year={2024}
}

@article{chen2026thermal3dpami,
  title={Thermal3D-GS: Physics-Induced 3D Gaussians for Thermal Infrared Novel-View Synthesis With a Large-Scale Dataset},
  author={Chen, Qian and Shu, Shihao and Sun, Heng and Chen, Junzhang and Bai, Xiangzhi},
  journal={IEEE Transactions on Pattern Analysis and Machine Intelligence},
  volume={48},
  number={6},
  pages={6962--6979},
  year={2026},
  doi={10.1109/TPAMI.2026.3663966}
}

@inproceedings{nam2025veta,
  title={Veta-GS: View-Dependent Deformable 3D Gaussian Splatting for Thermal Infrared Novel-View Synthesis},
  author={Nam, Myeongseok and Park, Wongi and Kim, Minsol and Hur, Hyejin and Lee, Soomok},
  booktitle={IEEE International Conference on Image Processing},
  pages={965--970},
  year={2025}
}

@article{kerbl2023gaussians,
  title={3D Gaussian Splatting for Real-Time Radiance Field Rendering},
  author={Kerbl, Bernhard and Kopanas, Georgios and Leimkuehler, Thomas and Drettakis, George},
  journal={ACM Transactions on Graphics},
  volume={42},
  number={4},
  year={2023}
}
```


