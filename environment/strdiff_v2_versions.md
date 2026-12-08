# Actual `strdiff_v2` server environment at capture (2026-12-03)

| Component | Version recorded on Ours server |
|---|---|
| Python | 3.9.25 (main, Nov  3 2025, 22:33:05)  |
| PyTorch | 2.7.1+cu118 |
| TorchVision | 0.22.1+cu118 |
| CUDA built into PyTorch | 11.8 |
| cuDNN | 90100 |
| GPU | NVIDIA GeForce RTX 4090 |
| OpenCV | 4.13.0.92 |
| Transformers | 4.57.6 |
| NumPy | 2.0.2 |
| Pillow | 11.3.0 |

These versions describe a working server environment, **not proof of reproducibility in a freshly created environment**.
The original StrDiffusion upstream `requirements.txt` pins older PyTorch and NumPy versions; it is **not** the environment measured here. See [`requirements.txt`](../requirements.txt) for selected packages in the captured runtime. PyTorch CUDA wheels may require a matching installation index; see PyTorch's installation instructions.

The recorded server also used `OMP_NUM_THREADS=4`, `MKL_NUM_THREADS=4`, `OPENBLAS_NUM_THREADS=1`.
Other Conda and system packages may be needed for fused CUDA extension compilation, depending on platform.
