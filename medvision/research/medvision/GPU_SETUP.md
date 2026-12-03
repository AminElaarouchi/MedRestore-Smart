# GPU setup for MedVision

**Current status: verified and enabled.** PyTorch2.6.0+cu124 is installed in the project environment. CUDA12.4 successfully ran synthetic batch16 forward/backward checks on the RTX2060 for TinyFCN, U-Net and U-Net++. The GPU kernel is registered. Zero training epochs and zero optimizer steps were started, and historical artifacts remained unchanged. See gpu_setup/verification.json.

The official wheel SHA256 was verified before installation. The earlier disk-space block has been resolved; no standalone CUDA Toolkit or driver replacement was needed.

Detected hardware: NVIDIA GeForce RTX2060,6144MiB VRAM, driver566.03 (Windows). The original study used torch2.6.0+cpu. The GPU environment uses torch2.6.0+cu124, the same PyTorch release with CUDA12.4 runtime. No system driver or standalone CUDA Toolkit installation is needed for this wheel-based setup.

## Environment and Jupyter kernel

Project interpreter: `.venv-seg/Scripts/python.exe` at the repository root.

Select **Python (MedVision GPU - RTX 2060)** / kernel `medvision-gpu` when opening `MedVision_GPU_Ready.ipynb`. This separate notebook starts with no executed cells and no GPU training results. Do not Run All until training is actually wanted. The original `MedVision_Segmentation_Executed.ipynb` remains the historical CPU result.

If recreating the environment on Windows x64/Python3.12:

```powershell
python -m venv .venv-seg
.venv-seg/Scripts/python -m pip install -r research/medvision/requirements-cuda.txt
.venv-seg/Scripts/python -m ipykernel install --user --name medvision-gpu --display-name 'Python (MedVision GPU - RTX 2060)'
.venv-seg/Scripts/python research/medvision/verify_gpu.py
```

`requirements-cuda.txt` pins the official Windows CUDA wheel and its published SHA256. CPU fallback for other machines is explicit: set `MEDVISION_DEVICE=cpu` and install the ordinary requirements. No silent CPU fallback occurs when CUDA is requested.

## Runtime configuration

`gpu_runtime.json` defaults to cuda:0, batch16, and best-effort deterministic CUDA algorithms. Overrides: `MEDVISION_DEVICE=cpu|cuda|auto`, `MEDVISION_CUDA_INDEX=0`, `MEDVISION_BATCH_SIZE=8` (if less memory is needed), `MEDVISION_DETERMINISM=strict|warn_only`. The recorded runtime includes GPU name/VRAM/capability, PyTorch and CUDA versions, determinism policy and TF32 setting.

Seeds, deterministic cuDNN and disabled TF32 are configured. CUDA backward for bilinear interpolation is not guaranteed bitwise deterministic; the default keeps PyTorch warnings visible. Strict mode may correctly refuse such operations. Architecture and interpolation are preserved. CPU and GPU experiment scores must be identified separately; the original CPU-prefix exact-equality assertion is not a valid GPU reproducibility gate.

The GPU notebook defaults to `runs/gpu-epochs20/{outputs,checkpoints}` and checks the canonical image split. Set a unique `MEDVISION_RUN_NAME` for another experiment. W&B configuration records the actual runtime. No key is placed in this notebook or configuration; provision it in the environment when training is eventually authorized.

New W&B GPU trials have group `epochs20-seed2026-cuda` and names prefixed `epochs20-cuda-`, distinguishing them from historical CPU runs. No GPU training runs are created by the setup or smoke test.

## What the smoke test does

`verify_gpu.py` runs one synthetic batch16 through TinyFCN, U-Net and U-Net++, checks their CUDA backward paths and finite gradients, and compares CPU/CUDA frozen-checkpoint inference within float32 tolerance. It performs **zero optimizer updates and zero training epochs**. It verifies the historical checkpoints/notebook/results remain unchanged and writes `gpu_setup/verification.json`.

This GPU setup does not implement the separate long-training safeguards identified in `audit/READINESS.md`: optimizer/RNG resume state, validation-based early stopping, scheduler, timeout and single-model continuation still need preparation before a reliable100/150-epoch continuation. Changing an epoch count in the notebook starts trials from scratch.

## Publisher references

- PyTorch2.6 CPU/CUDA installation options: https://pytorch.org/get-started/previous-versions/
- PyTorch2.6 determinism limitations: https://docs.pytorch.org/docs/2.6/generated/torch.use_deterministic_algorithms.html
- NVIDIA driver/runtime compatibility: https://docs.nvidia.com/deploy/cuda-compatibility/minor-version-compatibility.html
