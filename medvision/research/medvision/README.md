# MedVision Smart: executed segmentation study

> **Wrong subject — not a MedRestore deliverable.** The user explicitly confirmed subject3.6 **MedRestore Smart**, image denoising on **MedMNIST with DnCNN and U-Net**, assessed using **PSNR/SSIM/MSE**. This directory instead contains Kvasir-SEG segmentation work for subject3.7. Its trained weights, Dice/IoU values, notebook and article do not establish any MedRestore denoising performance. Retained files record the earlier scope error and must not be relabelled as restoration results. The correct existing specifications are in [../../medvision/README.md](../../medvision/README.md), despite that directory's current name.

**16 November 2026:** A separate [continued-training campaign](CONTINUED_TRAINING.md) now resumes the selected U-Net and runs three matched seeds for each of U-Net/U-Net++. The campaign is COMPLETED (status in `runs/robustness_20261116/status.json`); the scientific article now reports it in section 7, and its previous version is preserved in `revision/archive_before_seed_campaign/`. The executed notebook remains a historical snapshot of the 20-epoch CPU study.

The experiments below address subject3.7 **MedVision Smart**, binary biomedical segmentation with U-Net and U-Net++. This was a mistaken scope choice. The active user request is subject3.6 MedRestore denoising; the historical details below describe only the work that was actually performed, not compliance with the requested project.

## Deliverables

- `MedVision_Segmentation_Executed.ipynb`: visible code, French explanation, real execution outputs and plots.
- `outputs/comparison.csv`: four-algorithm comparison and measured timings.
- `outputs/learning_curves.png`, `comparison.png`, `error_analysis.png`, `error_maps.png`: learning curves and same-image output/error comparison.
- `report/MedVision_Comparative_Report.pdf`: four-page analysis and validation-based model choice.
- `report/MedVision_Article_Scientifique.pdf`: fourteen-page revised French scientific manuscript, with all six trial curves, per-model Dice/IoU intervals, explicit size imbalance, new CPU timing distributions, final-checkpoint overlays/contours, size strata, validation-only input-resolution sensitivity and (section 7) the three-seed U-Net/U-Net++ replication campaign. The matched CPU study, GPU refinement, inference-only analyses and replication campaign remain distinct.
- `report/MedVision_Article_Scientifique.md`: editable text of the manuscript. `make_scientific_article.py` regenerates its PDF from the measured outputs and the report figures without training.
- `checkpoints/`: locally trained PyTorch state dictionaries, excluded from Git.
- `outputs/model_manifests.json`: checkpoint hashes, preprocessing, selected thresholds and provenance.
- `report/REPONSE_AUX_REMARQUES.md`: point-by-point response to the 15 reviewer comments, distinguishing completed analyses from proposed training experiments.
- `revision/`: measured revision JSONs, 50 raw latency samples per model, final predictions and updated figures. `revision/archive_before_review/` preserves the previous manuscript.

## Reproduce the reviewer revision without training

With the existing dataset/checkpoints and environment available (revision dependencies are pinned in `requirements-review.txt`):

```powershell
.venv-seg/Scripts/python research/medvision/analyze_reviewer_revision.py
.venv-seg/Scripts/python research/medvision/analyze_replication_campaign.py
.venv-seg/Scripts/python research/medvision/make_scientific_article.py
.venv-seg/Scripts/python research/medvision/verify_reviewer_revision.py
```

The analysis runs inference only, checks checkpoint hashes and leaves all weights and the frozen split unchanged. SciPy provides erosion and Euclidean distance transforms for the explicitly defined 2-pixel boundary score. Latencies vary between executions. The 128/256/352 sensitivity analysis uses the same 128-trained weights on validation, and reports a common original mask grid; it is not training at multiple resolutions. Factorial lr/loss ablation, controlled GPU-refinement ablations and repeated training seeds remain unexecuted; see the response and the manuscript's final experimental plan. The four-page short report and the original CPU notebook are retained as historical deliverables.

## Four algorithms and shared protocol

Spatial foreground prior (simple non-neural baseline), TinyFCN, U-Net compact, U-Net++ compact. The two required architectures use three encoder downsampling stages, width8 and no pretrained weights. U-Net++ has nested dense skip connections, no deep supervision. The prior is a segmentation comparator, not a replacement for either required neural model.

Only the assignment-listed Kvasir-SEG dataset is used. Its official archive is downloaded from https://datasets.simula.no/downloads/kvasir-seg.zip and its source SHA256 recorded. Decode/mask checks, exact/perceptual duplicate grouping, frozen train/validation/test split, RGB128 normalization and binary masks are common. Public data lacks patient IDs: patient-level separation cannot be established; the notebook/report disclose this limitation.

Twenty epochs per candidate, two coupled lr/loss candidates, validation threshold tuning and fixed seed2026. Six neural trials are trained from scratch, not resumed from the five-epoch weights. The original five-epoch experiment, including all six checkpoints, is preserved locally in `archives/epochs05/MedVision_epochs05_complete.zip`. The train/validation/test split is unchanged. This is a real CPU experiment, not a claim of convergence or clinical performance. Selection uses validation Dice. The test was already observed in the earlier experiment: the new scores are follow-up comparisons, not an untouched confirmatory evaluation. Final metrics are macro Dice/IoU/precision/recall plus image-bootstrap intervals and paired differences. mAP for instances and classification scores are not appropriate headline metrics here.

## Reproduce

For GPU setup and the separate, unexecuted CUDA notebook, see [GPU_SETUP.md](GPU_SETUP.md). Keep the original CPU reproduction explicit with MEDVISION_DEVICE=cpu as below.

Use Python3.12 and install `requirements.txt` in an isolated environment; install torch from the official CPU wheel index when appropriate. Delivered environment inherits existing CPU torch2.6.0; exact installed package versions are captured in outputs/environment-freeze.txt. GPU execution is optional and will change timing and possibly numerical results.

```powershell
python -m venv .venv
.venv/Scripts/python -m pip install -r research/medvision/requirements.txt
# In your own terminal, provision WANDB_API_KEY securely, or choose offline:
$env:WANDB_MODE = 'offline'
$env:MEDVISION_DEVICE = 'cpu'
$env:MEDVISION_EPOCHS = '20'
.venv/Scripts/python research/medvision/download_data.py
.venv/Scripts/python research/medvision/build_notebook.py
.venv/Scripts/python research/medvision/analyze_training_budget.py
.venv/Scripts/python research/medvision/make_report.py
.venv/Scripts/python research/medvision/verify_deliverables.py
.venv/Scripts/python research/medvision/package_deliverables.py
```

Alternatively open the notebook in Jupyter with that environment and Run All. Keep download_data.py next to it. The build script creates a project-local kernel specification; it does not install a global kernel. All notebook cells are executable and training outputs remain embedded in the delivered notebook.

## W&B and credentials

### Selected U-Net GPU refinement

`train_unet_gpu.py` starts only U-Net from the saved epoch19 weights with a fresh Adam optimizer. The separate run uses up to100 additional GPU epochs, paired train-only flips/90-degree rotations, weight decay1e-5, initial lr3e-4, validation-based LR reduction and early stopping after15 epochs without improvement of at least0.001. Threshold remains0.3; train/validation Dice are both measured with the epoch-end model. The previously observed test is evaluated only after the best checkpoint is fixed.

Outputs are in `runs/unet_gpu_warmstart100/`: `status.json`, `history.json`, `best_weights.pt`, `last_resume.pt`, final `result.json` and learning curves. The last checkpoint contains model/optimizer/scheduler/config/RNG state. The original CPU results and weights are preserved. New refinement settings make this a new experiment rather than a reproduction of the earlier20-epoch protocol.

Do not start a second copy while status is RUNNING. If interrupted, resume with `.venv-seg/Scripts/python research/medvision/train_unet_gpu.py --max-epochs 100 --resume`. This resumes the new GPU run; it cannot reconstruct optimizer state missing from the old CPU checkpoint.

Project name `medvision-smart-segmentation`. Authentication comes from environment `WANDB_API_KEY`; it is never written into the notebook/config/source. Only scalar metrics and hyperparameters are uploaded, no dataset images/masks or model files. Online failures fall back to offline logging; actual modes/URLs are in outputs/wandb_status.json. Offline runs can be uploaded later with `wandb sync <offline-run-directory>` after secure login. Do not commit W&B runtime directories or credentials. Since the key was shared in chat, replace it after this run and use a private environment variable for future work.

Twenty-epoch runs use W&B group `epochs20-seed2026` and names prefixed `epochs20-`. Final selection and test status are recorded in the executed notebook. A single seed, limited resolution, and missing patient IDs mean that even twenty epochs cannot conclusively determine the universally best model. The retained checkpoint can occur before epoch20 when validation has stopped improving.

The measured20-epoch recommendation is **U-Net**: BCE+Dice, Adam learning rate0.003, best checkpoint epoch19, threshold0.3. Validation Dice0.5421; follow-up test Dice0.5451 and IoU0.4051, versus U-Net++ Dice0.4796. The paired image-bootstrap Dice difference versus U-Net++ is +0.0655 (95% interval +0.0462 to +0.0851). This supports U-Net for this measured prototype setting. See outputs/recommended_model.json for the exact weight hash and preprocessing.

`outputs/epochs05_vs_epochs20.csv` and its PNG compare the two budgets. `training_budget_analysis.json` verifies all six trials completed20 epochs and checks that their first five epochs reproduce the archived run. `paired_differences.json` reports paired image-bootstrap Dice differences without changing the validation-based selection. The portable five-epoch baseline metadata is included in outputs; the full archive stays local.

Source terms require research/education use and citation: Jha et al., Kvasir-SEG, MMM2020, https://arxiv.org/abs/1911.07069 and https://datasets.simula.no/kvasir-seg/. No clinical validation is claimed. Existing application OpenAPI operations are not implemented by this experiment.
