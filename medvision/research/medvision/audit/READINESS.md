# U-Net overfitting and long-run readiness audit

No training was started. The saved epoch19 model was loaded in eval/inference mode and evaluated on the original three partitions. All original experiment files and checkpoints remained byte-for-byte unchanged.

## Same-checkpoint generalization

| Split | Images | BCE+Dice loss | Dice (0.3) | Dice (0.5) |
|---|---:|---:|---:|---:|
| train | 697 | 0.8663 | 0.5472 | 0.5531 |
| val | 151 | 0.8793 | 0.5421 | 0.5383 |
| test | 152 | 0.9021 | 0.5451 | 0.5481 |

Train minus validation Dice: **+0.0051**. Descriptive image-bootstrap95% interval: [-0.0381, +0.0494]. These are image-level diagnostics, not independent patient-level hypothesis tests or a certificate of no overfitting.

**Observed assessment:** no clear evidence of substantial overfitting in the selected epoch19 checkpoint. The train-validation Dice gap is about 0.51 percentage points, with similar validation and previously measured test Dice. Performance remains moderate and validation fluctuates, so neither convergence nor future improvement is guaranteed. The test is already observed and contributes no new independent confirmation here.

The historic train loss was measured while weights changed through each epoch, whereas validation loss used the end-of-epoch model. The table above uses the SAME frozen checkpoint and preprocessing for every split, making the comparison more informative. The training and validation curves must still be inspected for divergence and instability. Epoch20 has worse validation performance than epoch19; one bad epoch alone does not establish sustained overfitting.

## Readiness decision

- **Model architecture / weights:** usable as the base for a further training experiment. Weight hash verified, all parameters/outputs finite, validation and prior test metrics reproduced, and no gradients created.
- **Exact continuation:** unavailable from this weights-only artifact. The selected model is from epoch19, not the last epoch20. Adam moment estimates and RNG state were not saved. Starting from these weights would be a warm start with a fresh optimizer.
- **100/150-epoch notebook run:** not ready for reliable unattended continuation as currently written. Setting an epoch count starts all trials from scratch and reuses output paths.

Required long-run preparation (not implemented or executed by this audit):

- No early stopping; epoch budget alone controls the training loop.
- No learning-rate scheduler: learning rate stays at0.003 in the selected trial.
- No training-only paired image/mask augmentation or weight decay in the current baseline.
- Only state_dict weights are saved; no Adam state, RNG states, completed epoch or scheduler state for exact resume.
- The runner initializes new model/optimizer instances and does not load the selected checkpoint for warm-start training.
- Notebook training-cell timeout is7200s; full six-trial100/150-epoch runs may exceed it.
- Output paths are reused; the budget-analysis helper requires20 epochs and documentation names20 explicitly.

Treat100/150 as a maximum budget: use validation-only early stopping and a validation-driven learning-rate scheduler, retain the best checkpoint, and record train/validation Dice on the same epoch-end model. Consider consistent training-only image/mask augmentation and validate regularization choices. Save last-resume checkpoints separately from best/inference weights; include optimizer, scheduler, epoch, config and RNG states. Use a new output directory and keep the existing split fixed. Do not repeatedly choose settings based on the previously observed test.

One seed, no patient identifiers, and moderate segmentation performance limit confidence. No present-day test can guarantee that another80/130 epochs will not overfit. See the JSON for measured curves and all checks.

References: [PyTorch checkpoint and optimizer-state guidance](https://docs.pytorch.org/tutorials/beginner/saving_loading_models.html), [ReduceLROnPlateau](https://docs.pytorch.org/docs/stable/generated/torch.optim.lr_scheduler.ReduceLROnPlateau.html).
