"""Inference-only audit. Does not import/execute the training module or update weights.

Only selected AST definitions are loaded from the existing source. No optimizers,
backpropagation, W&B calls, downloads, training epochs, or checkpoint writes occur.
"""
import ast
import hashlib
import json
import time
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'outputs'
AUDIT = ROOT / 'audit'

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

@torch.inference_mode()
def evaluate(model, records, folder, threshold, score_fn, criterion):
    metric_parts = {t: {name: [] for name in ['dice', 'iou', 'precision', 'recall']}
                    for t in [threshold, .5]}
    losses = []
    for start in range(0, len(records), 16):
        xs, ys = [], []
        for record in records[start:start+16]:
            candidates = list((folder / 'images').glob(record['id'] + '.*'))
            assert len(candidates) == 1
            image_path = candidates[0]
            with Image.open(image_path) as original, Image.open(folder / 'masks' / image_path.name) as mask:
                rgb = original.convert('RGB')
                assert digest_bytes(rgb.tobytes() + str(rgb.size).encode()) == record['sha256']
                assert rgb.size == mask.size
                x = np.array(rgb.resize((128,128), Image.Resampling.BILINEAR), dtype=np.float32) / 255
                binary = Image.fromarray((np.array(mask.convert('L')) >= 128).astype('uint8') * 255)
                y = (np.array(binary.resize((128,128), Image.Resampling.NEAREST)) >= 128).astype(np.float32)
                assert y.sum() > 0
                xs.append(x.transpose(2,0,1)); ys.append(y[None])
        xx = torch.from_numpy(np.stack(xs)); yy = torch.from_numpy(np.stack(ys))
        logits = model(xx)
        assert logits.shape == yy.shape and torch.isfinite(logits).all()
        probability = logits.sigmoid().numpy()
        losses.append((float(criterion(logits, yy, 'bce_dice')), len(xs)))
        for t, metrics in metric_parts.items():
            for name, values in score_fn(probability, yy.numpy(), t).items():
                metrics[name].extend(values.tolist())
    result = {'n':len(records), 'bce_dice_loss':sum(loss*n for loss,n in losses)/len(records),
              'thresholds':{str(t):{name:float(np.mean(v)) for name,v in metrics.items()}
                            for t,metrics in metric_parts.items()}}
    return result, np.array(metric_parts[threshold]['dice'])

def digest_bytes(data):
    return hashlib.sha256(data).hexdigest()

def main():
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    protected = [*list((ROOT/'checkpoints').glob('*.pt')), *[p for p in OUT.iterdir() if p.is_file()],
                 ROOT/'MedVision_Segmentation_Executed.ipynb']
    before = {str(p.relative_to(ROOT)):digest(p) for p in protected}
    recommendation = json.loads((OUT/'recommended_model.json').read_text())
    assert recommendation['algorithm'] == 'U-Net'
    checkpoint = ROOT/'checkpoints'/recommendation['checkpoint']
    assert digest(checkpoint) == recommendation['sha256']
    tree = ast.parse((ROOT/'experiment_cells.py').read_text(encoding='utf-8'))
    allowed = {'Block','UNet','scores','loss_fn'}
    definitions = [node for node in tree.body if isinstance(node,(ast.ClassDef,ast.FunctionDef)) and node.name in allowed]
    assert {node.name for node in definitions} == allowed
    namespace = {'torch':torch,'nn':nn,'F':F,'np':np}
    exec(compile(ast.Module(body=definitions,type_ignores=[]),'<audited-model-definitions>','exec'),namespace)
    model = namespace['UNet']()
    state = torch.load(checkpoint, map_location='cpu', weights_only=True)
    model.load_state_dict(state, strict=True); model.eval()
    assert all(torch.isfinite(p).all() for p in model.parameters())
    assert all(p.requires_grad for p in model.parameters())
    assert sum(p.numel() for p in model.parameters()) == recommendation['measured_results']['parameters']
    assert not model.training
    manifest = json.loads((OUT/'split_manifest.json').read_text())
    records = {r['id']:r for r in manifest['records']}
    owner = {i:split for split,ids in manifest['ids'].items() for i in ids}
    assert len(owner) == sum(len(ids) for ids in manifest['ids'].values()) == len(records)
    assert all(owner[a] == owner[b] for a,b in manifest['near_pairs'])
    hash_sets = {s:{records[i]['sha256'] for i in ids} for s,ids in manifest['ids'].items()}
    assert all(not hash_sets[a] & hash_sets[b] for a,b in [('train','val'),('train','test'),('val','test')])
    datasets, dice = {}, {}
    started = time.perf_counter()
    for split, ids in manifest['ids'].items():
        datasets[split], dice[split] = evaluate(model, [records[i] for i in ids], ROOT/'data/Kvasir-SEG',
                                              recommendation['mask_threshold'], namespace['scores'], namespace['loss_fn'])
        print(split, json.dumps(datasets[split]), flush=True)
    assert all(p.grad is None for p in model.parameters())
    threshold = str(recommendation['mask_threshold'])
    assert abs(datasets['val']['thresholds'][threshold]['dice'] - recommendation['training']['val_dice']) < 1e-6
    assert abs(datasets['test']['thresholds'][threshold]['dice'] - recommendation['measured_results']['dice']) < 1e-6
    rng = np.random.default_rng(2026)
    gap = dice['train'].mean() - dice['val'].mean()
    resampled_gaps = [rng.choice(dice['train'],len(dice['train'])).mean() - rng.choice(dice['val'],len(dice['val'])).mean() for _ in range(2000)]
    ci = np.quantile(resampled_gaps,[.025,.975]).tolist()
    history = [r for r in json.loads((OUT/'history.json').read_text()) if r['algorithm']=='U-Net' and r['trial']==1]
    curve_stats = {'early_epochs_6_to_10_mean_train_loss':float(np.mean([r['train_loss'] for r in history[5:10]])),
                   'early_epochs_6_to_10_mean_val_loss':float(np.mean([r['val_loss'] for r in history[5:10]])),
                   'late_epochs_16_to_20_mean_train_loss':float(np.mean([r['train_loss'] for r in history[15:20]])),
                   'late_epochs_16_to_20_mean_val_loss':float(np.mean([r['val_loss'] for r in history[15:20]])),
                   'epoch19':history[18], 'epoch20':history[19]}
    source = (ROOT/'experiment_cells.py').read_text(encoding='utf-8')
    builder = (ROOT/'build_notebook.py').read_text(encoding='utf-8')
    missing = ['No early stopping; epoch budget alone controls the training loop.',
               'No learning-rate scheduler: learning rate stays at0.003 in the selected trial.',
               'No training-only paired image/mask augmentation or weight decay in the current baseline.',
               'Only state_dict weights are saved; no Adam state, RNG states, completed epoch or scheduler state for exact resume.',
               'The runner initializes new model/optimizer instances and does not load the selected checkpoint for warm-start training.',
               'Notebook training-cell timeout is7200s; full six-trial100/150-epoch runs may exceed it.',
               'Output paths are reused; the budget-analysis helper requires20 epochs and documentation names20 explicitly.']
    assert 'opt=torch.optim.Adam(model.parameters(),lr=cfg[\'lr\'])' in source
    assert 'torch.save(best_state,path)' in source and 'timeout=7200' in builder
    assert 'optimizer_state_dict' not in state
    assert isinstance(state,dict) and all(isinstance(v,torch.Tensor) for v in state.values())
    after = {str(p.relative_to(ROOT)):digest(p) for p in protected}
    assert before == after, 'An original experiment artifact changed during the audit'
    audit = {'audit_type':'Inference only; no training, optimizer steps or new W&B runs',
             'checkpoint':str(checkpoint.relative_to(ROOT)),'checkpoint_sha256':digest(checkpoint),
             'checkpoint_epoch':recommendation['training']['best_epoch'],'parameters':sum(p.numel() for p in model.parameters()),
             'evaluations':datasets,'train_minus_val_dice':float(gap),'exploratory_image_bootstrap_gap_ci95':ci,
             'curve_statistics':curve_stats, 'split_checks':{'ids_disjoint':True,'image_hashes_disjoint':True,'near_duplicate_pairs_same_split':True,'patient_independence':'not established; IDs unavailable'},
             'inference_seconds':time.perf_counter()-started,'original_experiment_files_unchanged':before==after,
             'resume_checkpoint':'Weights only. Suitable for a warm start with a NEW optimizer; not an exact resume of epoch20.',
             'architecture_readiness':'Loadable, finite, trainable122113-parameter U-Net; structurally suitable for further experiments.',
             'observed_overfitting_assessment':'No clear evidence of substantial overfitting at the selected checkpoint: very small observed train-validation Dice gap and close validation/test Dice. This does not prove absence of overfitting.',
             'long_run_readiness':'Current notebook is not ready for reliable unattended100/150-epoch continuation without the listed safeguards.',
             'long_run_gaps':missing,
             'limits':['No audit can prove absence of overfitting or predict behavior after100/150 epochs.',
                       'Train/validation gap and bootstrap are descriptive; the model was fitted on train and selected on validation.',
                       'The same test was previously observed; this is a reproducibility check, not new independent evidence.']}
    AUDIT.mkdir(exist_ok=True)
    (AUDIT/'overfitting_audit.json').write_text(json.dumps(audit,indent=2))
    fig,axs=plt.subplots(1,3,figsize=(14,4))
    epochs=[r['epoch'] for r in history]
    axs[0].plot(epochs,[r['train_loss'] for r in history],label='Train (online epoch average)')
    axs[0].plot(epochs,[r['val_loss'] for r in history],label='Validation (end of epoch)')
    axs[0].axvline(19,color='grey',ls=':'); axs[0].set_title('Existing learning curves'); axs[0].legend(fontsize=7)
    axs[1].plot(epochs,[r['val_dice'] for r in history]); axs[1].set_title('Existing validation Dice at threshold0.5'); axs[1].set_xlabel('Epoch')
    names=list(datasets)
    axs[2].bar(names,[datasets[s]['thresholds'][threshold]['dice'] for s in names]); axs[2].set_ylim(0,1); axs[2].set_title('Same epoch19 checkpoint / threshold0.3')
    fig.tight_layout(); fig.savefig(AUDIT/'generalization_audit.png',dpi=160); plt.close(fig)
    table='| Split | Images | BCE+Dice loss | Dice (0.3) | Dice (0.5) |\n|---|---:|---:|---:|---:|\n'
    for split,v in datasets.items():
        table += f"| {split} | {v['n']} | {v['bce_dice_loss']:.4f} | {v['thresholds'][threshold]['dice']:.4f} | {v['thresholds']['0.5']['dice']:.4f} |\n"
    report=f'''# U-Net overfitting and long-run readiness audit

No training was started. The saved epoch19 model was loaded in eval/inference mode and evaluated on the original three partitions. All original experiment files and checkpoints remained byte-for-byte unchanged.

## Same-checkpoint generalization

{table}
Train minus validation Dice: **{gap:+.4f}**. Descriptive image-bootstrap95% interval: [{ci[0]:+.4f}, {ci[1]:+.4f}]. These are image-level diagnostics, not independent patient-level hypothesis tests or a certificate of no overfitting.

**Observed assessment:** no clear evidence of substantial overfitting in the selected epoch19 checkpoint. The train-validation Dice gap is about {gap*100:.2f} percentage points, with similar validation and previously measured test Dice. Performance remains moderate and validation fluctuates, so neither convergence nor future improvement is guaranteed. The test is already observed and contributes no new independent confirmation here.

The historic train loss was measured while weights changed through each epoch, whereas validation loss used the end-of-epoch model. The table above uses the SAME frozen checkpoint and preprocessing for every split, making the comparison more informative. The training and validation curves must still be inspected for divergence and instability. Epoch20 has worse validation performance than epoch19; one bad epoch alone does not establish sustained overfitting.

## Readiness decision

- **Model architecture / weights:** usable as the base for a further training experiment. Weight hash verified, all parameters/outputs finite, validation and prior test metrics reproduced, and no gradients created.
- **Exact continuation:** unavailable from this weights-only artifact. The selected model is from epoch19, not the last epoch20. Adam moment estimates and RNG state were not saved. Starting from these weights would be a warm start with a fresh optimizer.
- **100/150-epoch notebook run:** not ready for reliable unattended continuation as currently written. Setting an epoch count starts all trials from scratch and reuses output paths.

Required long-run preparation (not implemented or executed by this audit):

'''+ '\n'.join('- '+v for v in missing)+'''

Treat100/150 as a maximum budget: use validation-only early stopping and a validation-driven learning-rate scheduler, retain the best checkpoint, and record train/validation Dice on the same epoch-end model. Consider consistent training-only image/mask augmentation and validate regularization choices. Save last-resume checkpoints separately from best/inference weights; include optimizer, scheduler, epoch, config and RNG states. Use a new output directory and keep the existing split fixed. Do not repeatedly choose settings based on the previously observed test.

One seed, no patient identifiers, and moderate segmentation performance limit confidence. No present-day test can guarantee that another80/130 epochs will not overfit. See the JSON for measured curves and all checks.

References: [PyTorch checkpoint and optimizer-state guidance](https://docs.pytorch.org/tutorials/beginner/saving_loading_models.html), [ReduceLROnPlateau](https://docs.pytorch.org/docs/stable/generated/torch.optim.lr_scheduler.ReduceLROnPlateau.html).
'''
    (AUDIT/'READINESS.md').write_text(report,encoding='utf-8')
    print(json.dumps({'train_minus_val_dice':gap,'gap_ci95':ci,'original_files_unchanged':before==after,'audit_directory':str(AUDIT)},indent=2))

if __name__=='__main__':
    main()
