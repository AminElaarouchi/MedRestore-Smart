"""Inference-only reviewer analyses. No optimizer, training, tuning or network calls."""
import ast
import csv
import hashlib
import io
import json
import os
import platform
import time
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from scipy import ndimage
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'outputs'
REV = ROOT / 'revision'
REV.mkdir(exist_ok=True)
RUN = ROOT / 'runs/unet_gpu_warmstart100'


def read(p):
    return json.loads(p.read_text(encoding='utf-8'))


def write(name, value):
    (REV / name).write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf-8')


def summary(a):
    a = np.asarray(a, dtype=float)
    return {k: float(v) for k, v in dict(n=len(a), mean=a.mean(), std=a.std(ddof=1),
            min=a.min(), median=np.median(a), max=a.max(), p05=np.quantile(a, .05), p95=np.quantile(a, .95)).items()}


def bootstrap(a):
    a = np.asarray(a, dtype=float)
    rng = np.random.default_rng(2026)
    boot = a[rng.integers(0, len(a), size=(1000, len(a)))].mean(axis=1)
    return {'mean': float(a.mean()), 'sd_images': float(a.std(ddof=1)),
            'ci95_low': float(np.quantile(boot, .025)), 'ci95_high': float(np.quantile(boot, .975)), 'n': len(a)}


def data(identity, size=128):
    path = paths[identity]
    with Image.open(path) as im, Image.open(ROOT / 'data/Kvasir-SEG/masks' / path.name) as mask:
        rgb = im.convert('RGB')
        xx = np.array(rgb.resize((size, size), Image.Resampling.BILINEAR), dtype=np.float32).transpose(2, 0, 1) / 255
        native = np.array(mask.convert('L')) >= 128
        yy = np.array(Image.fromarray(native.astype('uint8') * 255).resize((size, size), Image.Resampling.NEAREST)) >= 128
    return xx, yy, native


def one_metrics(pred, truth):
    tp = np.count_nonzero(pred & truth)
    fp = np.count_nonzero(pred & ~truth)
    fn = np.count_nonzero(~pred & truth)
    return {'dice': (2 * tp + 1e-7) / (2 * tp + fp + fn + 1e-7),
            'iou': (tp + 1e-7) / (tp + fp + fn + 1e-7),
            'precision': tp / (tp + fp) if tp + fp else 0.,
            'recall': tp / (tp + fn) if tp + fn else 0.,
            'tp': int(tp), 'fp': int(fp), 'fn': int(fn),
            'predicted_fraction': float(pred.mean()), 'reference_fraction': float(truth.mean())}


def boundary(pred, truth):
    bp = pred ^ ndimage.binary_erosion(pred, border_value=0)
    bt = truth ^ ndimage.binary_erosion(truth, border_value=0)
    if not bp.any() or not bt.any():
        return {'boundary_f1_2px': float(not bp.any() and not bt.any()), 'assd_px': None}
    dt = ndimage.distance_transform_edt(~bt)[bp]
    dp = ndimage.distance_transform_edt(~bp)[bt]
    precision, recall = np.mean(dt <= 2), np.mean(dp <= 2)
    return {'boundary_f1_2px': float(2 * precision * recall / (precision + recall)) if precision + recall else 0.,
            'assd_px': float((dt.mean() + dp.mean()) / 2)}


def checkpoint_model(name, checkpoint, device):
    model = scope[{'TinyFCN': 'TinyFCN', 'U-Net': 'UNet', 'U-Net++': 'UNetPlusPlus'}[name]]()
    model.load_state_dict(torch.load(checkpoint, map_location='cpu', weights_only=True))
    return model.to(device).eval()


@torch.inference_mode()
def predict(model, x, device):
    return np.concatenate([model(torch.from_numpy(x[i:i + 16]).to(device)).sigmoid().cpu().numpy()
                           for i in range(0, len(x), 16)])[:, 0]


def plot_save(fig, name):
    fig.savefig(REV / name, dpi=190, bbox_inches='tight')
    plt.close(fig)


manifest = read(OUT / 'split_manifest.json')
manifest_hash_before = hashlib.sha256((OUT / 'split_manifest.json').read_bytes()).hexdigest()
selection = read(OUT / 'selection.json')
gpu_result = read(RUN / 'result.json')
history = read(OUT / 'history.json')
paths = {p.stem: p for p in (ROOT / 'data/Kvasir-SEG/images').glob('*') if p.is_file()}
checkpoints = list((ROOT / 'checkpoints').glob('*.pt')) + [RUN / 'best_weights.pt', RUN / 'last_resume.pt']
before = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in checkpoints}
torch.set_num_threads(4)
torch.manual_seed(2026)
torch.backends.cudnn.benchmark = False
torch.backends.cuda.matmul.allow_tf32 = False
device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
tree = ast.parse((ROOT / 'experiment_cells.py').read_text(encoding='utf-8'))
allowed = {'Block', 'TinyFCN', 'UNet', 'UNetPlusPlus'}
nodes = [n for n in tree.body if isinstance(n, ast.ClassDef) and n.name in allowed]
scope = {'torch': torch, 'nn': nn, 'F': F}
exec(compile(ast.Module(body=nodes, type_ignores=[]), '<model-definitions-only>', 'exec'), scope)
print('Inference device:', device, flush=True)

# Descriptive data analysis; do not change the frozen split.
record = {r['id']: r for r in manifest['records']}
widths = [r['width'] for r in manifest['records']]
heights = [r['height'] for r in manifest['records']]
dataset = {'width_px': summary(widths), 'height_px': summary(heights), 'splits': {}}
fractions = {}
for split, ids in manifest['ids'].items():
    f = np.array([record[i]['foreground'] for i in ids])
    fractions[split] = f
    counts = np.histogram(f, bins=[0, .1, .3, 1.00001])[0]
    dataset['splits'][split] = {'n': len(ids), 'foreground_fraction_128': summary(f),
         'size_counts': counts.tolist(), 'size_percentages': (counts / len(ids) * 100).tolist()}
percentages = np.array([v['size_percentages'] for v in dataset['splits'].values()])
dataset['maximum_size_bin_difference_percentage_points'] = float(np.ptp(percentages, axis=0).max())
dataset['size_definition'] = 'Fraction of the resized reference mask at128; <10%, 10-30%, >=30%. Relative occupied area, not clinical lesion diameter.'
write('dataset_distribution.json', dataset)
fig, axes = plt.subplots(1, 2, figsize=(10, 3.2), layout='constrained')
for ax, values, label in zip(axes, [widths, heights], ['Largeur originale (pixels)', 'Hauteur originale (pixels)']):
    s = summary(values)
    ax.hist(values, bins=22, edgecolor='white', color='#357ca5')
    ax.axvline(s['median'], color='#a63c25', ls='--', label=f"Médiane : {s['median']:.0f} px")
    ax.set(xlabel=label, ylabel="Nombre d'images", title=f"Min. {s['min']:.0f} | Max. {s['max']:.0f} pixels")
    ax.legend(fontsize=9)
plot_save(fig, 'original_dimensions.png')
fig, axes = plt.subplots(1, 2, figsize=(10, 3.2), layout='constrained')
labels = {'train': 'Train', 'val': 'Validation', 'test': 'Test de suivi'}
for j, (split, f) in enumerate(fractions.items()):
    axes[0].hist(f * 100, bins=np.arange(0, 101, 10), weights=np.ones(len(f)) / len(f) * 100,
                 histtype='step', lw=2, label=f'{labels[split]} (n={len(f)})')
    axes[1].bar(np.arange(3) + (j - 1) * .24, dataset['splits'][split]['size_percentages'], width=.24, label=labels[split])
axes[0].set(xlabel="Surface annotée (% de l'image à128)", ylabel="Images de la partition (%)")
axes[1].set(xticks=np.arange(3), xticklabels=['<10 %', '10-30 %', '≥30 %'], ylabel='Images de la partition (%)')
for ax in axes: ax.legend(fontsize=8); ax.grid(axis='y', alpha=.2)
plot_save(fig, 'split_sizes.png')

# Confidence intervals from the original per-image scores preserve the CPU reference.
with (OUT / 'per_image_test.csv').open() as f:
    per_image_old = list(csv.DictReader(f))
comparison = {}
for name in ['SpatialPrior', 'TinyFCN', 'U-Net', 'U-Net++']:
    items = [r for r in per_image_old if r['algorithm'] == name]
    comparison[name] = {metric: bootstrap([float(r[metric]) for r in items]) for metric in ['dice', 'iou']}
write('comparison_confidence_intervals.json', comparison)

# All six trials, separate loss scales from bounded Dice scales.
for metric in ['loss', 'dice']:
    fig, axes = plt.subplots(3, 2, figsize=(10, 8), layout='constrained')
    for row, name in enumerate(['TinyFCN', 'U-Net', 'U-Net++']):
        for trial in [0, 1]:
            ax = axes[row, trial]
            h = [r for r in history if r['algorithm'] == name and r['trial'] == trial]
            cfg = selection['trials'][row * 2 + trial]
            epochs = [r['epoch'] for r in h]
            if metric == 'loss':
                ax.plot(epochs, [r['train_loss'] for r in h], label='Train (pendant mises à jour)', color='#2474a7')
                ax.plot(epochs, [r['val_loss'] for r in h], label='Validation (fin époque)', color='#e67e22', ls='--')
                ax.set_ylabel('BCE' if trial == 0 else 'BCE + Dice (somme)')
                ax.set_ylim(bottom=0)
            else:
                ax.plot(epochs, [r['val_dice'] for r in h], color='#e67e22', label='Dice validation; seuil0,5')
                ax.set_ylim(0, 1); ax.set_ylabel('Dice (0 à1)')
            ax.set_title(f'{name} | lr={cfg["lr"]} | ' + ('BCE' if trial == 0 else 'BCE + Dice'), fontsize=10)
            ax.set_xlabel('Époque'); ax.grid(alpha=.2); ax.legend(fontsize=7)
    plot_save(fig, f'six_trials_{metric}.png')

# Diagnose historical instability without pretending that lost epoch snapshots exist.
instability = []
for name in ['TinyFCN', 'U-Net', 'U-Net++']:
    for trial in [0, 1]:
        h = [r for r in history if r['algorithm'] == name and r['trial'] == trial]
        values = np.array([r['val_dice'] for r in h])
        i = int(np.argmin(np.diff(values)))
        instability.append({'algorithm': name, 'trial': trial, 'largest_dice_drop': float(np.diff(values)[i]),
                            'from_epoch': h[i]['epoch'], 'to_epoch': h[i + 1]['epoch'],
                            'dice_before': float(values[i]), 'dice_after': float(values[i + 1]),
                            'near_zero_epochs': [r['epoch'] for r in h if r['val_dice'] < .01]})
write('historical_instability.json', instability)

test_ids = manifest['ids']['test']
loaded = [data(i) for i in test_ids]
x = np.stack([r[0] for r in loaded]); truth = np.stack([r[1] for r in loaded])
predictions = {}
errors = {}
for name in ['SpatialPrior', 'TinyFCN', 'U-Net', 'U-Net++', 'U-Net GPU final']:
    if name == 'SpatialPrior':
        train_masks = np.stack([data(i)[1] for i in manifest['ids']['train']])
        prob = np.repeat(train_masks.mean(axis=0)[None], len(test_ids), axis=0)
        threshold = selection['selected'][name]['threshold']
    else:
        is_final = name == 'U-Net GPU final'
        checkpoint = RUN / 'best_weights.pt' if is_final else ROOT / 'checkpoints' / selection['selected'][name]['checkpoint']
        model = checkpoint_model('U-Net' if is_final else name, checkpoint, device)
        prob = predict(model, x, device)
        threshold = .3 if is_final else selection['selected'][name]['threshold']
        del model
    pred = prob >= threshold
    per_image = []
    for i, identity in enumerate(test_ids):
        m = one_metrics(pred[i], truth[i]); m.update(boundary(pred[i], truth[i])); m['id'] = identity
        per_image.append(m)
    predictions[name] = pred
    errors[name] = {'per_image': per_image,
        'metrics': {k: bootstrap([r[k] for r in per_image]) for k in ['dice', 'iou', 'boundary_f1_2px']},
        'mean_fp_pixels': float(np.mean([r['fp'] for r in per_image])),
        'mean_fn_pixels': float(np.mean([r['fn'] for r in per_image])),
        'empty_predictions': int(np.sum(~pred.any(axis=(1, 2)))),
        'mean_assd_px_nonempty': float(np.mean([r['assd_px'] for r in per_image if r['assd_px'] is not None])),
        'assd_nonempty_n': sum(r['assd_px'] is not None for r in per_image), 'strata': []}
    for low, high, label in [(0, .1, '<10%'), (.1, .3, '10-30%'), (.3, 1.00001, '>=30%')]:
        items = [r for r in per_image if low <= r['reference_fraction'] < high]
        errors[name]['strata'].append({'size': label, 'n': len(items),
            **{k: bootstrap([r[k] for r in items]) for k in ['dice', 'iou', 'boundary_f1_2px']}})
    if name == 'U-Net GPU final':
        for k in ['dice', 'iou']:
            assert abs(errors[name]['metrics'][k]['mean'] - gpu_result['followup_test'][k]) < 1e-5
        final_prob = prob.copy()
    print('Evaluated', name, 'Dice', errors[name]['metrics']['dice']['mean'], flush=True)
write('error_analysis_all_models.json', errors)
paired_size_changes = []
for low, high, label in [(0, .1, '<10%'), (.1, .3, '10-30%'), (.3, 1.00001, '>=30%')]:
    old = errors['U-Net']['per_image']
    final = errors['U-Net GPU final']['per_image']
    indices = [i for i, r in enumerate(old) if low <= r['reference_fraction'] < high]
    paired_size_changes.append({'size': label, 'dice_change': bootstrap([final[i]['dice'] - old[i]['dice'] for i in indices]),
                                'iou_change': bootstrap([final[i]['iou'] - old[i]['iou'] for i in indices])})
write('paired_size_changes.json', paired_size_changes)
np.savez_compressed(REV / 'final_test_predictions.npz', probabilities=final_prob, ids=np.array(test_ids))

# Same test images across initial/final checkpoint; no threshold changes.
fig, axes = plt.subplots(1, 2, figsize=(10, 3.3), layout='constrained')
for j, name in enumerate(['U-Net', 'U-Net GPU final']):
    s = errors[name]['strata']
    means = np.array([r['dice']['mean'] for r in s])
    lo = np.array([r['dice']['ci95_low'] for r in s]); hi = np.array([r['dice']['ci95_high'] for r in s])
    axes[0].bar(np.arange(3) + (j - .5) * .34, means, width=.34, yerr=np.array([means-lo, hi-means]), capsize=3, label=name)
    axes[1].bar(np.arange(3) + (j - .5) * .34, [r['iou']['mean'] for r in s], width=.34, label=name)
for ax, label in zip(axes, ['Dice', 'IoU']):
    ax.set(xticks=np.arange(3), xticklabels=['<10 % (n=60)', '10-30 % (n=63)', '≥30 % (n=29)'],
           ylim=(0, 1), ylabel=label, xlabel='Surface relative du masque de référence à128')
    ax.legend(fontsize=8); ax.grid(axis='y', alpha=.2)
plot_save(fig, 'final_size_strata.png')

ranking = np.argsort([r['dice'] for r in errors['U-Net GPU final']['per_image']])
example_ids = [int(ranking[0]), int(ranking[len(ranking)//2]), int(ranking[-1])]
fig, axes = plt.subplots(3, 4, figsize=(10, 7.3), layout='constrained')
for row, i in enumerate(example_ids):
    original = x[i].transpose(1, 2, 0)
    pred, target = predictions['U-Net GPU final'][i], truth[i]
    overlay = original.copy()
    for region, color in [(pred & target, [0, 1, 0]), (pred & ~target, [1, 0, 0]), (~pred & target, [0, .4, 1])]:
        overlay[region] = .35 * overlay[region] + .65 * np.asarray(color)
    for col, a in enumerate([original, target, pred, overlay]):
        axes[row, col].imshow(a, cmap='gray', vmin=0, vmax=1); axes[row, col].axis('off')
    score = errors['U-Net GPU final']['per_image'][i]
    axes[row, 0].set_title(['Pire cas', 'Cas médian', 'Meilleur cas'][row] + f' | Dice={score["dice"]:.3f}', fontsize=10)
    axes[row, 1].set_title('Référence', fontsize=10)
    axes[row, 2].set_title(f'Masque final | IoU={score["iou"]:.3f}', fontsize=10)
    axes[row, 3].set_title('TP vert | FP rouge | FN bleu', fontsize=9)
plot_save(fig, 'final_examples.png')
write('qualitative_examples.json', [{'rank': label, **errors['U-Net GPU final']['per_image'][i]}
                                   for label, i in zip(['worst', 'median', 'best'], example_ids)])

# Validation-only foreground diagnostic for both available TinyFCN checkpoints.
val_ids = manifest['ids']['val']
val_loaded = [data(i) for i in val_ids]
vx = np.stack([r[0] for r in val_loaded]); vy = np.stack([r[1] for r in val_loaded])
diagnostics = []
for trial in [0, 1]:
    cfg = next(r for r in selection['trials'] if r['algorithm'] == 'TinyFCN' and r['trial'] == trial)
    model = checkpoint_model('TinyFCN', ROOT / 'checkpoints' / cfg['checkpoint'], device)
    prob = predict(model, vx, device)
    entry = {'trial': trial, 'checkpoint_epoch': cfg['best_epoch'], 'lr': cfg['lr'], 'loss': cfg['loss'],
             'probability_p05_p50_p95': np.quantile(prob, [.05, .5, .95]).tolist(), 'thresholds': []}
    for threshold in [.3, .5, .7]:
        pred = prob >= threshold
        entry['thresholds'].append({'threshold': threshold,
              'dice': float(np.mean([one_metrics(p, y)['dice'] for p, y in zip(pred, vy)])),
              'mean_foreground_fraction': float(pred.mean()), 'empty_prediction_percent': float(np.mean(~pred.any(axis=(1, 2))) * 100)})
    diagnostics.append(entry)
write('tinyfcn_validation_diagnostic.json', diagnostics)

# Sensitivity at inference only: final weights fixed, no resolution-specific fitting.
# Score on original masks (common original grid) as well as each model input grid.
model = checkpoint_model('U-Net', RUN / 'best_weights.pt', device)
resolution = []
for size in [128, 256, 352]:
    items = []
    for start in range(0, len(val_ids), 8):
        ids = val_ids[start:start+8]
        samples = [data(i, size) for i in ids]
        with torch.inference_mode():
            probabilities = model(torch.from_numpy(np.stack([s[0] for s in samples])).to(device)).sigmoid().cpu().numpy()[:, 0]
        for p, (_, target, native) in zip(probabilities, samples):
            native_prob = np.asarray(Image.fromarray(p).resize((native.shape[1], native.shape[0]), Image.Resampling.BILINEAR))
            items.append({'input_grid': one_metrics(p >= .3, target), 'original_grid': one_metrics(native_prob >= .3, native)})
    resolution.append({'input_size': size, 'partition': 'validation', 'n': len(val_ids),
        'training_size': 128, 'threshold': .3,
        **{grid: {k: bootstrap([r[grid][k] for r in items]) for k in ['dice', 'iou']} for grid in ['input_grid', 'original_grid']}})
    print('Validation sensitivity size', size, 'original-grid Dice', resolution[-1]['original_grid']['dice']['mean'], flush=True)
write('resolution_inference_sensitivity.json', resolution)
del model

# Rescale the final historical plots: zero lower bound on loss, full [0,1] Dice.
h = read(RUN / 'history.json')
fig, axes = plt.subplots(1, 2, figsize=(10, 3.3), layout='constrained')
for split, color in [('train', '#2474a7'), ('val', '#e67e22')]:
    axes[0].plot([r['epoch'] for r in h], [r[split + '_loss'] for r in h], label=labels['train' if split == 'train' else 'val'], color=color)
    axes[1].plot([r['epoch'] for r in h], [r[split + '_dice'] for r in h], label=labels['train' if split == 'train' else 'val'], color=color)
axes[0].set(ylabel='BCE + Dice (somme)', ylim=(0, max(r['val_loss'] for r in h) * 1.07))
axes[1].set(ylabel='Dice au seuil0,3', ylim=(0, 1))
for ax in axes: ax.set_xlabel('Époque supplémentaire GPU'); ax.legend(); ax.grid(alpha=.2)
plot_save(fig, 'gpu_curves_full_scale.png')

# Fresh timing experiment, raw individual samples retained. CPU, batch1, float32.
# Ten fixed test images cycled five times; warm filesystem cache; no HTTP/storage write.
timing = []
cpu = torch.device('cpu')
if torch.cuda.is_available(): torch.cuda.synchronize(); torch.cuda.empty_cache()
benchmark_ids = test_ids[:10]
raw_rows = []
prior = train_masks.mean(axis=0).astype('float32')[None, None]
for name in ['SpatialPrior', 'TinyFCN', 'U-Net', 'U-Net++', 'U-Net GPU final']:
    is_prior = name == 'SpatialPrior'
    if not is_prior:
        final = name == 'U-Net GPU final'
        ckpt = RUN / 'best_weights.pt' if final else ROOT / 'checkpoints' / selection['selected'][name]['checkpoint']
        model = checkpoint_model('U-Net' if final else name, ckpt, cpu)
    threshold = .3 if name in ['U-Net', 'U-Net GPU final', 'SpatialPrior'] else .5
    prepared = [torch.from_numpy(x[test_ids.index(i):test_ids.index(i)+1]) for i in benchmark_ids]
    with torch.inference_mode():
        for _ in range(10):
            result = torch.from_numpy(prior.copy()) if is_prior else model(prepared[0])
        forward, pipeline = [], []
        for sample in range(50):
            i = sample % len(benchmark_ids)
            start = time.perf_counter_ns()
            result = torch.from_numpy(prior.copy()) if is_prior else model(prepared[i])
            network_ms = (time.perf_counter_ns() - start) / 1e6
            start = time.perf_counter_ns()
            with Image.open(paths[benchmark_ids[i]]) as im:
                arr = np.asarray(im.convert('RGB').resize((128, 128), Image.Resampling.BILINEAR), dtype=np.float32).transpose(2, 0, 1) / 255
            tensor = torch.from_numpy(arr[None])
            result = torch.from_numpy(prior.copy()) if is_prior else model(tensor).sigmoid()
            mask = result.numpy() >= threshold
            pipeline_ms = (time.perf_counter_ns() - start) / 1e6
            forward.append(network_ms); pipeline.append(pipeline_ms)
            raw_rows.append({'algorithm': name, 'sample': sample, 'id': benchmark_ids[i], 'network_ms': network_ms, 'local_pipeline_ms': pipeline_ms})
    timing.append({'algorithm': name, 'network_ms': summary(forward), 'local_pipeline_ms': summary(pipeline)})
    print('CPU benchmark', name, timing[-1]['network_ms']['median'], 'ms', flush=True)
with (REV / 'latency_raw.csv').open('w', newline='', encoding='utf-8') as f:
    writer = csv.DictWriter(f, fieldnames=list(raw_rows[0])); writer.writeheader(); writer.writerows(raw_rows)
write('latency_summary.json', {'protocol': {'device': 'CPU', 'threads': 4, 'dtype': 'float32', 'batch': 1,
    'warmup_forwards': 10, 'samples': 50, 'images': 10, 'timing': 'perf_counter_ns',
    'pipeline': 'local cached file decode + RGB resize/normalize + tensor + forward + sigmoid + threshold; no HTTP, upload or output write',
    'processor': os.environ.get('PROCESSOR_IDENTIFIER', platform.processor()), 'torch': str(torch.__version__)}, 'models': timing})

fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), layout='constrained')
names = list(comparison)
mean = [comparison[n]['dice']['mean'] for n in names]
lo = [comparison[n]['dice']['ci95_low'] for n in names]
hi = [comparison[n]['dice']['ci95_high'] for n in names]
bars = axes[0].bar(names, mean, yerr=np.array([np.array(mean)-lo, np.array(hi)-mean]), capsize=4, color='#357ca5')
axes[0].set(ylabel='Dice test de suivi (IC95 % image)', ylim=(0, 1), title='Recouvrement; échelle0-1')
for b, value in zip(bars, mean): axes[0].text(b.get_x()+b.get_width()/2, value+.065, f'{value:.3f}', ha='center', fontsize=10)
timed = {t['algorithm']: t for t in timing}
med = [timed[n]['network_ms']['median'] for n in names]
bars = axes[1].bar(names, med, color='#a65c3c')
axes[1].set(ylabel='Forward CPU seul (ms), médiane', title='Coût réseau; échelle en millisecondes', ylim=(0, max(med)*1.22))
for b, value in zip(bars, med): axes[1].text(b.get_x()+b.get_width()/2, value+max(med)*.025, f'{value:.3f}', ha='center', fontsize=10)
for ax in axes: ax.tick_params(axis='x', labelsize=9); ax.grid(axis='y', alpha=.2)
plot_save(fig, 'comparison_readable.png')

after = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in checkpoints}
assert before == after, 'Analysis must never mutate existing checkpoints'
manifest_hash_after = hashlib.sha256((OUT / 'split_manifest.json').read_bytes()).hexdigest()
assert manifest_hash_before == manifest_hash_after
write('verification.json', {'status': 'PASS', 'training_epochs_executed': 0, 'optimizer_steps': 0,
    'checkpoint_hashes_unchanged': True, 'checkpoint_hashes': after,
    'frozen_split_unchanged': True, 'split_sha256': manifest_hash_after,
    'evaluation_only': True, 'bootstrap_replicates': 1000,
    'seed': 2026, 'device_for_inference': str(device), 'test_is_previously_observed': True})
print('PASS: reviewer analyses completed without training; checkpoint hashes unchanged.', flush=True)
