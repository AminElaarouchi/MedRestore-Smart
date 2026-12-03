"""Summarise the finished three-seed replication campaign. Reads JSON only: no training, no model loading."""
from pathlib import Path
import hashlib
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
CAMPAIGN = ROOT / 'runs/robustness_20261116'
REV = ROOT / 'revision'
ARCHS = [('U-Net', 'unet'), ('U-Net++', 'unetplusplus')]
SEEDS = [2026, 2027, 2028]


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


status = read(CAMPAIGN / 'status.json')
verification = read(CAMPAIGN / 'verification.json')
selection = read(CAMPAIGN / 'validation_selection.json')
protocol = read(CAMPAIGN / 'replication_protocol.json')
assert status['status'] == 'COMPLETED' and verification['status'] == 'PASS'
assert selection['status'] == 'LOCKED_BEFORE_TEST' and verification['validation_locked_before_test']
assert protocol['seed_list'] == SEEDS

runs, per_image, histories = [], {}, {}
for arch, prefix in ARCHS:
    for seed in SEEDS:
        folder = CAMPAIGN / f'{prefix}_seed{seed}'
        result = read(folder / 'result.json')
        test = read(folder / 'followup_test.json')
        history = read(folder / 'history.json')
        images = read(folder / 'per_image_test.json')
        sha = hashlib.sha256((folder / 'best_weights.pt').read_bytes()).hexdigest()
        assert sha == result['best_weights_sha256'] == test['best_weights_sha256'], folder.name
        assert sha in verification['artifact_hashes']
        assert result['status'] == 'COMPLETED' and result['config']['architecture'] == arch
        assert result['config']['seed'] == seed and result['config']['split_sha256'] == verification['split_sha256']
        assert len(history) == result['epochs_completed']
        # The aggregate test Dice must be the mean of the stored per-image scores.
        assert abs(np.mean([r['dice'] for r in images]) - test['followup_test']['dice']) < 1e-6, folder.name
        per_image[(arch, seed)] = {r['id']: r['dice'] for r in images}
        histories[(arch, seed)] = history
        runs.append({
            'architecture': arch, 'seed': seed, 'epochs_completed': result['epochs_completed'],
            'best_epoch': result['best_epoch'], 'stop_reason': result['stop_reason'],
            'threshold': result['threshold'],
            'train_dice': result['train']['dice'], 'val_dice': result['validation']['dice'],
            'val_iou': result['validation']['iou'], 'test_dice': test['followup_test']['dice'],
            'test_iou': test['followup_test']['iou'], 'test_precision': test['followup_test']['precision'],
            'test_recall': test['followup_test']['recall'],
            'val_dice_by_threshold': {k: v['dice'] for k, v in result['threshold_validation_metrics'].items()},
            'training_seconds': result['elapsed_training_seconds'], 'weights_sha256': sha,
        })


def aggregate(arch, key):
    values = np.array([r[key] for r in runs if r['architecture'] == arch])
    return {'mean': float(values.mean()), 'sd_between_seeds': float(values.std(ddof=1)),
            'min': float(values.min()), 'max': float(values.max())}


metrics = ['val_dice', 'test_dice', 'test_iou', 'test_precision', 'test_recall', 'training_seconds']
aggregates = {arch: {m: aggregate(arch, m) for m in metrics} for arch, _ in ARCHS}
for arch, _ in ARCHS:  # must agree with the campaign's own comparison file
    assert abs(aggregates[arch]['val_dice']['mean'] - status['architectures'][arch]['mean_validation_dice']) < 1e-12
    for m, k in [('test_dice', 'dice'), ('test_iou', 'iou'), ('test_precision', 'precision'), ('test_recall', 'recall')]:
        assert abs(aggregates[arch][m]['mean'] - status['architectures'][arch]['test'][k]['mean']) < 1e-12
        assert abs(aggregates[arch][m]['sd_between_seeds'] - status['architectures'][arch]['test'][k]['sd_between_seeds']) < 1e-12
assert max(aggregates, key=lambda a: aggregates[a]['val_dice']['mean']) == status['selected_by_validation']


def by_seed(arch, key):
    return {r['seed']: r[key] for r in runs if r['architecture'] == arch}


paired_seed = {}
for key in ['val_dice', 'test_dice']:
    a, b = by_seed('U-Net++', key), by_seed('U-Net', key)
    diffs = {str(s): a[s] - b[s] for s in SEEDS}
    paired_seed[key] = {'unetpp_minus_unet_by_seed': diffs, 'mean': float(np.mean(list(diffs.values()))),
                        'seeds_where_unetpp_higher': int(sum(d > 0 for d in diffs.values()))}

# Image-level paired bootstrap on the seed-averaged per-image test Dice (descriptive: conditional on these six trainings).
ids = list(per_image[('U-Net', 2026)])
avg = {arch: np.array([np.mean([per_image[(arch, s)][i] for s in SEEDS]) for i in ids]) for arch, _ in ARCHS}
diff = avg['U-Net++'] - avg['U-Net']
rng = np.random.default_rng(2026)
boot = np.array([diff[rng.integers(0, len(diff), len(diff))].mean() for _ in range(1000)])
image_bootstrap = {'n_images': len(ids), 'resamples': 1000, 'rng_seed': 2026,
                   'mean_unetpp_minus_unet': float(diff.mean()),
                   'ci95_low': float(np.quantile(boot, .025)), 'ci95_high': float(np.quantile(boot, .975)),
                   'scope': 'image dispersion only, conditional on the six trained networks; not seed variability'}

summary = {
    'status': 'PASS', 'source': 'runs/robustness_20261116', 'split_sha256': verification['split_sha256'],
    'protocol': protocol, 'selected_by_validation': status['selected_by_validation'],
    'runs': runs, 'aggregates': aggregates, 'paired_by_seed': paired_seed,
    'paired_image_bootstrap_seed_averaged_test_dice': image_bootstrap,
    'training_epochs_executed': 0, 'optimizer_steps': 0,
}
(REV / 'replication_campaign.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')

colors = {2026: '#1f77b4', 2027: '#d95f02', 2028: '#2ca02c'}
fig, axes = plt.subplots(1, 2, figsize=(10, 3.7), sharey=True)
for ax, (arch, _) in zip(axes, ARCHS):
    for seed in SEEDS:
        h = histories[(arch, seed)]
        epochs = [r['epoch'] for r in h]
        ax.plot(epochs, [r['val_dice'] for r in h], color=colors[seed], lw=1.4, label=f'validation, seed {seed}')
        ax.plot(epochs, [r['train_dice'] for r in h], color=colors[seed], lw=.9, ls='--', alpha=.7)
    ax.axvline(30, color='#888888', lw=.8, ls=':')
    ax.set_title(arch, fontsize=10)
    ax.set_xlabel('Époque'); ax.set_xlim(0, 100); ax.set_ylim(0, 1); ax.grid(alpha=.25)
axes[0].set_ylabel('Dice (seuil 0,5)')
axes[0].legend(fontsize=7.5, loc='lower right')
fig.tight_layout()
fig.savefig(REV / 'replication_dice_curves.png', dpi=160)
print('PASS: replication summary and curves written; no training executed.')
print(json.dumps({'paired_by_seed': paired_seed, 'image_bootstrap': image_bootstrap}, indent=1))
