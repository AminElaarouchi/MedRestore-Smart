"""Verify actual reviewer-analysis artifacts, hashes, statistics and manuscript."""
from pathlib import Path
import csv
import hashlib
import json
import re

import numpy as np
from pypdf import PdfReader

ROOT = Path(__file__).resolve().parent
REV = ROOT / 'revision'
REPORT = ROOT / 'report'


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


verification = read(REV / 'verification.json')
assert verification['training_epochs_executed'] == 0
assert verification['optimizer_steps'] == 0
for relative, expected in verification['checkpoint_hashes'].items():
    assert hashlib.sha256((ROOT / relative).read_bytes()).hexdigest() == expected
manifest = read(ROOT / 'outputs/split_manifest.json')
gpu = read(ROOT / 'runs/unet_gpu_warmstart100/result.json')
canonical_hash = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
assert canonical_hash == gpu['config']['split_sha256'], 'Frozen split differs from original GPU experiment'
if 'split_sha256' in verification:
    assert hashlib.sha256((ROOT / 'outputs/split_manifest.json').read_bytes()).hexdigest() == verification['split_sha256']

distribution = read(REV / 'dataset_distribution.json')
for split, desc in distribution['splits'].items():
    assert desc['n'] == len(manifest['ids'][split])
    assert sum(desc['size_counts']) == desc['n']
    assert abs(sum(desc['size_percentages']) - 100) < 1e-8
assert [s['n'] for s in distribution['splits'].values()] == [697, 151, 152]
for dim, key in [('width', 'width_px'), ('height', 'height_px')]:
    values = [r[dim] for r in manifest['records']]
    assert distribution[key]['min'] == min(values)
    assert distribution[key]['max'] == max(values)
    assert distribution[key]['median'] == np.median(values)

summary = read(REV / 'comparison_confidence_intervals.json')
old_results = read(ROOT / 'outputs/results.json')
errors = read(REV / 'error_analysis_all_models.json')
for row in old_results:
    for metric in ['dice', 'iou']:
        d = summary[row['algorithm']][metric]
        assert d['n'] == 152 and d['ci95_low'] <= d['mean'] <= d['ci95_high']
        assert abs(d['mean'] - row[metric]) < 1e-10
        assert abs(errors[row['algorithm']]['metrics'][metric]['mean'] - row[metric]) < 1e-5
final = errors['U-Net GPU final']
for metric in ['dice', 'iou']:
    assert abs(final['metrics'][metric]['mean'] - gpu['followup_test'][metric]) < 1e-5
assert [s['n'] for s in final['strata']] == [60, 63, 29]
for model, content in errors.items():
    assert len(content['per_image']) == 152
    for row in content['per_image']:
        tp, fp, fn = row['tp'], row['fp'], row['fn']
        assert abs(row['dice'] - (2*tp+1e-7)/(2*tp+fp+fn+1e-7)) < 1e-12
        assert abs(row['iou'] - (tp+1e-7)/(tp+fp+fn+1e-7)) < 1e-12
        assert 0 <= row['boundary_f1_2px'] <= 1
    assert content['assd_nonempty_n'] == sum(r['assd_px'] is not None for r in content['per_image'])
predictions = np.load(REV / 'final_test_predictions.npz')
assert predictions['probabilities'].shape == (152, 128, 128)
assert predictions['ids'].tolist() == manifest['ids']['test']
examples = read(REV / 'qualitative_examples.json')
dice = np.array([r['dice'] for r in final['per_image']])
expected = [np.argsort(dice)[0], np.argsort(dice)[76], np.argsort(dice)[-1]]
assert [e['id'] for e in examples] == [final['per_image'][i]['id'] for i in expected]

latency = read(REV / 'latency_summary.json')
with (REV / 'latency_raw.csv').open() as f:
    raw = list(csv.DictReader(f))
assert len(raw) == 250
for model in latency['models']:
    items = [r for r in raw if r['algorithm'] == model['algorithm']]
    assert len(items) == 50
    assert len({r['id'] for r in items}) == 10
    for key in ['network_ms', 'local_pipeline_ms']:
        values = np.array([float(r[key]) for r in items])
        assert (values > 0).all()
        for k, v in [('median', np.median(values)), ('p05', np.quantile(values, .05)),
                     ('p95', np.quantile(values, .95)), ('std', np.std(values, ddof=1))]:
            assert abs(model[key][k] - v) < 1e-9
resolutions = read(REV / 'resolution_inference_sensitivity.json')
assert [r['input_size'] for r in resolutions] == [128, 256, 352]
assert all(r['partition'] == 'validation' and r['n'] == 151 and r['training_size'] == 128 for r in resolutions)
assert abs(resolutions[0]['input_grid']['dice']['mean'] - gpu['best_validation']['dice']) < 1e-5

# Three-seed replication campaign: summary must match the campaign's own locked result files.
CAMPAIGN = ROOT / 'runs/robustness_20261116'
campaign = read(CAMPAIGN / 'status.json')
campaign_check = read(CAMPAIGN / 'verification.json')
replication = read(REV / 'replication_campaign.json')
assert campaign['status'] == 'COMPLETED' and campaign_check['status'] == 'PASS' and campaign_check['original_checkpoints_unchanged']
assert replication['training_epochs_executed'] == 0 and replication['optimizer_steps'] == 0
assert replication['split_sha256'] == campaign_check['split_sha256']
assert replication['selected_by_validation'] == campaign['selected_by_validation']
assert len(replication['runs']) == 6 and {r['seed'] for r in replication['runs']} == {2026, 2027, 2028}
assert sorted(r['weights_sha256'] for r in replication['runs']) == sorted(campaign_check['artifact_hashes'])
for r in replication['runs']:
    folder = CAMPAIGN / f"{'unet' if r['architecture'] == 'U-Net' else 'unetplusplus'}_seed{r['seed']}"
    assert hashlib.sha256((folder / 'best_weights.pt').read_bytes()).hexdigest() == r['weights_sha256']
    assert abs(read(folder / 'followup_test.json')['followup_test']['dice'] - r['test_dice']) < 1e-12
for arch in ['U-Net', 'U-Net++']:
    assert abs(replication['aggregates'][arch]['test_dice']['mean'] - campaign['architectures'][arch]['test']['dice']['mean']) < 1e-12
assert (REV / 'replication_dice_curves.png').exists()
assert (REV / 'archive_before_seed_campaign/MedVision_Article_Scientifique.pdf').exists()

pdf = PdfReader(REPORT / 'MedVision_Article_Scientifique.pdf')
PAGES = len(pdf.pages)
assert PAGES == 14
text = '\n'.join(p.extract_text() for p in pdf.pages)
for name in ['Amin EL aarouchi', 'youness benbakka', 'yassir moulzim el alaoui']:
    assert name in pdf.pages[0].extract_text() and name in pdf.metadata.author
for number in range(1, 20):
    assert f'Tableau {number}.' in text
for figure in ['1a', '1b', '2', '3', '4', '5', '6', '7', '8']:
    assert f'Figure {figure}.' in text
fr4 = lambda v: f'{v:.3f}'.replace('.', ',')
for arch in ['U-Net', 'U-Net++']:
    assert fr4(replication['aggregates'][arch]['test_dice']['mean']) in text
    assert fr4(replication['aggregates'][arch]['val_dice']['mean']) in text
assert 'Campagne de réplication' in text
assert 'Expériences non réalisées' in text
assert '0,715' in text and '0,709' in text
assert 'W&B;' not in text
md = (REPORT / 'MedVision_Article_Scientifique.md').read_text(encoding='utf-8')
for path in re.findall(r'!\[[^\]]*\]\(([^)]+)\)', md):
    assert (REPORT / path).exists(), path
response = (REPORT / 'REPONSE_AUX_REMARQUES.md').read_text(encoding='utf-8')
assert len(re.findall(r'^## \d+\.', response, re.M)) == 15
assert 'wandb_v1_' not in text + md + response
report = {'status': 'PASS', 'pages': PAGES, 'review_points': 15, 'tables': 19, 'figure_panels': 9,
          'replication_runs_verified': 6, 'replication_seeds': [2026, 2027, 2028],
          'models_with_confidence_intervals': 5, 'raw_latency_samples': 250,
          'training_epochs_executed': 0, 'checkpoint_hashes_match': True,
          'split_matches_original_gpu_run': True, 'clinical_validation': False}
(REV / 'deliverable_verification.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
print(f'PASS: {PAGES}-page article, 15 responses, raw statistics and metrics consistent, final predictions verified, '
      'replication campaign matches its locked result files, checkpoint hashes and original split intact; no new training.')
