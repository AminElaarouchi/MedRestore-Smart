"""Check actual experiment outputs rather than asserting unrun results."""
from pathlib import Path
import json, hashlib, csv
import nbformat
from pypdf import PdfReader

ROOT=Path(__file__).resolve().parent; OUT=ROOT/'outputs'
nb=nbformat.read(ROOT/'MedVision_Segmentation_Executed.ipynb',as_version=4); nbformat.validate(nb)
code=[c for c in nb.cells if c.cell_type=='code']
assert len(code)==7 and all(c.execution_count is not None for c in code)
assert not [o for c in code for o in c.outputs if o.output_type=='error']
assert sum('image/png' in o.get('data',{}) for c in code for o in c.outputs)>=5
results=json.loads((OUT/'results.json').read_text())
assert {r['algorithm'] for r in results}=={'SpatialPrior','TinyFCN','U-Net','U-Net++'}
for r in results:
    assert all(0<=r[k]<=1 for k in ['dice','iou','precision','recall','val_dice'])
    assert r['dice_ci_low']<=r['dice']<=r['dice_ci_high']
manifest=json.loads((OUT/'split_manifest.json').read_text())
sets=[set(ids) for ids in manifest['ids'].values()]
assert len(set.union(*sets))==len(manifest['records'])
assert all(not a&b for i,a in enumerate(sets) for b in sets[i+1:])
for model in json.loads((OUT/'model_manifests.json').read_text()):
    assert hashlib.sha256((ROOT/'checkpoints'/model['checkpoint']).read_bytes()).hexdigest()==model['sha256']
assert len(PdfReader(ROOT/'report/MedVision_Comparative_Report.pdf').pages)==4
for folder in ['outputs','report']:
    assert not any('wandb_v1_' in p.read_text(encoding='utf-8',errors='ignore') for p in (ROOT/folder).rglob('*') if p.is_file() and p.suffix in ['.json','.txt','.csv'])
assert 'wandb_v1_' not in (ROOT/'MedVision_Segmentation_Executed.ipynb').read_text(encoding='utf-8')
env=json.loads((OUT/'environment.json').read_text())
if env['epochs_per_trial']==20:
    history=json.loads((OUT/'history.json').read_text())
    assert len(history)==120
    for algorithm in ['TinyFCN','U-Net','U-Net++']:
        for trial in [0,1]:
            assert sorted(r['epoch'] for r in history if r['algorithm']==algorithm and r['trial']==trial)==list(range(1,21))
    assert json.loads((OUT/'training_budget_analysis.json').read_text())['frozen_split_matches']
    assert len(json.loads((OUT/'paired_differences.json').read_text()))==3
print(f"PASS: seven executed cells, embedded figures, four measured algorithms, disjoint split IDs, checkpoint hashes, four PDF pages, no embedded W&B key, and {env['epochs_per_trial']} epochs per neural trial.")
