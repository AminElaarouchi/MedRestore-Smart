"""Compare archived five-epoch results with the finished twenty-epoch experiment.

Reports measurements and learning-curve diagnostics; never changes model selection.
"""
import csv
import json
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'outputs'

def main():
    env = json.loads((OUT / 'environment.json').read_text())
    history = json.loads((OUT / 'history.json').read_text())
    assert env['epochs_per_trial'] == 20
    curves = {}
    for row in history:
        curves.setdefault((row['algorithm'], row['trial']), []).append(row)
    assert len(curves) == 6
    for rows in curves.values():
        assert sorted(r['epoch'] for r in rows) == list(range(1, 21))
        assert all(r['epochs_budget'] == 20 for r in rows)
    baseline_path = OUT / 'baseline_epochs05.json'
    archive_path = ROOT / 'archives/epochs05/MedVision_epochs05_complete.zip'
    if archive_path.exists():
        with zipfile.ZipFile(archive_path) as z:
            baseline = {name: json.loads(z.read('medvision/outputs/' + filename)) for name, filename in {
                'results': 'results.json', 'split': 'split_manifest.json',
                'selection': 'selection.json', 'history': 'history.json'}.items()}
        baseline_path.write_text(json.dumps(baseline, indent=2))
    else:
        baseline = json.loads(baseline_path.read_text())
    original, old_split = baseline['results'], baseline['split']
    old_selection, old_history = baseline['selection'], baseline['history']
    (OUT / 'results_epochs05.json').write_text(json.dumps(original, indent=2))
    assert old_split == json.loads((OUT / 'split_manifest.json').read_text())
    current = json.loads((OUT / 'results.json').read_text())
    selected = json.loads((OUT / 'selection.json').read_text())
    previous = {r['algorithm']: r for r in original}
    old_prefix = {(r['algorithm'], r['trial'], r['epoch']): r for r in old_history}
    maximum_prefix_difference = max(abs(row[key]-old_prefix[row['algorithm'],row['trial'],row['epoch']][key])
                                    for row in history if row['epoch'] <= 5
                                    for key in ['train_loss','val_loss','val_dice','val_iou'])
    assert maximum_prefix_difference < 1e-6, 'First five epochs changed: investigate fairness before comparing budgets.'
    comparisons = []
    diagnostics = []
    for row in current:
        old = previous[row['algorithm']]
        comparisons.append({
            'algorithm': row['algorithm'],
            'val_dice_epochs05': old['val_dice'], 'val_dice_epochs20': row['val_dice'],
            'val_dice_change': row['val_dice'] - old['val_dice'],
            'test_dice_epochs05': old['dice'], 'test_dice_epochs20': row['dice'],
            'test_dice_change': row['dice'] - old['dice'],
            'test_iou_epochs05': old['iou'], 'test_iou_epochs20': row['iou'],
        })
        if row['algorithm'] == 'SpatialPrior':
            continue
        chosen = selected['selected'][row['algorithm']]
        curve = sorted(curves[row['algorithm'], chosen['trial']], key=lambda r: r['epoch'])
        diagnostics.append({
            'algorithm': row['algorithm'], 'selected_trial': chosen['trial'],
            'best_epoch': chosen['best_epoch'], 'epochs_completed': len(curve),
            'val_dice_epoch20_at_05': curve[-1]['val_dice'],
            'val_dice_change_epoch16_to20_at_05': curve[-1]['val_dice'] - curve[-5]['val_dice'],
            'val_loss_epoch20': curve[-1]['val_loss'], 'train_loss_epoch20': curve[-1]['train_loss'],
            'note': 'A slope or an earlier best epoch alone does not establish convergence.',
        })
    with (OUT / 'epochs05_vs_epochs20.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(comparisons[0]))
        writer.writeheader(); writer.writerows(comparisons)
    record = {
        'completed_epochs': len(history), 'trials': len(curves), 'frozen_split_matches': True,
        'first_five_epoch_metric_max_abs_difference': maximum_prefix_difference,
        'selected_at_five_epochs': old_selection['recommended_before_test'],
        'selected_at_twenty_epochs': selected['recommended_before_test'],
        'selection_rule': 'Maximum validation Dice after predefined threshold calibration; no test ranking used.',
        'test_status': env['test_status'], 'comparison': comparisons, 'curve_diagnostics': diagnostics,
    }
    (OUT / 'training_budget_analysis.json').write_text(json.dumps(record, indent=2))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    names = [r['algorithm'] for r in comparisons]
    locations = np.arange(len(names))
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, metric, label in [(axes[0], 'val_dice', 'Validation Dice'), (axes[1], 'test_dice', 'Test Dice - follow-up')]:
        ax.bar(locations-.18, [r[metric+'_epochs05'] for r in comparisons], width=.36, label='5 epochs')
        ax.bar(locations+.18, [r[metric+'_epochs20'] for r in comparisons], width=.36, label='20 epochs')
        ax.set_xticks(locations, names); ax.set_ylim(0, 1); ax.set_title(label); ax.legend()
    fig.tight_layout(); fig.savefig(OUT / 'epochs05_vs_epochs20.png', dpi=150); plt.close(fig)
    import nbformat
    notebook_path = ROOT / 'MedVision_Segmentation_Executed.ipynb'
    notebook = nbformat.read(notebook_path, as_version=4)
    notebook.cells = [c for c in notebook.cells if 'training-budget-summary' not in c.metadata.get('tags', [])]
    winner = selected['recommended_before_test']
    choice = selected['selected'][winner]
    summary = ('## Bilan de la prolongation a 20 epoques\n\n'
               'Les six essais ont termine 20 epoques (120 epoques au total). Les partitions sont identiques '
               'et les metriques des cinq premieres epoques reproduisent exactement le run archive.\n\n'
               '| Algorithme | Dice validation 5 ep. | Dice validation 20 ep. | Dice test 5 ep. | Dice test 20 ep. |\n'
               '|---|---:|---:|---:|---:|\n')
    for row in comparisons:
        summary += (f"| {row['algorithm']} | {row['val_dice_epochs05']:.4f} | {row['val_dice_epochs20']:.4f} "
                    f"| {row['test_dice_epochs05']:.4f} | {row['test_dice_epochs20']:.4f} |\n")
    summary += (f"\n**Choix pour la suite: {winner}**, selectionne sur validation, checkpoint epoque "
                f"{choice.get('best_epoch', '-')}, lr={choice.get('lr', '-')}, perte={choice.get('loss', '-')}, "
                f"seuil={choice['threshold']}. Les epochs20 sont toutes executees; le meilleur checkpoint peut etre anterieur.\n\n"
                'Le test a deja ete observe au run5: les nouvelles mesures sont un suivi, pas une confirmation independante. '
                'Une seed et des groupes images sans identifiants patients ne demontrent pas une superiorite universelle. '
                'Les ecarts apparies et leurs intervalles sont affiches dans la cellule de test.\n\n'
                '![Comparaison des budgets](outputs/epochs05_vs_epochs20.png)\n')
    notebook.cells.append(nbformat.v4.new_markdown_cell(summary, metadata={'tags': ['training-budget-summary']}))
    nbformat.write(notebook, notebook_path)
    print(json.dumps(record, indent=2))

if __name__ == '__main__':
    main()
