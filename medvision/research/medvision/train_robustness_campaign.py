"""Sequential, resumable GPU replications; validation selects before test access.

The previously started exact U-Net continuation is allowed to finish first.
No training is performed by importing this module or by --preflight.
"""
import argparse
import ast
import ctypes
import hashlib
import json
import os
import random
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F

from gpu_runtime import configure_runtime
from train_unet_gpu import atomic_json, load_resume, save

ROOT = Path(__file__).resolve().parent
DEFAULT_CAMPAIGN = ROOT / 'runs/robustness_20261116'
COMMON = {'resolution': 128, 'max_epochs': 100, 'batch_size': 16,
          'optimizer': 'Adam', 'initial_lr': .001, 'weight_decay': 1e-5,
          'loss': 'bce_dice', 'gradient_clip': 1., 'checkpoint_threshold': .5,
          'calibration_thresholds': [.3, .5, .7], 'seed_list': [2026, 2027, 2028],
          'scheduler': 'ReduceLROnPlateau(max,factor=.5,patience=8,min_lr=1e-6)',
          'validation_control_starts_epoch': 30, 'early_stopping_patience': 20,
          'early_stopping_min_delta': .001,
          'augmentation': 'paired train-only horizontal/vertical flips and rotations by multiples of90',
          'architecture_selection': 'mean calibrated validation Dice across the three predefined seeds',
          'test_policy': 'Previously observed follow-up; accessed after all six validation results are locked',
          'initialization': 'from scratch; previous warm-start results are a separate experiment'}


def utc():
    return datetime.now(timezone.utc).isoformat()


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def process_alive(pid):
    """Windows-safe liveness; never use os.kill(pid,0) on Windows."""
    if os.name == 'nt':
        kernel = ctypes.WinDLL('kernel32', use_last_error=True)
        kernel.OpenProcess.argtypes = [ctypes.c_uint32, ctypes.c_int, ctypes.c_uint32]
        kernel.OpenProcess.restype = ctypes.c_void_p
        kernel.GetExitCodeProcess.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32)]
        kernel.CloseHandle.argtypes = [ctypes.c_void_p]
        handle = kernel.OpenProcess(0x1000, False, pid)
        if not handle:
            return ctypes.get_last_error() != 87
        code = ctypes.c_uint32()
        try:
            return bool(kernel.GetExitCodeProcess(handle, ctypes.byref(code))) and code.value == 259
        finally:
            kernel.CloseHandle(handle)
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False


def definitions():
    source = ROOT / 'experiment_cells.py'
    names = {'Block', 'UNet', 'UNetPlusPlus', 'scores', 'loss_fn'}
    tree = ast.parse(source.read_text(encoding='utf-8'))
    nodes = [n for n in tree.body if isinstance(n, (ast.ClassDef, ast.FunctionDef)) and n.name in names]
    scope = {'torch': torch, 'nn': nn, 'F': F, 'np': np}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), '<existing-segmentation-definitions>', 'exec'), scope)
    return scope


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_partition(manifest, split):
    records = {r['id']: r for r in manifest['records']}
    image_paths = {p.stem: p for p in (ROOT / 'data/Kvasir-SEG/images').glob('*') if p.is_file()}
    xs, ys = [], []
    for identity in manifest['ids'][split]:
        path = image_paths[identity]
        with Image.open(path) as image, Image.open(ROOT / 'data/Kvasir-SEG/masks' / path.name) as mask:
            rgb = image.convert('RGB')
            assert image.size == mask.size
            assert hashlib.sha256(rgb.tobytes() + str(rgb.size).encode()).hexdigest() == records[identity]['sha256']
            xs.append(np.asarray(rgb.resize((128, 128), Image.Resampling.BILINEAR), dtype=np.float32).transpose(2, 0, 1) / 255)
            binary = Image.fromarray((np.asarray(mask.convert('L')) >= 128).astype('uint8') * 255)
            ys.append((np.asarray(binary.resize((128, 128), Image.Resampling.NEAREST)) >= 128).astype('float32')[None])
    return torch.from_numpy(np.stack(xs)), torch.from_numpy(np.stack(ys))


def paired_augmentation(x, y):
    x, y = x.clone(), y.clone()
    for j in range(len(x)):
        if random.random() < .5:
            x[j], y[j] = x[j].flip(-1), y[j].flip(-1)
        if random.random() < .5:
            x[j], y[j] = x[j].flip(-2), y[j].flip(-2)
        k = random.randrange(4)
        x[j], y[j] = torch.rot90(x[j], k, (-2, -1)), torch.rot90(y[j], k, (-2, -1))
    return x, y


@torch.inference_mode()
def evaluate(model, x, y, scope, threshold=.5):
    model.eval()
    losses, metrics, probabilities = [], {k: [] for k in ['dice', 'iou', 'precision', 'recall']}, []
    for start in range(0, len(x), 16):
        xx, yy = x[start:start+16], y[start:start+16]
        logits = model(xx)
        loss = scope['loss_fn'](logits, yy, 'bce_dice')
        assert torch.isfinite(loss) and torch.isfinite(logits).all()
        prob = logits.sigmoid().cpu().numpy()
        probabilities.append(prob)
        losses.append((float(loss), len(xx)))
        for k, v in scope['scores'](prob, yy.cpu().numpy(), threshold).items():
            metrics[k].extend(v.tolist())
    return {'loss': sum(a*n for a, n in losses) / len(x),
            **{k: float(np.mean(v)) for k, v in metrics.items()}}, np.concatenate(probabilities)


def snapshot_rng():
    rng = np.random.get_state()
    return {'python': random.getstate(), 'numpy': (rng[0], rng[1].tolist(), *rng[2:]),
            'torch': torch.get_rng_state(), 'cuda': torch.cuda.get_rng_state_all()}


def restore_rng(state):
    random.setstate(state['python'])
    rng = state['numpy']
    np.random.set_state((rng[0], np.asarray(rng[1], dtype='uint32'), *rng[2:]))
    torch.set_rng_state(state['torch'].cpu())
    torch.cuda.set_rng_state_all([s.cpu() for s in state['cuda']])


def tracking(run_dir, config):
    import wandb
    from wandb.sdk.lib import apikey
    requested = os.environ.get('WANDB_MODE')
    mode = requested if requested in {'online', 'offline', 'disabled'} else ('online' if apikey.api_key() else 'offline')
    try:
        run = wandb.init(project='medvision-smart-segmentation', group='robustness_20261116',
                         name=run_dir.name, mode=mode, dir=str(run_dir), config=config,
                         settings=wandb.Settings(init_timeout=30, disable_git=True, save_code=False))
    except Exception:
        mode = 'offline'
        run = wandb.init(project='medvision-smart-segmentation', group='robustness_20261116',
                         name=run_dir.name, mode=mode, dir=str(run_dir), config=config)
    return run, mode


def curves(run_dir, history, best_epoch):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.5), layout='constrained')
    for split, color in [('train', '#2474a7'), ('val', '#e67e22')]:
        axes[0].plot([r['epoch'] for r in history], [r[split+'_loss'] for r in history], label=split, color=color)
        axes[1].plot([r['epoch'] for r in history], [r[split+'_dice'] for r in history], label=split, color=color)
    axes[0].set(ylabel='BCE + Dice', ylim=(0, max(r['train_loss'] for r in history)*1.1))
    axes[1].set(ylabel='Dice at threshold0.5', ylim=(0, 1))
    for ax in axes:
        ax.set_xlabel('Epoch'); ax.legend(); ax.grid(alpha=.2); ax.axvline(best_epoch, color='grey', ls=':')
    fig.savefig(run_dir/'learning_curves.png', dpi=160)
    plt.close(fig)


def fit(architecture, seed, root, data, scope, runtime, split_hash):
    run_dir = root / f'{"unet" if architecture == "U-Net" else "unetplusplus"}_seed{seed}'
    run_dir.mkdir(exist_ok=True)
    config = {'architecture': architecture, 'seed': seed, **COMMON, 'runtime': runtime,
              'split_sha256': split_hash, 'model_source_sha256': digest(ROOT/'experiment_cells.py')}
    result_path = run_dir/'result.json'
    if result_path.exists():
        previous = read(result_path)
        assert previous['config'] == config and digest(run_dir/'best_weights.pt') == previous['best_weights_sha256']
        return previous
    if (run_dir/'config.json').exists():
        assert read(run_dir/'config.json') == config, 'Refuse a silent protocol change while resuming'
    atomic_json(run_dir/'config.json', config)
    seed_all(seed)
    device = data['train'][0].device
    model = scope['UNet' if architecture == 'U-Net' else 'UNetPlusPlus']().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=.001, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=.5, patience=8, min_lr=1e-6)
    history, first, best, best_epoch, stop_reference, stale = [], 1, -1., 0, -1., 0
    accumulated_seconds = 0.
    if (run_dir/'last_resume.pt').exists():
        state = load_resume(run_dir/'last_resume.pt', device)
        assert state['config'] == config
        model.load_state_dict(state['model']); optimizer.load_state_dict(state['optimizer']); scheduler.load_state_dict(state['scheduler'])
        history, first, best, best_epoch = state['history'], state['epoch']+1, state['best'], state['best_epoch']
        stop_reference, stale = state['stop_reference'], state['stale']
        accumulated_seconds = state['accumulated_seconds']
        restore_rng(state['rng'])
    run, mode = tracking(run_dir, config)
    x, y = data['train']; vx, vy = data['val']
    start_time, reason = time.perf_counter(), 'maximum_epoch_budget'
    if history and stale >=20:
        first, reason = 101, 'validation_early_stopping'
    for epoch in range(first, 101):
        model.train()
        epoch_start = time.perf_counter()
        order = np.random.default_rng(seed+epoch).permutation(len(x))
        loss_sum = 0.
        for start in range(0, len(x), 16):
            ids = torch.as_tensor(order[start:start+16], device=device)
            xx, yy = paired_augmentation(x[ids], y[ids])
            optimizer.zero_grad(set_to_none=True)
            loss = scope['loss_fn'](model(xx), yy, 'bce_dice')
            assert torch.isfinite(loss)
            loss.backward()
            norm = nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
            loss_sum += float(loss.detach())*len(ids)
        train, _ = evaluate(model, x, y, scope)
        val, _ = evaluate(model, vx, vy, scope)
        row = {'epoch': epoch, 'training_augmented_loss': loss_sum/len(x),
               'train_loss': train['loss'], 'val_loss': val['loss'], 'train_dice': train['dice'],
               'val_dice': val['dice'], 'val_iou': val['iou'], 'train_val_gap': train['dice']-val['dice'],
               'lr_used': optimizer.param_groups[0]['lr'], 'last_batch_gradient_norm': float(norm),
               'epoch_seconds': time.perf_counter()-epoch_start}
        history.append(row)
        if val['dice'] > best:
            best, best_epoch = val['dice'], epoch
            save(run_dir/'best_weights.pt', {k: v.detach().cpu().clone() for k, v in model.state_dict().items()})
        if val['dice'] > stop_reference+.001:
            stop_reference, stale = val['dice'], 0
        else:
            stale += 1
        if epoch < 30:
            stale = 0
        else:
            scheduler.step(val['dice'])
        elapsed = accumulated_seconds+time.perf_counter()-start_time
        save(run_dir/'last_resume.pt', {'model': model.state_dict(), 'optimizer': optimizer.state_dict(),
             'scheduler': scheduler.state_dict(), 'config': config, 'rng': snapshot_rng(), 'epoch': epoch,
             'history': history, 'best': best, 'best_epoch': best_epoch, 'stop_reference': stop_reference,
             'stale': stale, 'accumulated_seconds': elapsed})
        atomic_json(run_dir/'history.json', history)
        status = {'status': 'RUNNING', 'architecture': architecture, 'seed': seed, 'epoch': epoch,
                  'max_epochs': 100, 'best_epoch': best_epoch, 'best_validation_dice_at_0_5': best,
                  'last_metrics': row, 'wandb_mode': mode, 'wandb_url': run.url if mode == 'online' else None, 'updated_utc': utc()}
        atomic_json(run_dir/'status.json', status)
        atomic_json(root/'status.json', {'status': 'RUNNING', 'phase': 'MULTISEED_REPLICATION',
                    'active_run': run_dir.name, 'total_replications': 6,
                    'completed_replications': len(list(root.glob('*_seed*/result.json'))),
                    **{k: v for k, v in status.items() if k != 'status'}})
        run.log(row, step=epoch)
        print(json.dumps({'run': run_dir.name, **row}), flush=True)
        if stale >= 20:
            reason = 'validation_early_stopping'
            break
    model.load_state_dict(torch.load(run_dir/'best_weights.pt', map_location=device, weights_only=True))
    _, prob = evaluate(model, vx, vy, scope)
    target = vy.cpu().numpy()
    threshold_metrics = {str(t): {k: float(v.mean()) for k, v in scope['scores'](prob, target, t).items()}
                         for t in [.3, .5, .7]}
    threshold = max([.3, .5, .7], key=lambda t: threshold_metrics[str(t)]['dice'])
    final_train, _ = evaluate(model, x, y, scope, threshold)
    final_val, _ = evaluate(model, vx, vy, scope, threshold)
    result = {'status': 'COMPLETED', 'phase': 'VALIDATION_ONLY', 'epochs_completed': len(history),
              'best_epoch': best_epoch, 'stop_reason': reason, 'threshold': threshold,
              'threshold_validation_metrics': threshold_metrics, 'train': final_train, 'validation': final_val,
              'elapsed_training_seconds': accumulated_seconds+time.perf_counter()-start_time,
              'best_weights_sha256': digest(run_dir/'best_weights.pt'), 'config': config,
              'wandb_mode': mode, 'wandb_url': run.url if mode == 'online' else None, 'updated_utc': utc()}
    atomic_json(result_path, result); atomic_json(run_dir/'status.json', result)
    run.summary.update({'best_epoch': best_epoch, 'validation_dice': final_val['dice'], 'threshold': threshold})
    run.finish()
    curves(run_dir, history, best_epoch)
    del model, optimizer, scheduler
    torch.cuda.empty_cache()
    return result


def finish_campaign(root, results, manifest, scope, device):
    grouped = {a: [r for r in results if r['config']['architecture'] == a] for a in ['U-Net', 'U-Net++']}
    validation_means = {a: float(np.mean([r['validation']['dice'] for r in rows])) for a, rows in grouped.items()}
    selected = max(validation_means, key=validation_means.get)
    # Lock the architecture before loading test pixels. All seeds remain in the report.
    locked = {'status': 'LOCKED_BEFORE_TEST', 'selection_partition': 'validation',
              'mean_validation_dice': validation_means, 'selected_architecture': selected,
              'run_checkpoints': [{k: r[k] for k in ['best_weights_sha256', 'threshold']} for r in results],
              'test_status': COMMON['test_policy'], 'updated_utc': utc()}
    atomic_json(root/'validation_selection.json', locked)
    test_x, test_y = load_partition(manifest, 'test')
    test_x, test_y = test_x.to(device), test_y.to(device)
    evaluated = []
    for result in results:
        architecture, seed = result['config']['architecture'], result['config']['seed']
        run_dir = root/f'{"unet" if architecture == "U-Net" else "unetplusplus"}_seed{seed}'
        model = scope['UNet' if architecture == 'U-Net' else 'UNetPlusPlus']().to(device)
        assert digest(run_dir/'best_weights.pt') == result['best_weights_sha256']
        model.load_state_dict(torch.load(run_dir/'best_weights.pt', map_location=device, weights_only=True))
        metrics, prob = evaluate(model, test_x, test_y, scope, result['threshold'])
        per_image = scope['scores'](prob, test_y.cpu().numpy(), result['threshold'])
        evaluation = {'architecture': architecture, 'seed': seed, 'followup_test': metrics,
                      'best_weights_sha256': result['best_weights_sha256'], 'threshold': result['threshold'],
                      'test_status': COMMON['test_policy']}
        atomic_json(run_dir/'followup_test.json', evaluation)
        atomic_json(run_dir/'per_image_test.json', [{'id': identity, **{k: float(v[i]) for k, v in per_image.items()}}
                    for i, identity in enumerate(manifest['ids']['test'])])
        evaluated.append(evaluation)
        del model
    aggregate = {}
    for architecture in grouped:
        runs = [r for r in evaluated if r['architecture'] == architecture]
        aggregate[architecture] = {'n_seeds': 3, 'seeds': [2026, 2027, 2028],
              'mean_validation_dice': validation_means[architecture],
              'test': {k: {'mean': float(np.mean([r['followup_test'][k] for r in runs])),
                           'sd_between_seeds': float(np.std([r['followup_test'][k] for r in runs], ddof=1))}
                       for k in ['dice', 'iou', 'precision', 'recall']}}
    output = {'status': 'COMPLETED', 'selected_by_validation': selected, 'architectures': aggregate,
              'runs': evaluated, 'protocol': COMMON, 'test_status': COMMON['test_policy'],
              'limitations': 'Three seeds, fixed potentially size-imbalanced split, no patient identifiers, previously observed test; no clinical validation',
              'updated_utc': utc()}
    atomic_json(root/'comparison.json', output)
    return output


def preflight(root):
    scope = definitions()
    seed_all(2026)
    x = torch.rand(2, 3, 128, 128)
    y = (x[:, :1] > .5).float()
    for name in ['UNet', 'UNetPlusPlus']:
        model = scope[name]()
        original = {k: v.clone() for k, v in model.state_dict().items()}
        loss = scope['loss_fn'](model(x), y, 'bce_dice')
        loss.backward()
        assert torch.isfinite(loss) and all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
        assert all(torch.equal(original[k], v) for k, v in model.state_dict().items())
    target = x[:, :1].clone()
    random.seed(2026)
    ax, ay = paired_augmentation(x, target)
    assert torch.equal(ax[:, :1], ay)
    random.seed(2026)
    bx, by = paired_augmentation(x, target)
    assert torch.equal(ax, bx) and torch.equal(ay, by)
    source = ROOT/'runs/unet_gpu_warmstart100'
    state = load_resume(source/'last_resume.pt', 'cpu')
    assert state['epoch'] == 100 and state['best_epoch'] == 100 and len(state['history']) == 100
    assert len(state['optimizer']['state']) > 0 and len(state['cuda_rng']) == 1
    plan = read(root/'campaign_plan.json')
    for p, expected in plan['protected_checkpoints'].items():
        assert digest(ROOT/p) == expected
    manifest = read(ROOT/'outputs/split_manifest.json')
    assert hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest() == state['config']['split_sha256']
    result = {'status': 'PASS', 'models': ['U-Net', 'U-Net++'], 'synthetic_shape_and_gradient_checks': True,
              'paired_augmentation_exact_and_seed_reproducible': True, 'old_resume_epoch': 100,
              'optimizer_and_cuda_rng_present': True, 'protected_weights_unchanged': True,
              'optimizer_steps_executed_by_preflight': 0, 'training_epochs_executed_by_preflight': 0}
    atomic_json(root/'preflight.json', result)
    print(json.dumps(result, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--campaign-dir', type=Path, default=DEFAULT_CAMPAIGN)
    parser.add_argument('--preflight', action='store_true')
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    root = args.campaign_dir.resolve()
    assert root.is_relative_to((ROOT/'runs').resolve())
    if args.preflight:
        torch.set_num_threads(4)
        preflight(root)
        return
    lock = root/'campaign.lock'
    if lock.exists():
        old = read(lock)
        if process_alive(old['pid']):
            raise RuntimeError('Another campaign manager is already running')
        if not args.resume:
            raise RuntimeError('Stale campaign lock; resume explicitly')
        lock.unlink()
    with lock.open('x') as f:
        json.dump({'pid': os.getpid(), 'started_utc': utc()}, f)
    try:
        if not (root/'preflight.json').exists() or read(root/'preflight.json')['status'] != 'PASS':
            raise RuntimeError('Run --preflight before training')
        device, runtime = configure_runtime()
        assert device.type == 'cuda'
        torch.set_num_threads(4)
        plan = read(root/'campaign_plan.json')
        protocol_path = root/'replication_protocol.json'
        if protocol_path.exists():
            assert read(protocol_path) == COMMON
        else:
            atomic_json(protocol_path, COMMON)
        continuation = root/'continuation_unet_150'
        pid = int((continuation/'process.pid').read_text().strip())
        while not (continuation/'result.json').exists():
            if not process_alive(pid):
                raise RuntimeError('Continuation stopped before completing; inspect its logs and resume before the campaign')
            progress = read(continuation/'status.json') if (continuation/'status.json').exists() else {}
            atomic_json(root/'status.json', {'status': 'RUNNING', 'phase': 'EXACT_CONTINUATION',
                        'active_run': continuation.name, 'continuation_epoch': progress.get('epoch'),
                        'target_epoch': 150, 'queued_replications': 6, 'updated_utc': utc()})
            time.sleep(10)
        assert read(continuation/'result.json')['status'] == 'COMPLETED'
        # A result is written just before plotting/finishing; wait for GPU release.
        while process_alive(pid):
            time.sleep(2)
        for p, expected in plan['protected_checkpoints'].items():
            assert digest(ROOT/p) == expected
        scope = definitions()
        manifest = read(ROOT/'outputs/split_manifest.json')
        split_hash = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
        assert split_hash == read(ROOT/'runs/unet_gpu_warmstart100/result.json')['config']['split_sha256']
        data = {split: tuple(t.to(device) for t in load_partition(manifest, split)) for split in ['train', 'val']}
        results = []
        # Matched seed pairs, serialized on the single GPU.
        for seed in [2026, 2027, 2028]:
            for architecture in ['U-Net', 'U-Net++']:
                results.append(fit(architecture, seed, root, data, scope, runtime, split_hash))
        comparison = finish_campaign(root, results, manifest, scope, device)
        for p, expected in plan['protected_checkpoints'].items():
            assert digest(ROOT/p) == expected
        assert hashlib.sha256(json.dumps(read(ROOT/'outputs/split_manifest.json'), sort_keys=True).encode()).hexdigest() == split_hash
        atomic_json(root/'verification.json', {'status': 'PASS', 'completed_replications': 6,
                    'all_seeds': [2026, 2027, 2028], 'original_checkpoints_unchanged': True,
                    'split_sha256': split_hash, 'validation_locked_before_test': True,
                    'artifact_hashes': [r['best_weights_sha256'] for r in results]})
        atomic_json(root/'status.json', comparison)
        print(json.dumps(comparison, indent=2), flush=True)
    except BaseException as error:
        atomic_json(root/'status.json', {'status': 'FAILED', 'error_type': type(error).__name__,
                    'message': str(error), 'updated_utc': utc(), 'resume_command': 'python research/medvision/train_robustness_campaign.py --resume'})
        raise
    finally:
        if lock.exists() and read(lock).get('pid') == os.getpid():
            lock.unlink()


if __name__ == '__main__':
    main()
