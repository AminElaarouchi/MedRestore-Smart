"""CUDA compatibility smoke test on synthetic tensors; no optimizer and no training epochs."""
import ast
import hashlib
import json
import platform
import time
import warnings
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from gpu_runtime import configure_runtime

ROOT=Path(__file__).resolve().parent

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
    protected=[*list((ROOT/'checkpoints').glob('*.pt')),ROOT/'MedVision_Segmentation_Executed.ipynb',
               *[p for p in (ROOT/'outputs').iterdir() if p.is_file()]]
    before={str(p.relative_to(ROOT)):sha(p) for p in protected}
    device,details=configure_runtime()
    assert device.type=='cuda', 'This smoke test requires the actual NVIDIA GPU'
    details.update(python=platform.python_version(),architecture_list=torch.cuda.get_arch_list())
    torch.manual_seed(2026); torch.cuda.manual_seed_all(2026)
    tree=ast.parse((ROOT/'experiment_cells.py').read_text(encoding='utf-8'))
    wanted={'Block','TinyFCN','UNet','UNetPlusPlus','loss_fn'}
    definitions=[n for n in tree.body if isinstance(n,(ast.ClassDef,ast.FunctionDef)) and n.name in wanted]
    assert {n.name for n in definitions}==wanted
    scope={'torch':torch,'nn':nn,'F':F,'np':np}
    exec(compile(ast.Module(body=definitions,type_ignores=[]),'<model-definitions-only>','exec'),scope)
    probes=[]; warning_messages=[]
    for name in ['TinyFCN','UNet','UNetPlusPlus']:
        model=scope[name]().to(device).eval()
        before_parameters={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
        torch.cuda.reset_peak_memory_stats(device)
        x=torch.rand((16,3,128,128),device=device)
        target=(torch.rand((16,1,128,128),device=device)>.5).float()
        torch.cuda.synchronize(); start=time.perf_counter()
        with warnings.catch_warnings(record=True) as captured:
            warnings.simplefilter('always')
            logits=model(x)
            loss=scope['loss_fn'](logits,target,'bce_dice')
            loss.backward() # Gradient-path check only. No optimizer exists and no weights are updated.
        torch.cuda.synchronize()
        assert logits.device.type=='cuda' and logits.shape==target.shape
        assert torch.isfinite(loss) and torch.isfinite(logits).all()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
        assert all(torch.equal(before_parameters[k],v.detach().cpu()) for k,v in model.state_dict().items())
        warning_messages.extend(str(w.message) for w in captured)
        probes.append({'model':name,'shape':list(logits.shape),'batch':16,'gradient_path_finite':True,
                       'weights_unchanged':True,'optimizer_steps':0,'synthetic_probe_seconds':time.perf_counter()-start,
                       'peak_allocated_mib':torch.cuda.max_memory_allocated(device)/1024**2})
        del model,x,target,logits,loss
        torch.cuda.empty_cache()
    recommendation=json.loads((ROOT/'outputs/recommended_model.json').read_text())
    checkpoint=ROOT/'checkpoints'/recommendation['checkpoint']
    assert sha(checkpoint)==recommendation['sha256']
    state=torch.load(checkpoint,map_location='cpu',weights_only=True)
    cpu=scope['UNet']().eval(); cpu.load_state_dict(state,strict=True)
    gpu=scope['UNet']().to(device).eval(); gpu.load_state_dict(state,strict=True)
    sample=torch.rand((2,3,128,128))
    with torch.inference_mode():
        reference=cpu(sample)
        prediction=gpu(sample.to(device)).cpu()
    maximum_error=float((reference-prediction).abs().max())
    assert torch.allclose(reference,prediction,atol=1e-4,rtol=1e-4), 'CPU/CUDA checkpoint outputs differ beyond smoke-test tolerance'
    after={str(p.relative_to(ROOT)):sha(p) for p in protected}
    assert before==after
    result={'status':'PASS','runtime':details,'models':probes,'checkpoint_cpu_cuda_max_abs_logit_difference':maximum_error,
            'historical_artifacts_unchanged':before==after,'training_epochs_started':0,'optimizer_steps':0,
            'warnings':sorted(set(warning_messages)),
            'test_scope':'Synthetic forward/backward compatibility and frozen checkpoint inference only; not a GPU training benchmark.'}
    folder=ROOT/'gpu_setup'; folder.mkdir(exist_ok=True)
    (folder/'verification.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2))

if __name__=='__main__':
    main()
