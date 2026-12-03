"""Single-model CUDA warm start with validation safeguards and resumable checkpoints."""
import argparse, ast, hashlib, json, os, random, time
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F
from gpu_runtime import configure_runtime

ROOT=Path(__file__).resolve().parent

def atomic_json(path,value):
    temporary=path.with_suffix('.tmp'); temporary.write_text(json.dumps(value,indent=2)); temporary.replace(path)

def save(path,value):
    temporary=path.with_suffix('.tmp'); torch.save(value,temporary); temporary.replace(path)

def load_resume(path,device):
    # Earlier locally produced checkpoints contain PyTorch's string-like version type.
    # Allow only this known SDK type while keeping weights_only deserialization enabled.
    with torch.serialization.safe_globals([torch.torch_version.TorchVersion]):
        return torch.load(path,map_location=device,weights_only=True)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--max-epochs',type=int,default=100)
    parser.add_argument('--run-dir',type=Path,default=ROOT/'runs/unet_gpu_warmstart100')
    parser.add_argument('--resume',action='store_true')
    args=parser.parse_args(); run_dir=args.run_dir.resolve()
    assert args.max_epochs>0
    if (run_dir/'config.json').exists() and not args.resume: raise RuntimeError('Existing run; use --resume or another directory')
    run_dir.mkdir(parents=True,exist_ok=True)
    device,runtime=configure_runtime(); assert device.type=='cuda'
    torch.set_num_threads(4); random.seed(2026); np.random.seed(2026); torch.manual_seed(2026); torch.cuda.manual_seed_all(2026)
    manifest=json.loads((ROOT/'outputs/split_manifest.json').read_text())
    original=json.loads((ROOT/'outputs/recommended_model.json').read_text())
    origin=ROOT/'checkpoints'/original['checkpoint']
    assert hashlib.sha256(origin.read_bytes()).hexdigest()==original['sha256']
    tree=ast.parse((ROOT/'experiment_cells.py').read_text(encoding='utf-8'))
    names={'Block','UNet','scores','loss_fn'}
    nodes=[n for n in tree.body if isinstance(n,(ast.ClassDef,ast.FunctionDef)) and n.name in names]
    scope={'torch':torch,'nn':nn,'F':F,'np':np}
    exec(compile(ast.Module(body=nodes,type_ignores=[]),'<existing-model-definitions>','exec'),scope)
    model=scope['UNet']().to(device)
    model.load_state_dict(torch.load(origin,map_location='cpu',weights_only=True))
    optimizer=torch.optim.Adam(model.parameters(),lr=3e-4,weight_decay=1e-5)
    scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer,mode='max',factor=.5,patience=5,min_lr=1e-6)
    config={'model':'U-Net','runtime':runtime,'max_additional_epochs':args.max_epochs,'warm_start_epoch':19,
            'warm_start_sha256':original['sha256'],'optimizer':'Adam (new at warm start)','initial_lr':3e-4,
            'weight_decay':1e-5,'loss':'BCE+Dice','batch_size':16,'seed':2026,'threshold':.3,
            'early_stopping_patience':15,'early_stopping_min_delta':.001,
            'scheduler':'ReduceLROnPlateau(max,factor=.5,patience=5,min_lr=1e-6)',
            'augmentation':'train-only horizontal/vertical flips and rotations by multiples of90; image/mask together',
            'split_sha256':hashlib.sha256(json.dumps(manifest,sort_keys=True).encode()).hexdigest(),
            'test_status':'Previously observed test; final follow-up only, never used for stopping or selection'}
    config=json.loads(json.dumps(config))
    if args.resume:
        previous=json.loads((run_dir/'config.json').read_text())
        assert previous['split_sha256']==config['split_sha256'] and previous['warm_start_sha256']==config['warm_start_sha256']
    atomic_json(run_dir/'config.json',config)
    records={r['id']:r for r in manifest['records']}
    def load(split):
        xs=[]; ys=[]
        for identity in manifest['ids'][split]:
            record=records[identity]; p=next((ROOT/'data/Kvasir-SEG/images').glob(identity+'.*'))
            with Image.open(p) as image,Image.open(ROOT/'data/Kvasir-SEG/masks'/p.name) as mask:
                rgb=image.convert('RGB'); assert image.size==mask.size
                assert hashlib.sha256(rgb.tobytes()+str(rgb.size).encode()).hexdigest()==record['sha256']
                xs.append(np.asarray(rgb.resize((128,128),Image.Resampling.BILINEAR),dtype=np.float32).transpose(2,0,1)/255)
                binary=Image.fromarray((np.asarray(mask.convert('L'))>=128).astype('uint8')*255)
                ys.append((np.asarray(binary.resize((128,128),Image.Resampling.NEAREST))>=128).astype('float32')[None])
        return torch.from_numpy(np.stack(xs)),torch.from_numpy(np.stack(ys))
    train_x,train_y=load('train'); val_x,val_y=load('val')
    @torch.inference_mode()
    def evaluate(x,y):
        model.eval(); losses=[]; metrics={k:[] for k in ['dice','iou','precision','recall']}
        for start in range(0,len(x),16):
            xx=x[start:start+16].to(device); yy=y[start:start+16].to(device)
            logits=model(xx); losses.append((float(scope['loss_fn'](logits,yy,'bce_dice')),len(xx)))
            for k,v in scope['scores'](logits.sigmoid().cpu().numpy(),yy.cpu().numpy(),.3).items(): metrics[k].extend(v.tolist())
        return {'loss':sum(a*n for a,n in losses)/len(x),**{k:float(np.mean(v)) for k,v in metrics.items()}}
    history=[]; first_epoch=1; stale=0; best_epoch=0
    initial=evaluate(val_x,val_y); best=initial['dice']; stop_reference=best
    if args.resume:
        state=load_resume(run_dir/'last_resume.pt',device)
        model.load_state_dict(state['model']); optimizer.load_state_dict(state['optimizer']); scheduler.load_state_dict(state['scheduler'])
        history=state['history']; first_epoch=state['epoch']+1; best=state['best']; best_epoch=state['best_epoch']; stale=state['stale']; stop_reference=state['stop_reference']
        random.setstate(state['python_rng']); np.random.set_state((state['numpy_rng'][0],np.array(state['numpy_rng'][1],dtype='uint32'),*state['numpy_rng'][2:]))
        torch.set_rng_state(state['torch_rng'].cpu()); torch.cuda.set_rng_state_all([v.cpu() for v in state['cuda_rng']])
    else:
        save(run_dir/'best_weights.pt',{k:v.cpu().clone() for k,v in model.state_dict().items()})
        atomic_json(run_dir/'initial_validation.json',initial)
    import wandb
    mode='online' if os.environ.get('WANDB_API_KEY') else 'offline'
    try:
        tracking=wandb.init(project='medvision-smart-segmentation',group='unet-gpu-warmstart100',name=run_dir.name,
                            mode=mode,dir=str(run_dir),config=config,settings=wandb.Settings(init_timeout=30,disable_git=True,save_code=False))
    except Exception:
        tracking=wandb.init(project='medvision-smart-segmentation',mode='offline',dir=str(run_dir),config=config)
        mode='offline-fallback'
    atomic_json(run_dir/'status.json',{'status':'RUNNING','wandb_mode':mode,'wandb_url':tracking.url if mode=='online' else None,'epoch':first_epoch-1})
    start_time=time.perf_counter(); reason='maximum_epoch_budget'
    for epoch in range(first_epoch,args.max_epochs+1):
        model.train(); order=np.random.default_rng(2026+epoch).permutation(len(train_x)); loss_sum=0; epoch_start=time.perf_counter()
        for start in range(0,len(order),16):
            indices=order[start:start+16]; xx=train_x[indices].clone(); yy=train_y[indices].clone()
            for j in range(len(xx)):
                if random.random()<.5: xx[j]=xx[j].flip(-1); yy[j]=yy[j].flip(-1)
                if random.random()<.5: xx[j]=xx[j].flip(-2); yy[j]=yy[j].flip(-2)
                k=random.randrange(4); xx[j]=torch.rot90(xx[j],k,(-2,-1)); yy[j]=torch.rot90(yy[j],k,(-2,-1))
            xx=xx.to(device); yy=yy.to(device)
            optimizer.zero_grad(set_to_none=True); loss=scope['loss_fn'](model(xx),yy,'bce_dice')
            assert torch.isfinite(loss); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(),1.0); optimizer.step()
            loss_sum+=float(loss.detach())*len(indices)
        train=evaluate(train_x,train_y); val=evaluate(val_x,val_y)
        row={'epoch':epoch,'training_augmented_loss':loss_sum/len(train_x),'train_loss':train['loss'],
             'val_loss':val['loss'],'train_dice':train['dice'],'val_dice':val['dice'],'val_iou':val['iou'],
             'train_val_gap':train['dice']-val['dice'],'lr_used':optimizer.param_groups[0]['lr'],
             'epoch_seconds':time.perf_counter()-epoch_start}
        history.append(row)
        if val['dice']>best:
            best=val['dice']; best_epoch=epoch
            save(run_dir/'best_weights.pt',{k:v.cpu().clone() for k,v in model.state_dict().items()})
        if val['dice']>stop_reference+.001: stop_reference=val['dice']; stale=0
        else: stale+=1
        scheduler.step(val['dice'])
        rng=np.random.get_state()
        save(run_dir/'last_resume.pt',{'model':model.state_dict(),'optimizer':optimizer.state_dict(),'scheduler':scheduler.state_dict(),
             'epoch':epoch,'best':best,'best_epoch':best_epoch,'stop_reference':stop_reference,'stale':stale,'history':history,
             'python_rng':random.getstate(),'numpy_rng':(rng[0],rng[1].tolist(),*rng[2:]),'torch_rng':torch.get_rng_state(),
             'cuda_rng':torch.cuda.get_rng_state_all(),'config':config})
        atomic_json(run_dir/'history.json',history); tracking.log(row,step=epoch)
        atomic_json(run_dir/'status.json',{'status':'RUNNING','epoch':epoch,'best_epoch':best_epoch,'best_val_dice':best,
                    'early_stop_counter':stale,'wandb_mode':mode,'wandb_url':tracking.url if mode=='online' else None})
        print(json.dumps(row),flush=True)
        if stale>=15: reason='validation_early_stopping'; break
    model.load_state_dict(torch.load(run_dir/'best_weights.pt',map_location=device,weights_only=True))
    final_train=evaluate(train_x,train_y); final_val=evaluate(val_x,val_y)
    test_x,test_y=load('test'); final_test=evaluate(test_x,test_y)
    assert hashlib.sha256(origin.read_bytes()).hexdigest()==original['sha256']
    result={'status':'COMPLETED','stop_reason':reason,'additional_epochs_completed':len(history),
            'best_additional_epoch':best_epoch,'initial_validation':initial,'best_train':final_train,'best_validation':final_val,
            'followup_test':final_test,'best_weights_sha256':hashlib.sha256((run_dir/'best_weights.pt').read_bytes()).hexdigest(),
            'original_checkpoint_unchanged':True,'elapsed_training_seconds':time.perf_counter()-start_time,
            'wandb_mode':mode,'wandb_url':tracking.url if mode=='online' else None,'config':config}
    atomic_json(run_dir/'result.json',result); atomic_json(run_dir/'status.json',result)
    tracking.summary.update({'best_val_dice':best,'best_additional_epoch':best_epoch,'test_dice':final_test['dice'],'stop_reason':reason}); tracking.finish()
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axs=plt.subplots(1,2,figsize=(11,4))
    for key in ['train_loss','val_loss']: axs[0].plot([r['epoch'] for r in history],[r[key] for r in history],label=key)
    for key in ['train_dice','val_dice']: axs[1].plot([r['epoch'] for r in history],[r[key] for r in history],label=key)
    for ax in axs: ax.legend(); ax.set_xlabel('Additional GPU epoch'); ax.axvline(best_epoch,ls=':',color='grey')
    fig.tight_layout(); fig.savefig(run_dir/'learning_curves.png',dpi=160); plt.close(fig)
    print(json.dumps(result,indent=2),flush=True)

if __name__=='__main__':
    main()
