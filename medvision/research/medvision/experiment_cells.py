# %% Configuration et reproductibilite
import os, sys, json, time, random, hashlib, csv, platform, copy
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from IPython.display import display, Markdown, Image as DisplayImage, HTML
import wandb

ROOT = Path.cwd()
if (ROOT / 'research/medvision').is_dir(): ROOT = ROOT / 'research/medvision'
sys.path.insert(0, str(ROOT))
from download_data import prepare
from gpu_runtime import configure_runtime
DEVICE, RUNTIME = configure_runtime()
OUT = Path(os.environ.get('MEDVISION_OUTPUT_DIR',str(ROOT/'outputs'))); OUT.mkdir(parents=True,exist_ok=True)
CKPT = Path(os.environ.get('MEDVISION_CHECKPOINT_DIR',str(ROOT/'checkpoints'))); CKPT.mkdir(parents=True,exist_ok=True)
SEED, SIZE = 2026, 128
EPOCHS = int(os.environ.get('MEDVISION_EPOCHS', '20'))
assert EPOCHS > 0
BATCH = RUNTIME['batch_size']
torch.set_num_threads(min(4, os.cpu_count() or 1))
def seed_all(seed=SEED):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if DEVICE.type=='cuda': torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True,warn_only=DEVICE.type=='cuda' and RUNTIME['determinism']=='warn_only_cuda')
seed_all()
ENV = {'python':sys.version, 'torch':torch.__version__, 'numpy':np.__version__,
       'device':str(DEVICE), 'platform':platform.platform(), 'threads':torch.get_num_threads(),
       'seed':SEED, 'resolution':SIZE, 'epochs_per_trial':EPOCHS, 'batch_size':BATCH,
       'experiment_id':f'epochs{EPOCHS}-seed{SEED}-{DEVICE.type}',
       'runtime':RUNTIME,
       'test_status':'Previously observed at five epochs; follow-up evaluation, not an independent confirmation'}
(OUT/'environment.json').write_text(json.dumps(ENV,indent=2))
(OUT/'history_progress.json').write_text('[]')
print(json.dumps(ENV,indent=2))
print('Budget exploratoire CPU; pas une evaluation de convergence ni une validation clinique.')

# %% Exploration, nettoyage et groupes avant le split
DATA = prepare()
paths = sorted((DATA/'images').glob('*'))
assert len(paths) == 1000, f'Expected official 1000 image release, got {len(paths)}'
records=[]; rejected=[]; hashes=[]; dhashes=[]; xs=[]; ys=[]
for p in paths:
    try:
        m=DATA/'masks'/p.name
        with Image.open(p) as im, Image.open(m) as mask:
            assert im.size == mask.size
            rgb=im.convert('RGB'); grey=rgb.convert('L').resize((9,8))
            a=np.array(grey); dh=int.from_bytes(np.packbits(a[:,1:] > a[:,:-1]).tobytes(),'big')
            pixel_hash=hashlib.sha256(rgb.tobytes()+str(rgb.size).encode()).hexdigest()
            x=np.array(rgb.resize((SIZE,SIZE),Image.Resampling.BILINEAR),dtype=np.float32)/255
            # JPEG masks may have compression greys: binarize at 128, then nearest resize.
            binary=Image.fromarray((np.array(mask.convert('L'))>=128).astype('uint8')*255)
            y=(np.array(binary.resize((SIZE,SIZE),Image.Resampling.NEAREST))>=128).astype(np.float32)
            assert y.sum()>0
            records.append({'id':p.stem,'width':rgb.width,'height':rgb.height,'foreground':float(y.mean()),'sha256':pixel_hash})
            hashes.append(pixel_hash); dhashes.append(dh); xs.append(x.transpose(2,0,1)); ys.append(y[None])
    except Exception as exc: rejected.append({'file':p.name,'reason':type(exc).__name__})
X=np.stack(xs); Y=np.stack(ys)
parent=list(range(len(records)))
def find(i):
    while parent[i]!=i: parent[i]=parent[parent[i]]; i=parent[i]
    return i
def union(i,j): parent[find(j)]=find(i)
near_pairs=[]
for i in range(len(records)):
    for j in range(i):
        if hashes[i]==hashes[j] or (dhashes[i]^dhashes[j]).bit_count()<=3:
            union(i,j); near_pairs.append([records[j]['id'],records[i]['id']])
groups=np.array([find(i) for i in range(len(records))])
unique=np.unique(groups); np.random.default_rng(SEED).shuffle(unique)
cuts=(int(.7*len(unique)),int(.85*len(unique)))
splits={name:np.flatnonzero(np.isin(groups,g)) for name,g in zip(['train','val','test'],np.split(unique,cuts))}
assert all(len(i)>0 for i in splits.values())
for a,b in [('train','val'),('train','test'),('val','test')]:
    assert set(groups[splits[a]]).isdisjoint(groups[splits[b]])
manifest={'seed':SEED,'method':'dHash<=3 connected components; group shuffled 70/15/15; no patient identifiers available',
          'ids':{k:[records[i]['id'] for i in v] for k,v in splits.items()},'records':records,'rejected':rejected,'near_pairs':near_pairs}
serialized=json.dumps(manifest,sort_keys=True)
split_hash=hashlib.sha256(serialized.encode()).hexdigest()
f=OUT/'split_manifest.json'
canonical_manifest=ROOT/'outputs/split_manifest.json'
if canonical_manifest.exists():
    assert json.loads(canonical_manifest.read_text())==manifest, 'The canonical experiment split changed.'
if f.exists(): assert json.loads(f.read_text())==manifest, 'Frozen split changed; investigate, do not overwrite silently.'
else: f.write_text(json.dumps(manifest,indent=2))
print('Accepted:',len(X),'Rejected:',len(rejected),'Groups:',len(unique),'Near/exact pairs:',len(near_pairs))
print('Partitions:',{k:len(v) for k,v in splits.items()},'Manifest SHA256:',split_hash)
print('Patient independence is NOT established. Perceptual grouping is only a leakage precaution.')
fig,axs=plt.subplots(1,3,figsize=(12,3))
axs[0].hist([r['width'] for r in records],bins=25); axs[0].set_title('Largeurs originales')
axs[1].hist([r['foreground'] for r in records],bins=25); axs[1].set_title('Fraction de premier plan')
axs[2].bar(splits.keys(),[len(v) for v in splits.values()]); axs[2].set_title('Partition figee par groupe')
fig.tight_layout(); fig.savefig(OUT/'exploration.png',dpi=150); plt.close(fig)
display(DisplayImage(filename=str(OUT/'exploration.png')))

# %% Architecture des quatre algorithmes
class Block(nn.Module):
    def __init__(self,cin,cout):
        super().__init__(); self.net=nn.Sequential(nn.Conv2d(cin,cout,3,padding=1),nn.ReLU(),nn.Conv2d(cout,cout,3,padding=1),nn.ReLU())
    def forward(self,x): return self.net(x)

class TinyFCN(nn.Module):
    def __init__(self,w=8):
        super().__init__(); self.net=nn.Sequential(nn.Conv2d(3,w,5,padding=2),nn.ReLU(),nn.Conv2d(w,w,3,padding=1),nn.ReLU(),nn.Conv2d(w,1,1))
    def forward(self,x): return self.net(x)

class UNet(nn.Module):
    def __init__(self,w=8):
        super().__init__(); c=[w,2*w,4*w,8*w]
        self.enc=nn.ModuleList([Block(3,c[0])]+[Block(c[i-1],c[i]) for i in range(1,4)])
        self.dec=nn.ModuleList([Block(c[i]+c[i+1],c[i]) for i in range(3)])
        self.head=nn.Conv2d(w,1,1)
    def forward(self,x):
        nodes=[]
        for i,b in enumerate(self.enc): x=b(x if i==0 else F.max_pool2d(x,2)); nodes.append(x)
        for i in (2,1,0): x=self.dec[i](torch.cat([nodes[i],F.interpolate(x,size=nodes[i].shape[-2:],mode='bilinear',align_corners=False)],1))
        return self.head(x)

class UNetPlusPlus(nn.Module):
    # X(i,j) concatenates X(i,0..j-1) and upsampled X(i+1,j-1).
    def __init__(self,w=8):
        super().__init__(); c=[w,2*w,4*w,8*w]; self.blocks=nn.ModuleDict()
        for i in range(4): self.blocks[f'{i}_0']=Block(3 if i==0 else c[i-1],c[i])
        for j in range(1,4):
            for i in range(4-j): self.blocks[f'{i}_{j}']=Block(j*c[i]+c[i+1],c[i])
        self.head=nn.Conv2d(w,1,1)
    def forward(self,x):
        n={}
        for i in range(4): n[i,0]=self.blocks[f'{i}_0'](x if i==0 else F.max_pool2d(n[i-1,0],2))
        for j in range(1,4):
            for i in range(4-j):
                up=F.interpolate(n[i+1,j-1],size=n[i,0].shape[-2:],mode='bilinear',align_corners=False)
                n[i,j]=self.blocks[f'{i}_{j}'](torch.cat([*[n[i,k] for k in range(j)],up],1))
        return self.head(n[0,3])

FACTORIES={'TinyFCN':TinyFCN,'U-Net':UNet,'U-Net++':UNetPlusPlus}
for name, factory in FACTORIES.items():
    model=factory(); z=model(torch.zeros(2,3,SIZE,SIZE))
    assert z.shape==(2,1,SIZE,SIZE)
    print(name,'output',tuple(z.shape),'trainable parameters',sum(p.numel() for p in model.parameters()))
print('Fourth algorithm: spatial foreground prior estimated on training masks only; no neural network.')

# %% Metriques et suivi W&B
def scores(prob,target,threshold=.5):
    pred=prob>=threshold; truth=target>=.5
    axes=tuple(range(1,pred.ndim))
    tp=(pred&truth).sum(axis=axes); fp=(pred&~truth).sum(axis=axes); fn=(~pred&truth).sum(axis=axes)
    return {'dice':(2*tp+1e-7)/(2*tp+fp+fn+1e-7), 'iou':(tp+1e-7)/(tp+fp+fn+1e-7),
            'precision':np.divide(tp,tp+fp,out=np.zeros_like(tp,dtype=float),where=(tp+fp)>0),
            'recall':np.divide(tp,tp+fn,out=np.zeros_like(tp,dtype=float),where=(tp+fn)>0)}
def loss_fn(logits,target,kind):
    bce=F.binary_cross_entropy_with_logits(logits,target)
    p=logits.sigmoid(); dims=(1,2,3)
    dice=1-((2*(p*target).sum(dims)+1)/(p.sum(dims)+target.sum(dims)+1)).mean()
    return bce if kind=='bce' else bce+dice
assert abs(scores(np.ones((1,1,4,4)),np.ones((1,1,4,4)))['dice'][0]-1)<1e-6
assert scores(np.zeros((1,1,4,4)),np.ones((1,1,4,4)))['dice'][0]<1e-6
assert scores(np.zeros((1,1,4,4)),np.ones((1,1,4,4)))['precision'][0]==0
RUN_URLS=[]; LOGGING=[]
def start_run(name,config):
    mode=os.environ.get('WANDB_MODE','online' if os.environ.get('WANDB_API_KEY') else 'offline')
    try:
        run=wandb.init(project='medvision-smart-segmentation',name=f'epochs{EPOCHS}-{DEVICE.type}-{name}',group=f'epochs{EPOCHS}-seed{SEED}-{DEVICE.type}',config={**ENV,**config,'split_sha256':split_hash},
                       mode=mode,dir=str(ROOT),settings=wandb.Settings(init_timeout=30,quiet=True,disable_git=True,save_code=False))
        if mode=='online': RUN_URLS.append(run.url)
        LOGGING.append({'name':name,'mode':mode})
        return run
    except Exception:
        print('W&B online indisponible; sauvegarde offline. Aucun secret affiche.')
        run=wandb.init(project='medvision-smart-segmentation',name=f'epochs{EPOCHS}-{DEVICE.type}-{name}',group=f'epochs{EPOCHS}-seed{SEED}-{DEVICE.type}',config={**ENV,**config},mode='offline',dir=str(ROOT))
        LOGGING.append({'name':name,'mode':'offline-fallback'}); return run

@torch.inference_mode()
def predict(model,indices):
    model.eval(); out=[]
    for start in range(0,len(indices),BATCH):
        out.append(model(torch.from_numpy(X[indices[start:start+BATCH]]).to(DEVICE)).sigmoid().cpu().numpy())
    return np.concatenate(out)

# %% Selection uniquement sur validation et apprentissage reel
# Two deliberately coupled candidates vary learning rate and loss; validation threshold is a third hyperparameter.
# This small search does not identify the independent effect of each hyperparameter.
CONFIGS=[{'lr':.001,'loss':'bce'},{'lr':.003,'loss':'bce_dice'}]
TRIALS=[]; SELECTED={}; HISTORY=[]
for name,factory in FACTORIES.items():
    for trial,cfg in enumerate(CONFIGS):
        seed_all(); model=factory().to(DEVICE); opt=torch.optim.Adam(model.parameters(),lr=cfg['lr'])
        run=start_run(f'{name}-trial{trial}',{'algorithm':name,**cfg})
        started=time.perf_counter(); best=-1; best_state=None; best_epoch=0
        for epoch in range(1,EPOCHS+1):
            model.train(); order=np.random.default_rng(SEED+epoch).permutation(splits['train']); total=0
            epoch_start=time.perf_counter(); grad_norm=0
            for start in range(0,len(order),BATCH):
                ids=order[start:start+BATCH]; xx=torch.from_numpy(X[ids]).to(DEVICE); yy=torch.from_numpy(Y[ids]).to(DEVICE)
                opt.zero_grad(set_to_none=True); logits=model(xx); loss=loss_fn(logits,yy,cfg['loss']); loss.backward()
                grad_norm=float(nn.utils.clip_grad_norm_(model.parameters(),1.0)); opt.step(); total+=float(loss.detach())*len(ids)
            pv=predict(model,splits['val']); vm=scores(pv,Y[splits['val']])
            vl=float(loss_fn(torch.from_numpy(np.log(np.clip(pv,1e-6,1-1e-6)/(1-np.clip(pv,1e-6,1-1e-6)))),torch.from_numpy(Y[splits['val']]),cfg['loss']))
            row={'algorithm':name,'trial':trial,'epoch':epoch,'epochs_budget':EPOCHS,'train_loss':total/len(order),'val_loss':vl,
                 'val_dice':float(vm['dice'].mean()),'val_iou':float(vm['iou'].mean()),'lr':cfg['lr'],
                 'gradient_norm_last_batch':grad_norm,'epoch_seconds':time.perf_counter()-epoch_start}
            HISTORY.append(row); run.log(row); print(name,trial,epoch,'train loss',round(row['train_loss'],4),'val Dice',round(row['val_dice'],4),flush=True)
            (OUT/'history_progress.json').write_text(json.dumps(HISTORY,indent=2))
            if row['val_dice']>best:
                best=row['val_dice']; best_epoch=epoch; best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
        elapsed=time.perf_counter()-started
        model.load_state_dict(best_state); pv=predict(model,splits['val'])
        threshold=max([.3,.5,.7],key=lambda t: scores(pv,Y[splits['val']],t)['dice'].mean())
        vd=float(scores(pv,Y[splits['val']],threshold)['dice'].mean())
        path=CKPT/f'{name.replace("+","plus")}-trial{trial}.pt'; torch.save(best_state,path)
        result={'algorithm':name,'trial':trial,**cfg,'threshold':threshold,'best_epoch':best_epoch,'val_dice':vd,'train_seconds':elapsed,'checkpoint':path.name}
        TRIALS.append(result); run.summary.update(result); run.finish()
    chosen=max([r for r in TRIALS if r['algorithm']==name],key=lambda r:r['val_dice'])
    SELECTED[name]=chosen
t0=time.perf_counter()
prior=Y[splits['train']].mean(axis=0,keepdims=True)
prior_threshold=max([.3,.5,.7],key=lambda t:scores(np.repeat(prior,len(splits['val']),0),Y[splits['val']],t)['dice'].mean())
SELECTED['SpatialPrior']={'algorithm':'SpatialPrior','threshold':prior_threshold,'val_dice':float(scores(np.repeat(prior,len(splits['val']),0),Y[splits['val']],prior_threshold)['dice'].mean()),'train_seconds':time.perf_counter()-t0}
RECOMMENDED=max(SELECTED,key=lambda name:SELECTED[name]['val_dice'])
(OUT/'selection.json').write_text(json.dumps({'selected':SELECTED,'recommended_before_test':RECOMMENDED,'trials':TRIALS},indent=2))
(OUT/'history.json').write_text(json.dumps(HISTORY,indent=2))
print('Selection figee avant test:',RECOMMENDED)
display(HTML('<pre>'+json.dumps(SELECTED,indent=2)+'</pre>'))

# %% Test final unique, temps et intervalles bootstrap
RESULTS=[]; TEST_PROBS={}; PER_IMAGE=[]
rng=np.random.default_rng(SEED); boot=rng.integers(0,len(splits['test']),size=(1000,len(splits['test'])))
for name,selected in SELECTED.items():
    if name=='SpatialPrior':
        t=time.perf_counter(); prob=np.repeat(prior,len(splits['test']),0); inference=(time.perf_counter()-t)*1000/len(prob)
        params=prior.size
    else:
        model=FACTORIES[name]().to(DEVICE)
        model.load_state_dict(torch.load(CKPT/selected['checkpoint'],map_location=DEVICE,weights_only=True)); model.eval()
        prob=predict(model,splits['test']); sample=torch.from_numpy(X[splits['test'][:1]]).to(DEVICE)
        with torch.inference_mode():
            for _ in range(10): model(sample)
            timings=[]
            for _ in range(50):
                if DEVICE.type=='cuda': torch.cuda.synchronize()
                t=time.perf_counter(); model(sample)
                if DEVICE.type=='cuda': torch.cuda.synchronize()
                timings.append((time.perf_counter()-t)*1000)
        inference=float(np.median(timings)); params=sum(p.numel() for p in model.parameters())
    TEST_PROBS[name]=prob; metrics=scores(prob,Y[splits['test']],selected['threshold'])
    low,high=np.quantile(metrics['dice'][boot].mean(axis=1),[.025,.975])
    row={'algorithm':name,**{k:float(v.mean()) for k,v in metrics.items()},'dice_ci_low':float(low),'dice_ci_high':float(high),
         'val_dice':selected['val_dice'],'threshold':selected['threshold'],'parameters':params,
         'selected_trial_train_s':selected['train_seconds'],'search_train_s':sum(r['train_seconds'] for r in TRIALS if r['algorithm']==name),
         'forward_median_ms':inference}
    RESULTS.append(row)
    for j,i in enumerate(splits['test']): PER_IMAGE.append({'algorithm':name,'id':records[i]['id'],**{k:float(v[j]) for k,v in metrics.items()}})
    run=start_run(f'{name}-heldout-evaluation',{'algorithm':name,'phase':'final_test','selection_frozen':True})
    run.log({'test/'+k:v for k,v in row.items() if isinstance(v,(float,int))}); run.finish()
for filename,rows in [('comparison.csv',RESULTS),('per_image_test.csv',PER_IMAGE),('trials.csv',TRIALS),('learning_curves.csv',HISTORY)]:
    with (OUT/filename).open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
(OUT/'results.json').write_text(json.dumps(RESULTS,indent=2))
(OUT/'wandb_status.json').write_text(json.dumps({'runs':LOGGING,'urls':RUN_URLS},indent=2))
header=list(RESULTS[0]); html='<table><tr>'+''.join('<th>'+k+'</th>' for k in header)+'</tr>'
for r in RESULTS: html+='<tr>'+''.join('<td>'+(f'{r[k]:.4f}' if isinstance(r[k],float) else str(r[k]))+'</td>' for k in header)+'</tr>'
display(HTML(html+'</table>'))
print('Dice/IoU/precision/recall: macro-moyenne par image; IC bootstrap image, pas patient.')
print('SpatialPrior timing includes array replication; neural times are batch-1 forward-only after warmup, excluding preprocessing.')
print('Test status:',ENV['test_status'])
paired=[]
recommended_dice=scores(TEST_PROBS[RECOMMENDED],Y[splits['test']],SELECTED[RECOMMENDED]['threshold'])['dice']
for name in SELECTED:
    if name==RECOMMENDED: continue
    difference=recommended_dice-scores(TEST_PROBS[name],Y[splits['test']],SELECTED[name]['threshold'])['dice']
    lower,upper=np.quantile(difference[boot].mean(axis=1),[.025,.975])
    paired.append({'selected':RECOMMENDED,'comparator':name,'mean_dice_difference':float(difference.mean()),
                   'ci95_low':float(lower),'ci95_high':float(upper),'resampling_unit':'image, not patient'})
(OUT/'paired_differences.json').write_text(json.dumps(paired,indent=2))
display(HTML('<pre>'+json.dumps(paired,indent=2)+'</pre>'))

# %% Courbes, comparaison et analyse des erreurs
fig,axs=plt.subplots(3,3,figsize=(13,10))
for i,name in enumerate(FACTORIES):
    for trial in range(len(CONFIGS)):
        h=[r for r in HISTORY if r['algorithm']==name and r['trial']==trial]
        epochs=[r['epoch'] for r in h]
        axs[i,0].plot(epochs,[r['train_loss'] for r in h],label=f'trial{trial} train')
        axs[i,0].plot(epochs,[r['val_loss'] for r in h],ls='--',label=f'trial{trial} val')
        axs[i,1].plot(epochs,[r['val_dice'] for r in h],label=f'trial{trial}')
        axs[i,2].plot(epochs,[r['val_iou'] for r in h],label=f'trial{trial}')
    for j,metric in enumerate(['Loss','Val Dice','Val IoU']): axs[i,j].set_title(name+' / '+metric); axs[i,j].legend(fontsize=7); axs[i,j].set_xlabel('Epoch')
fig.tight_layout(); fig.savefig(OUT/'learning_curves.png',dpi=150); plt.close(fig)
display(DisplayImage(filename=str(OUT/'learning_curves.png')))
fig,axs=plt.subplots(1,2,figsize=(10,4))
axs[0].bar([r['algorithm'] for r in RESULTS],[r['dice'] for r in RESULTS]); axs[0].set_ylim(0,1); axs[0].set_title('Test Dice (macro)')
axs[1].bar([r['algorithm'] for r in RESULTS],[r['forward_median_ms'] for r in RESULTS]); axs[1].set_title('Temps ms - voir protocole'); fig.tight_layout()
fig.savefig(OUT/'comparison.png',dpi=150); plt.close(fig); display(DisplayImage(filename=str(OUT/'comparison.png')))
metric=scores(TEST_PROBS[RECOMMENDED],Y[splits['test']],SELECTED[RECOMMENDED]['threshold'])['dice']
order=np.argsort(metric); chosen=[int(order[0]),int(order[len(order)//2]),int(order[-1])]
fig,axs=plt.subplots(3,6,figsize=(15,8))
for row,j in enumerate(chosen):
    i=splits['test'][j]; axs[row,0].imshow(X[i].transpose(1,2,0)); axs[row,0].set_title(records[i]['id'][:12])
    axs[row,1].imshow(Y[i,0],cmap='gray',vmin=0,vmax=1); axs[row,1].set_title('Reference')
    for col,name in enumerate(SELECTED,start=2):
        axs[row,col].imshow(TEST_PROBS[name][j,0]>=SELECTED[name]['threshold'],cmap='gray',vmin=0,vmax=1); axs[row,col].set_title(name)
    for ax in axs[row]: ax.axis('off')
fig.tight_layout(); fig.savefig(OUT/'error_analysis.png',dpi=150); plt.close(fig); display(DisplayImage(filename=str(OUT/'error_analysis.png')))
fig,axs=plt.subplots(1,3,figsize=(12,4))
for col,j in enumerate(chosen):
    i=splits['test'][j]; p=TEST_PROBS[RECOMMENDED][j,0]>=SELECTED[RECOMMENDED]['threshold']; y=Y[i,0]>.5
    overlay=np.zeros((SIZE,SIZE,3)); overlay[p&y]=[0,.7,0]; overlay[p&~y]=[1,0,0]; overlay[~p&y]=[0,.3,1]
    axs[col].imshow(overlay); axs[col].set_title(f'Dice={metric[j]:.3f}'); axs[col].axis('off')
fig.suptitle('Vert: vrai positif; rouge: faux positif; bleu: faux negatif'); fig.tight_layout()
fig.savefig(OUT/'error_maps.png',dpi=150); plt.close(fig); display(DisplayImage(filename=str(OUT/'error_maps.png')))
area=Y[splits['test']].mean((1,2,3)); strata=[]
for label,sel in [('small <10%',area<.1),('medium 10-30%',(area>=.1)&(area<.3)),('large >=30%',area>=.3)]:
    strata.append({'size':label,'n':int(sel.sum()),'dice':float(metric[sel].mean()) if sel.any() else None})
(OUT/'error_strata.json').write_text(json.dumps(strata,indent=2)); print('Analyse taille du polype:',strata)
exports=[]
for name in FACTORIES:
    selected=SELECTED[name]; file=CKPT/selected['checkpoint']
    exports.append({'algorithm':name,'checkpoint':file.name,'sha256':hashlib.sha256(file.read_bytes()).hexdigest(),
                    'architecture':'custom compact depth3 width8; no pretrained weights', 'input_shape':[1,3,SIZE,SIZE],
                    'normalization':'RGB uint8 /255; bilinear resize128; no mean/std', 'mask_threshold':selected['threshold'],
                    'split_sha256':split_hash,'training':selected,'seed':SEED,'environment':ENV,'approved_for_clinical_use':False})
(OUT/'model_manifests.json').write_text(json.dumps(exports,indent=2))
display(Markdown(f'### Choix fige avant test : **{RECOMMENDED}**\nMeilleure Dice de validation sous le meme budget. Le test sert uniquement au bilan final. '
                 f'Les resultats utilisent une seed et {EPOCHS} epoques par essai; la convergence et l\'independance patient ne sont pas etablies. '
                 'La premiere/mediane/derniere image montre les echecs, cas typiques et reussites sans choisir seulement de beaux exemples.'))
print('W&B runs:',json.dumps(LOGGING)); print('W&B URLs:',RUN_URLS)
