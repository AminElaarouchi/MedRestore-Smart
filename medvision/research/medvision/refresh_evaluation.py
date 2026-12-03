"""Recompute final metrics from frozen checkpoints, preserving real training cell outputs.

Used for the explicit empty-prediction precision convention correction; no tuning or retraining.
"""
from pathlib import Path
import json, sys
import nbformat
from nbclient import NotebookClient
from jupyter_client import AsyncKernelManager
from jupyter_client.kernelspec import KernelSpecManager

ROOT=Path(__file__).resolve().parent
path=ROOT/'MedVision_Segmentation_Executed.ipynb'
master=nbformat.read(path,as_version=4)
chunks=(ROOT/'experiment_cells.py').read_text(encoding='utf-8').split('# %% ')[1:]
code_indices=[i for i,c in enumerate(master.cells) if c.cell_type=='code']
for idx,chunk in zip(code_indices,chunks): master.cells[idx].source=chunk.split('\n',1)[1]
restore='''
selected=json.loads((OUT/'selection.json').read_text())
SELECTED=selected['selected']; TRIALS=selected['trials']; RECOMMENDED=selected['recommended_before_test']
HISTORY=json.loads((OUT/'history.json').read_text()); prior=Y[splits['train']].mean(axis=0,keepdims=True)
CONFIGS=[{'lr':.001,'loss':'bce'},{'lr':.003,'loss':'bce_dice'}]
old=json.loads((OUT/'wandb_status.json').read_text()); RUN_URLS=old['urls']; LOGGING=old['runs']
print('Recompute only final metrics with empty precision=0; frozen selections and checkpoints unchanged.')
'''
temporary=nbformat.v4.new_notebook(cells=[*[nbformat.v4.new_code_cell(master.cells[i].source) for i in code_indices[:4]],nbformat.v4.new_code_cell(restore),*[nbformat.v4.new_code_cell(master.cells[i].source) for i in code_indices[5:]]])
km=AsyncKernelManager(kernel_name='medvision-local',kernel_spec_manager=KernelSpecManager(kernel_dirs=[str(ROOT/'.kernels')]))
client=NotebookClient(temporary,timeout=7200,resources={'metadata':{'path':str(ROOT)}},km=km)
client.execute()
for j,idx in enumerate(code_indices):
    if j!=4:
        master.cells[idx].outputs=temporary.cells[j].outputs
        master.cells[idx].execution_count=j+1
master.metadata['metric_correction']='Empty prediction precision is 0; final evaluation recomputed from frozen checkpoints without tuning.'
nbformat.write(master,path)
print('Final evaluation refreshed; original training outputs retained.')
