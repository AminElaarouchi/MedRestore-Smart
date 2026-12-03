"""Create an UNEXECUTED GPU notebook from the existing study; never call training."""
import json
from pathlib import Path
import nbformat

ROOT=Path(__file__).resolve().parent
historical=nbformat.read(ROOT/'MedVision_Segmentation_Executed.ipynb',as_version=4)
chunks=(ROOT/'experiment_cells.py').read_text(encoding='utf-8').split('# %% ')[1:]
notes=[c.source for c in historical.cells if c.cell_type=='markdown' and c.source.startswith('## ') and 'training-budget-summary' not in c.metadata.get('tags',[])]
header='''# MedVision Smart - configuration GPU (non execute)

Selectionner le kernel **Python (MedVision GPU - RTX 2060)** dans Jupyter/VS Code.
Ce notebook est prepare pour CUDA et ne contient aucun resultat d'entrainement GPU.
Les resultats CPU executes restent dans MedVision_Segmentation_Executed.ipynb.

**Ne pas utiliser Run All tant que vous ne voulez pas lancer l'entrainement.**
Le script verify_gpu.py teste seulement un forward/backward synthetique sans pas d'optimiseur.

Ce notebook reprend le meme split, les memes modeles compacts et le budget20 par defaut.
Les cellules d'entrainement demarrent les six essais depuis zero; elles ne reprennent pas le checkpoint19.
Les limites du trainer100/150 epoques (resume, arret anticipe, scheduler, timeout) restent celles de audit/READINESS.md.

Les nouveaux resultats et poids vont dans runs/gpu-epochs20/, separement des fichiers CPU.
Le split canonique est verifie. Changer MEDVISION_RUN_NAME pour une nouvelle experience.
MEDVISION_BATCH_SIZE=16 par defaut; reduire a8 en cas de memoire insuffisante.

CUDA utilise des seeds et cudnn deterministe quand disponible, mais les gradients de resize bilineaire
ne garantissent pas la reproductibilite bit a bit. MEDVISION_DETERMINISM=warn_only conserve ces avertissements;
strict peut lever une erreur sur ces operations. Les scores GPU sont une nouvelle experience et ne doivent pas
etre presentes comme une reproduction exacte des metriques CPU. Aucune image ni masque n'est envoye a W&B.
'''
status_file=ROOT/'gpu_setup/status.json'
blocked=status_file.exists() and json.loads(status_file.read_text()).get('status')!='PASS'
if blocked:
    header='> STATUS: CUDA installation is pending free disk space. The CPU environment was restored. See GPU_SETUP.md. No GPU training cells have been executed.\n\n'+header
prefix='''import os
from pathlib import Path
study_root=Path.cwd()
if (study_root/'research/medvision').is_dir(): study_root=study_root/'research/medvision'
os.environ.setdefault('MEDVISION_DEVICE','cuda')
run_name=os.environ.get('MEDVISION_RUN_NAME','gpu-epochs20')
assert Path(run_name).name==run_name and run_name not in {'.','..'}, 'Use one directory name for MEDVISION_RUN_NAME'
os.environ.setdefault('MEDVISION_OUTPUT_DIR',str(study_root/'runs'/run_name/'outputs'))
os.environ.setdefault('MEDVISION_CHECKPOINT_DIR',str(study_root/'runs'/run_name/'checkpoints'))
'''
cells=[nbformat.v4.new_markdown_cell(header)]
for i,chunk in enumerate(chunks):
    title,code=chunk.split('\n',1)
    note=notes[i] if i<len(notes) else '## '+title
    cells += [nbformat.v4.new_markdown_cell(note),nbformat.v4.new_code_cell((prefix if i==0 else '')+code)]
notebook=nbformat.v4.new_notebook(cells=cells,metadata={'kernelspec':{'display_name':'Python (MedVision GPU - RTX 2060)','language':'python','name':'medvision-gpu'},'language_info':{'name':'python'}})
if blocked: notebook.metadata['gpu_setup_status']='blocked_disk_space'
path=ROOT/'MedVision_GPU_Ready.ipynb'
nbformat.write(notebook,path)
nbformat.validate(notebook)
assert all(c.execution_count is None and not c.outputs for c in notebook.cells if c.cell_type=='code')
print('Prepared GPU notebook; zero code cells executed:',path)
