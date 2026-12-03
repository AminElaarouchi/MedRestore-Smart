"""Build the teaching notebook with visible code, then execute it using its own environment."""
from pathlib import Path
import json, os, sys
import nbformat
from nbclient import NotebookClient
from jupyter_client.kernelspec import KernelSpecManager
from jupyter_client import AsyncKernelManager

ROOT=Path(__file__).resolve().parent
intro='''# MedVision Smart - segmentation biomedicale (Kvasir-SEG)

Notebook comparatif **execute avec des donnees reelles**. Sujet 3.7 des nouvelles images: U-Net et U-Net++.
Cette experience est distincte de l'architecture MedRestore (debruitage) conservee dans le depot.

## Objectif et protocole fixe avant test
Comparer quatre algorithmes: **prior spatial**, **TinyFCN**, **U-Net**, **U-Net++ compact**.
Donnees autorisees: Kvasir-SEG, 1000 images et masques. Aucun autre dataset ni poids preentraines.
Redimensionnement RGB 128x128, valeurs [0,1], masques binaires et interpolation nearest-neighbor.
Split par groupes d'images exactes/proches, seed 2026, environ 70/15/15. Aucun identifiant patient disponible:
ce split ne peut pas garantir l'independance patient et ne remplace pas une evaluation externe.

Deux candidats couples (lr=0.001/BCE; lr=0.003/BCE+Dice), 20 epoques chacun par reseau,
puis seuil parmi 0.3/0.5/0.7 choisi sur validation. Meme nombre d'epoques et memes partitions.
L'etude ajuste donc lr, fonction de perte et seuil; elle n'isole pas leurs effets independants.
Le choix de l'algorithme est fige sur Dice de validation avant toute lecture du test.
Cette extension a 20 epoques est demandee apres consultation des resultats a cinq epoques.
Le test a donc deja ete observe: il sert de comparaison de suivi, et non de confirmation totalement independante.
La selection a 20 epoques utilise exclusivement la validation, sans modifier split, architectures ni candidats.
Pour une etude plus longue, definir MEDVISION_EPOCHS avant execution; les resultats de ce notebook indiquent le budget effectivement utilise.

## Lire et reexecuter
Installer requirements.txt dans un environnement Python3.12 avec PyTorch CPU ou CUDA, puis ouvrir ce notebook
depuis ce dossier. Les cellules affichent leurs propres sorties. Les fichiers CSV/JSON et PNG vont dans outputs/;
les checkpoints sont locaux dans checkpoints/ et exclus de Git. La cle W&B vient exclusivement de WANDB_API_KEY,
jamais du notebook. WANDB_MODE=offline permet une execution sans compte; les runs peuvent ensuite etre synchronises.
Seuls hyperparametres et mesures sont envoyes a W&B, aucune image ni masque.

Dice=2TP/(2TP+FP+FN); IoU=TP/(TP+FP+FN). Macro-moyenne par image, seuil fixe par validation.
Precision/rappel sont calcules au niveau pixel puis moyennes par image. La precision vaut0 lorsqu'aucun pixel
n'est predit positif (zero_division=0). mAP concerne la detection/segmentation d'instances, absente ici;
accuracy/ROC de classification ne constituent pas le critere principal de ce sujet.

Source et conditions: https://datasets.simula.no/kvasir-seg/ (recherche/enseignement; pas d'usage commercial sans permission).
Reference: Jha et al., *Kvasir-SEG: A Segmented Polyp Dataset*, MMM2020, https://arxiv.org/abs/1911.07069.
U-Net: https://arxiv.org/abs/1505.04597. U-Net++: https://arxiv.org/abs/1807.10165.
Les implementations ci-dessous sont compactes, sans preentrainement et sans deep supervision; elles ne reproduisent pas les scores des articles.
'''
notes=[
 'Les seeds, versions et materiel sont affiches. CUDA est optionnel; le run livre utilise le materiel effectivement detecte.',
 'Nettoyage: appariement nom image/masque, decodage complet, dimensions concordantes, masque non vide; rejet journalise. Les masques JPEG sont binarises avant le resize. Les composantes connexes de hash perceptuel restent dans une seule partition. Le manifeste est ecrit une fois puis compare a chaque reexecution.',
 'Le prior estime P(pixel=polype) sur les seuls masques train: baseline facile a battre mais informative sur le biais spatial. TinyFCN utilise uniquement des convolutions locales. U-Net a trois descentes et des skip connections. U-Net++ ajoute les noeuds imbriques et concatenations denses X(i,j). Les logits sont [N,1,128,128], sigmoid pour les probabilites.',
 'La perte est BCE ou BCE + (1-soft Dice), avec lissage1. Adam, batch16, gradient clipping1. W&B suit pertes train/val, Dice/IoU validation, lr, temps/epoque et norme de gradient. Une panne du service preserve des runs offline; le mode reel est affiche.',
 'Le test est inaccessible pendant cette selection. Chaque reseau recoit les memes mini-batches deterministes et le meme budget. Le meilleur checkpoint de chaque essai est choisi sur Dice val a seuil0.5, puis le seuil final est calibre uniquement sur validation.',
 'Une fois les choix figes, une seule evaluation sur le test pour chaque algorithme. Les IC95% sont des bootstrap par image (1000 reechantillonnages, seed fixe), pas des IC patients. Les temps de recherche et d\'entrainement du candidat retenu sont distincts. Mesure reseaux: 10 warmups, 50 forwards batch1, mediane, sans preprocessing; le prior mesure une replication de carte et n\'a pas la meme operation de calcul.',
 'Les courbes montrent toutes les epoques, pas seulement le meilleur checkpoint. Les cas visualises sont le pire, le median et le meilleur Dice du modele retenu. Les cartes distinguent FP et FN; l\'analyse par taille signale des erreurs sur petits polypes. Le resultat clinique et la generalisation patient restent inconnus.'
]
cells=[nbformat.v4.new_markdown_cell(intro)]
chunks=(ROOT/'experiment_cells.py').read_text(encoding='utf-8').split('# %% ')[1:]
for chunk,note in zip(chunks,notes):
    title,code=chunk.split('\n',1)
    cells.extend([nbformat.v4.new_markdown_cell('## '+title+'\n\n'+note),nbformat.v4.new_code_cell(code)])
nb=nbformat.v4.new_notebook(cells=cells,metadata={'kernelspec':{'display_name':'Python (MedVision)','language':'python','name':'medvision-local'},'language_info':{'name':'python','version':'3.12'}})
path=ROOT/'MedVision_Segmentation_Executed.ipynb'
nbformat.write(nb,path)
kernelroot=ROOT/'.kernels'; spec=kernelroot/'medvision-local'; spec.mkdir(parents=True,exist_ok=True)
(spec/'kernel.json').write_text(json.dumps({'argv':[sys.executable,'-m','ipykernel_launcher','-f','{connection_file}'],'display_name':'MedVision local','language':'python'}))
manager=KernelSpecManager(kernel_dirs=[str(kernelroot)])
km=AsyncKernelManager(kernel_name='medvision-local',kernel_spec_manager=manager)
client=NotebookClient(nb,timeout=7200,kernel_name='medvision-local',resources={'metadata':{'path':str(ROOT)}},km=km)
def save_cell(cell,cell_index,**kwargs):
    nbformat.write(nb,path)
client.on_cell_executed=save_cell
try:
    client.execute()
finally:
    nbformat.write(nb,path)
print('Executed notebook saved:',path)
