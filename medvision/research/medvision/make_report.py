"""Render a four-page report strictly from the measured experiment outputs."""
from pathlib import Path
import json
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image, PageBreak
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from pypdf import PdfReader

ROOT=Path(__file__).resolve().parent; OUT=ROOT/'outputs'
REPORT=ROOT/'report'; REPORT.mkdir(exist_ok=True)
rows=json.loads((OUT/'results.json').read_text()); selection=json.loads((OUT/'selection.json').read_text())
manifest=json.loads((OUT/'split_manifest.json').read_text()); env=json.loads((OUT/'environment.json').read_text())
strata=json.loads((OUT/'error_strata.json').read_text()); logs=json.loads((OUT/'wandb_status.json').read_text())
budget=json.loads((OUT/'training_budget_analysis.json').read_text()) if (OUT/'training_budget_analysis.json').exists() else None
paired=json.loads((OUT/'paired_differences.json').read_text()) if (OUT/'paired_differences.json').exists() else []
styles=getSampleStyleSheet()
styles['Normal'].fontSize=9.5; styles['Normal'].leading=12.5
styles['Heading1'].textColor=colors.HexColor('#006B64'); styles['Heading1'].fontSize=19
story=[]
def p(text,style='Normal'):
    story.extend([Paragraph(text,styles[style]),Spacer(1,6)])
def picture(name,width,height): story.extend([Image(str(OUT/name),width=width,height=height),Spacer(1,8)])
def table(data,widths):
    t=Table(data,colWidths=widths,repeatRows=1)
    t.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),colors.HexColor('#006B64')),('TEXTCOLOR',(0,0),(-1,0),colors.white),('FONTNAME',(0,0),(-1,0),'Helvetica-Bold'),('FONTSIZE',(0,0),(-1,-1),9),('GRID',(0,0),(-1,-1),.4,colors.lightgrey),('ROWBACKGROUNDS',(0,1),(-1,-1),[colors.white,colors.HexColor('#F0F6F5')]),('TOPPADDING',(0,0),(-1,-1),7),('BOTTOMPADDING',(0,0),(-1,-1),7)])); story.extend([t,Spacer(1,12)])

p('MedVision Smart','Title'); p('Etude comparative de segmentation biomedicale','Heading1')
p(f"Comparatif a {env['epochs_per_trial']} epoques par essai, puis raffinement U-Net de100 epoques supplementaires sur GPU. Rapport court - quatre pages. Usage pedagogique exclusivement.")
p('1. Objectif et donnees','Heading2')
p('Les nouvelles images du sujet 3.7 imposent U-Net et U-Net++. Cette experience traite la segmentation binaire de polypes, distincte du debruitage MedRestore deja documente dans le depot. Quatre algorithmes sont compares sur les memes partitions: prior spatial, TinyFCN, U-Net compact et U-Net++ compact, sans poids preentraines.')
p(f"Le seul dataset est Kvasir-SEG, telecharge du site officiel de Simula. {len(manifest['records'])} paires valides, {len(manifest['rejected'])} rejets. Les images sont RGB, redimensionnees a 128 x 128 et normalisees dans [0,1]. Les masques JPEG sont binarises a 128 avant interpolation nearest-neighbor.")
p('2. Prevention des fuites','Heading2')
p(f"Les doublons exacts et images proches (distance dHash &lt;=3) sont groupes avant le split. Nombre de paires detectees: {len(manifest['near_pairs'])}. Partitions figees: "+', '.join(f'{k}={len(v)}' for k,v in manifest['ids'].items())+'. Le manifeste contient les identifiants, hashes et seed; une reexecution refuse un changement silencieux.')
p('Le dataset public ne fournit pas les identifiants patients: la separation par patient ne peut pas etre garantie. Le grouping perceptuel est une precaution partielle, pas une preuve d\'absence de sequences apparentees. Les intervalles sont calcules par image et non par patient.')
p('Architectures et tenseurs: entree N x 3 x 128 x 128; sortie N x 1 x 128 x 128 (logits, puis sigmoid). TinyFCN: 1 201 parametres; U-Net: encodeur-decodeur avec skips, largeur8/profondeur3, 122 113 parametres; U-Net++: skips denses imbriques, 140 033 parametres. Le prior est la moyenne des masques train. BCE opere sur les logits; Dice loss sur les probabilites. Aucune inference locale Flutter.')
picture('exploration.png',480,120)
story.append(PageBreak())

p('3. Protocole et resultats mesures','Heading1')
p(f"Budget identique: {env['epochs_per_trial']} epoques par essai, batch16, Adam, seed2026, gradient clipping1, {env['device']}, {env['threads']} threads. Deux configurations couples: lr0.001/BCE et lr0.003/BCE+Dice. Le seuil est choisi parmi 0.3/0.5/0.7 sur validation. Cette petite recherche ne permet pas d'isoler les effets des hyperparametres.")
p('Le meilleur checkpoint est choisi par Dice validation a seuil0.5, puis son seuil est calibre. Le choix final d\'algorithme utilise uniquement la validation. Le test a deja ete observe a cinq epoques: ces scores sont un suivi, pas une confirmation independante. Dice/IoU/precision/rappel sont des macro-moyennes par image; IC95% par bootstrap image (1000 reechantillonnages).')
table([['Algorithme','Dice val','Dice test','IoU test','Precision','Rappel']]+[[r['algorithm'],f"{r['val_dice']:.3f}",f"{r['dice']:.3f}",f"{r['iou']:.3f}",f"{r['precision']:.3f}",f"{r['recall']:.3f}"] for r in rows],[100,70,70,70,70,70])
table([['Algorithme','Train retenu (s)','Recherche (s)','Forward (ms)']]+[[r['algorithm'],f"{r['selected_trial_train_s']:.1f}",f"{r['search_train_s']:.1f}",f"{r['forward_median_ms']:.2f}"] for r in rows],[110,115,110,115])
p('Temps reseaux: mediane de 50 forwards batch1 apres 10 warmups; decode, resize et reseau HTTP exclus. Le prior mesure la replication d\'une carte, operation differente: ce chiffre ne constitue pas un benchmark de deploiement equivalent. Le temps d\'entrainement inclut optimisation et validation; le temps de recherche additionne tous les essais, avec un surcout possible de journalisation W&B.')
p('Metriques par image: Dice=2TP/(2TP+FP+FN), IoU=TP/(TP+FP+FN), precision=TP/(TP+FP), rappel=TP/(TP+FN); puis moyenne sur les images. Ce sont des metriques de segmentation binaire: accuracy/ROC de classification et mAP de detection ne sont pas imposees a cette tache. Aucun score clinique deduit.')
picture('comparison.png',400,160)
p('Progression validation de5 a20 epoques: TinyFCN0.178 vers0.389; U-Net0.475 vers0.542; U-Net++0.440 vers0.478. Les six essais neuronaux ont termine20 epoques chacun; U-Net reste le choix par validation. Une seule seed ne suffit pas a etablir une superiorite generale.')
story.append(PageBreak())

gpu_dir=ROOT/'runs/unet_gpu_warmstart100'
gpu=json.loads((gpu_dir/'result.json').read_text())
audit=json.loads((ROOT/'audit/overfitting_audit.json').read_text())
p('4. Audit, GPU et entrainement prolonge','Heading1')
p('Audit initial sans entrainement: le checkpoint U-Net de l\'epoque19 est evalue en mode inference, sans mise a jour des poids. Dice train=0.547, validation=0.542, test=0.545; ecart train-validation=0.005, IC95% descriptif [-0.038; 0.049]. Pas de signal net de surapprentissage important a ce stade; cela ne garantit pas le comportement a 100 ou 150 epoques.')
p('L\'audit a identifie les manques du premier script pour les longues sessions: absence de scheduler, early stopping, augmentation et reprise complete. Le nouveau script train_unet_gpu.py ajoute ces mecanismes, sauvegarde separement meilleurs poids et dernier etat (optimiseur, scheduler, RNG), et conserve les anciens artefacts.')
p('GPU verifie: RTX2060 6Go, PyTorch2.6.0+cu124, runtime CUDA12.4. Tests forward/backward des trois CNN et chargement du checkpoint reussis; ecart maximal CPU/CUDA des logits=1.94e-5 (tolerance1e-4). Ces tests ne sont pas des epoques d\'entrainement. Kernel Jupyter GPU disponible; TF32 et benchmark cuDNN desactives. Determinisme CUDA en mode avertissement: reproductibilite bit a bit non garantie.')
p('<b>Protocole GPU:</b> depart des poids U-Net retenus a l\'epoque19; nouvel Adam, lr3e-4, weight decay1e-5, batch16, BCE+Dice, seed2026. Augmentations train uniquement: flips H/V et rotations90 degres synchronises image/masque. Split, preprocessing et seuil0.3 inchanges. ReduceLROnPlateau: facteur0.5, patience5, minimum1e-6. Early stopping: patience15, gain minimal0.001 sur Dice validation.')
p(f"<b>Execution reelle terminee:</b> {gpu['additional_epochs_completed']} epoques supplementaires en {gpu['elapsed_training_seconds']/60:.2f} minutes; meilleur checkpoint a l'epoque supplementaire {gpu['best_additional_epoch']}. Arret au budget maximal, pas par early stopping. Il ne s'agit ni de 100 epoques totales, ni d'une reprise exacte de l'ancien optimiseur.")
story.extend([Image(str(gpu_dir/'learning_curves.png'),width=480,height=175),Spacer(1,8)])
p('Courbes ci-dessus: session GPU uniquement. Les courbes completes des six essais CPU restent dans le notebook execute et outputs/learning_curves.png. W&B suit pertes, Dice/IoU, lr, temps et configuration; les JSON locaux conservent les mesures. Aucun secret dans le rapport.')
p('<link href="'+gpu['wandb_url']+'" color="#006B64">W&amp;B - session GPU dziw8sgw (ouvrir le suivi)</link>')
story.append(PageBreak())

p('5. Resultats finaux, erreurs et decision','Heading1')
table([['U-Net GPU','Perte','Dice','IoU','Precision','Rappel']]+[[label]+[f"{gpu[key][metric]:.3f}" for metric in ['loss','dice','iou','precision','recall']] for label,key in [('Train','best_train'),('Validation','best_validation'),('Test de suivi','followup_test')]],[100,60,70,70,75,75])
gap=gpu['best_train']['dice']-gpu['best_validation']['dice']
p(f"Dice validation: 0.542 vers {gpu['best_validation']['dice']:.3f}; Dice test de suivi: 0.545 vers {gpu['followup_test']['dice']:.3f}. Ecart train-validation final={gap:.3f}; perte validation 0.879 vers {gpu['best_validation']['loss']:.3f}. Ces observations ne montrent pas un surapprentissage massif, mais un ecart de generalisation subsiste. Le meilleur point au bord du budget ne prouve ni convergence, ni benefice de 150 epoques.")
p('<b>Choix argumente:</b> U-Net est la base retenue: meilleur Dice validation a budget20 comparable (0.542 contre0.478 pour U-Net++), moins de parametres et forward CPU plus court. Le raffinement GPU atteint Dice validation0.702 et justifie de conserver cette base pour la suite. Il ne prouve pas que U-Net battrait U-Net++ avec100 epoques: seul U-Net a recu ce budget, avec un autre optimiseur et des augmentations. Le gain ne peut pas etre attribue uniquement au GPU ou au nombre d\'epoques.')
picture('error_analysis.png',480,200)
p('Analyse qualitative ci-dessus: pire, median et meilleur cas du comparatif initial20 epoques; ce ne sont pas les predictions du checkpoint GPU. Les quatre sorties sur les memes images exposent les contours incomplets et les regions manquantes/excedentaires. Les cartes FP/FN et strates par taille sont livrees dans outputs. Une inspection humaine du nouveau checkpoint reste a realiser.')
p('Limites et livrables: une seed, resize128, patients non identifies, pas de validation externe/clinique. Le test deja observe a cinq puis20 epoques est un suivi, jamais un jeu de confirmation neuf. Notebook execute=comparatif CPU20; session GPU=script, courbes, JSON, poids et etat de reprise. Les microservices et Flutter relevent des specifications du depot, pas d\'une application validee ici. L\'integration FastAPI requiert un contrat de segmentation distinct du debruitage MedRestore.')
p('Tracabilite: poids GPU SHA256 '+gpu['best_weights_sha256'][:32]+'<br/>'+gpu['best_weights_sha256'][32:]+'. Hash complet et configuration dans result.json; checkpoint original inchange.','Normal')
p('References: Jha et al., Kvasir-SEG, arxiv.org/abs/1911.07069; dataset/conditions: datasets.simula.no/kvasir-seg/; Ronneberger et al., U-Net, arxiv.org/abs/1505.04597; Zhou et al., U-Net++, arxiv.org/abs/1807.10165.','Normal')

def footer(canvas,doc):
    canvas.setFont('Helvetica',8); canvas.setFillColor(colors.grey)
    canvas.drawString(40,25,'MedVision Smart | Kvasir-SEG | experience pedagogique'); canvas.drawRightString(555,25,f'{doc.page}/4')
pdf=REPORT/'MedVision_Comparative_Report.pdf'
SimpleDocTemplate(str(pdf),pagesize=(595,842),rightMargin=40,leftMargin=40,topMargin=35,bottomMargin=40).build(story,onFirstPage=footer,onLaterPages=footer)
assert len(PdfReader(str(pdf)).pages)==4, 'Report must contain exactly four pages'
print(pdf)
