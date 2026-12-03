"""Revised scientific manuscript: existing training, new inference-only analyses."""
from article_layout import *

REV = ROOT / 'revision'
distribution = read(REV / 'dataset_distribution.json')
ci = read(REV / 'comparison_confidence_intervals.json')
errors = read(REV / 'error_analysis_all_models.json')
timing = read(REV / 'latency_summary.json')
resolution = read(REV / 'resolution_inference_sensitivity.json')
changes = read(REV / 'paired_size_changes.json')
verification = read(REV / 'verification.json')
assert verification['status'] == 'PASS' and verification['optimizer_steps'] == 0
assert all(hashlib.sha256((ROOT / p).read_bytes()).hexdigest() == sha
           for p, sha in verification['checkpoint_hashes'].items())

# Three-seed replication campaign (16 Nov 2026): read-only summary produced by analyze_replication_campaign.py.
rep = read(REV / 'replication_campaign.json')
assert rep['status'] == 'PASS' and rep['training_epochs_executed'] == 0 and rep['optimizer_steps'] == 0
CAMPAIGN = ROOT / 'runs/robustness_20261116'
assert all(hashlib.sha256((CAMPAIGN / f"{'unet' if r['architecture'] == 'U-Net' else 'unetplusplus'}_seed{r['seed']}/best_weights.pt").read_bytes()).hexdigest()
           == r['weights_sha256'] for r in rep['runs'])
assert rep['protocol']['max_epochs'] == 100 and rep['protocol']['seed_list'] == [2026, 2027, 2028]
cont = read(CAMPAIGN / 'continuation_unet_150/result.json')
assert cont['status'] == 'COMPLETED' and cont['stop_reason'] == 'validation_early_stopping'
agg = rep['aggregates']
U, P = agg['U-Net'], agg['U-Net++']
vdiff, tdiff = rep['paired_by_seed']['val_dice'], rep['paired_by_seed']['test_dice']
ub = rep['paired_image_bootstrap_seed_averaged_test_dice']
runs_by = {(r['architecture'], r['seed']): r for r in rep['runs']}


def fr(value, digits=3):
    """French decimal comma for running text."""
    return f'{value:.{digits}f}'.replace('.', ',')


def interval(v, digits=3):
    return f"{v['mean']:.{digits}f} [{v['ci95_low']:.{digits}f}; {v['ci95_high']:.{digits}f}]"


def heading(title):
    newpage()
    text(title, 'Section')


# 1. Scientific framing; authors supplied by the user.
text('MedVision Smart : comparaison de réseaux légers pour la segmentation de polypes sur Kvasir-SEG', 'ArticleTitle')
text('<b>Amin EL aarouchi · youness benbakka · yassir moulzim el alaoui</b>', 'Sub')
text('Manuscrit expérimental révisé le 15 novembre 2026, mis à jour le 1er décembre 2026<br/>Document de projet non publié et non évalué par les pairs', 'Sub')
text('Résumé', 'Section')
text('Quatre approches de segmentation binaire sont comparées sur Kvasir-SEG : un prior spatial, TinyFCN, U-Net et U-Net++ compacts. Les 1 000 paires image-masque sont regroupées selon leur similarité avant un découpage figé en 697 images d’apprentissage, 151 de validation et 152 de test. À 128 × 128 pixels, deux configurations couplées de taux d’apprentissage et de perte sont évaluées pendant 20 époques par essai. U-Net est retenu sur validation (Dice 0,542); son Dice test de suivi atteint 0,545 contre 0,480 pour U-Net++. Une expérience distincte prolonge uniquement U-Net de 100 époques GPU avec plusieurs modifications du protocole. Elle atteint un Dice validation de 0,702 et un Dice test de suivi de 0,715, IC95 % image [0,679; 0,748]. Les analyses ajoutées révèlent un déséquilibre des tailles entre partitions, une amélioration surtout marquée sur les petites régions et la persistance d’erreurs de contour et de faux négatifs. Le Dice des régions occupant moins de 10 % de l’image passe de 0,405 à 0,709, alors que le gain moyen des grandes régions n’est pas établi. Le changement de résolution à l’inférence, sans réentraînement, dégrade les résultats de validation; cette observation ne permet pas de choisir la résolution d’apprentissage optimale. Les intervalles par image, les six essais et les mesures de latence sont documentés. Une campagne de réplication ultérieure entraîne depuis zéro U-Net et U-Net++ avec trois seeds, 100 époques au maximum et un protocole commun. ' + f"La règle de sélection fixée avant l’accès au test désigne U-Net++ (Dice validation moyen {fr(P['val_dice']['mean'])} contre {fr(U['val_dice']['mean'])}), mais cet écart de {fr(vdiff['mean'])} est inférieur à l’étendue entre seeds de chaque architecture et son signe change selon la seed. Au test de suivi, U-Net obtient {fr(U['test_dice']['mean'])} ± {fr(U['test_dice']['sd_between_seeds'])} et U-Net++ {fr(P['test_dice']['mean'])} ± {fr(P['test_dice']['sd_between_seeds'])} (écarts-types entre seeds) : l’avance de U-Net observée à 20 époques n’est pas reproduite et aucune différence entre architectures n’est établie. Les trois U-Net entraînés depuis zéro dépassent le U-Net prolongé à seed unique. Trois seeds par architecture et un test déjà consulté interdisent toute conclusion confirmatoire ou clinique.")
text('<b>Mots-clés :</b> segmentation biomédicale; Kvasir-SEG; U-Net; U-Net++; reproductibilité; analyse des erreurs.', 'Caption')
text('1. Introduction', 'Section')
text('La segmentation binaire attribue une étiquette de premier plan ou d’arrière-plan à chaque pixel. Ici, le premier plan correspond au masque de polype annoté. L’objectif est de retenir une base neuronale pour un projet pédagogique en considérant le recouvrement, le coût et les limites de généralisation. Un Dice moyen amélioré ne prouve ni la préservation de détails pertinents ni une efficacité diagnostique. Les deux réseaux imposés par le sujet sont conservés et comparés à deux références de complexité différente.')
text('Le travail distingue quatre niveaux de preuve : un comparatif initial à budget identique; une prolongation d’un seul réseau, qui modifie plusieurs facteurs; des analyses descriptives sans entraînement ajoutées lors de la révision; et une campagne de réplication à trois seeds (section 7) ajoutée ensuite. Cette séparation empêche d’interpréter un gain de la seconde expérience comme une démonstration causale de l’effet des époques, du GPU ou d’un mécanisme de régularisation.')
text('2. Travaux connexes', 'Section')
text('Kvasir-SEG fournit des images endoscopiques et leurs masques pour l’étude de la segmentation de polypes [1]. U-Net associe encodeur, décodeur et connexions entre résolutions correspondantes [2]. U-Net++ introduit des chemins de connexion imbriqués [3]. Les versions compactes évaluées ici, sans préentraînement et sans supervision profonde de U-Net++, ne reproduisent pas toutes les configurations originales. Leurs scores ne sont pas directement comparables aux résultats publiés de ces architectures.')

# 2. Detailed dataset distributions.
heading('3. Matériels et méthodes')
text('3.1. Exploration, dimensions et découpage', 'Subsection')
text('Seul Kvasir-SEG est utilisé, conformément au sujet. Les contrôles de décodage, d’appariement et de dimensions acceptent 1 000 paires, sans rejet. Le manifeste conserve les identifiants, dimensions et empreintes. Les doublons exacts et images proches (dHash ≤ 3) sont réunis en composantes connexes avant séparation; sept paires proches sont détectées. Un groupe reste dans une seule partition. Aucun identifiant patient n’est disponible : ce contrôle ne démontre pas une séparation par patient ou séquence.')
table('Tableau 1. Dimensions originales. Les minimums et maximums marginaux ne désignent pas nécessairement la même image.',
      [['Dimension', 'Min. (px)', 'Médiane (px)', 'Max. (px)', 'P05-P95 (px)']] +
      [[label, f"{distribution[key]['min']:.0f}", f"{distribution[key]['median']:.0f}",
        f"{distribution[key]['max']:.0f}", f"{distribution[key]['p05']:.1f}-{distribution[key]['p95']:.1f}"]
       for label, key in [('Largeur', 'width_px'), ('Hauteur', 'height_px')]], [95, 85, 105, 85, 120])
figure(REV / 'original_dimensions.png', 'Figure 1a. Distributions des largeurs et hauteurs originales, en pixels; effectifs absolus et médianes explicites.', 150)
table('Tableau 2. Tailles relatives des masques à 128 : effectifs et pourcentages dans chaque partition.',
      [['Partition', 'n', '<10 %', '10-30 %', '≥30 %']] +
      [[label, d['n']] + [f'{n} ({p:.1f} %)' for n, p in zip(d['size_counts'], d['size_percentages'])]
       for label, d in [(label, distribution['splits'][key]) for key, label in [('train', 'Train'), ('val', 'Validation'), ('test', 'Test de suivi')]]],
      [100, 40, 115, 115, 120])
figure(REV / 'split_sizes.png', 'Figure 1b. Surfaces annotées par partition; fréquences normalisées pour comparer des effectifs différents. Les tailles sont des surfaces relatives, pas des diamètres cliniques.', 145)
text('Les grandes régions représentent 12,8 % du train, 8,6 % de la validation et 19,1 % du test : l’écart maximal est de 10,5 points. Les partitions ne sont donc pas équilibrées selon cette variable. Elles restent figées pour préserver la provenance et éviter un redécoupage opportuniste après consultation du test. Les résultats par strate sont nécessaires; le seul score global peut masquer un effet de composition.')

# 3. Model, input and common protocol definitions.
heading('3.2. Réseaux et protocole commun')
text('Les images RGB sont ramenées à 128 × 128 par interpolation bilinéaire et divisées par 255. Les masques JPEG sont binarisés au seuil 128 avant redimensionnement au plus proche voisin. Entrées : N × 3 × 128 × 128; cibles et logits : N × 1 × 128 × 128. La sigmoid donne une probabilité ensuite seuillée. La faible résolution peut supprimer des détails; elle n’est pas présentée comme optimale.')
text('<b>Prior spatial.</b> Carte moyenne des masques train, indépendante de l’image. Ses 16 384 valeurs ne sont pas des paramètres de réseau. <b>TinyFCN.</b> Convolutions 3→8 (5 × 5), 8→8 (3 × 3), 8→1 (1 × 1), avec ReLU; 1 201 paramètres. Cette baseline neuronale conserve la résolution.')
text('<b>U-Net compact.</b> Niveaux de 8/16/32/64 canaux, trois max-poolings et trois étages de décodage. Les résolutions de l’encodeur sont 128/64/32/16. Chaque bloc contient deux convolutions 3 × 3 et ReLU. Interpolation bilinéaire, concaténation des skips et tête 1 × 1; 122 113 paramètres. <b>U-Net++ compact.</b> Mêmes niveaux, avec concaténations denses imbriquées et tête sur le dernier nœud de pleine résolution; 140 033 paramètres. Aucun poids préentraîné ni supervision profonde.')
table('Tableau 3. Comparatif initial : deux candidats par CNN, 20 époques chacun, six essais depuis zéro.',
      [['Élément', 'Valeur'], ['Optimisation / lot / seed', 'Adam / 16 / 2026; clipping de norme 1'],
       ['Candidat A', 'lr 0,001 et BCE'], ['Candidat B', 'lr 0,003 et BCE + Dice'],
       ['Sélection des poids', 'Meilleur Dice validation au seuil 0,5'],
       ['Calibration et choix', 'Seuil parmi0,3/0,5/0,7 puis architecture, sur validation'],
       ['Budget et environnement', '20 époques par essai; CPU, quatre threads'],
       ['Régularisation du comparatif', 'Pas de scheduler ni augmentation dans les six essais initiaux']], [155, 335])
text('Le taux d’apprentissage et la perte sont couplés : il manque les cellules lr 0,001/BCE+Dice et lr 0,003/BCE pour une ablation factorielle. Aucune différence observée ne peut être attribuée exclusivement à un de ces facteurs. La comparaison reste une comparaison de configurations complètes; les essais manquants sont indiqués comme non réalisés.')
text('3.3. Pertes, mesures et incertitude', 'Subsection')
text('La BCE utilise les logits. La perte combinée est BCE + [1 - moyenne<sub>image</sub>((2 Σ p y + 1)/(Σ p + Σ y + 1))], où p = sigmoid(logit) et y est la cible. BCE et BCE+Dice ont des échelles différentes; leurs valeurs brutes ne permettent pas de classer les architectures.')
text('Dice = 2TP/(2TP+FP+FN); IoU = TP/(TP+FP+FN) &nbsp; (1)', 'Equation')
text('Précision = TP/(TP+FP); Rappel = TP/(TP+FN) &nbsp; (2)', 'Equation')
text('Les scores sont calculés par image puis moyennés. Dice/IoU utilisent un epsilon de 10<super>-7</super>; précision/rappel valent zéro si leur dénominateur est nul. Les IC95 % descriptifs emploient 1 000 rééchantillonnages d’images, seed 2026; les différences appariées réutilisent les mêmes indices. Ces intervalles mesurent la dispersion liée aux images, pas la variabilité entre entraînements ni entre patients. Aucun ajustement pour comparaisons multiples n’est effectué.')

# 4. Every historical loss plot, clear scales.
heading('4. Dynamique des six essais initiaux')
text('4.1. Pertes d’apprentissage et de validation', 'Subsection')
figure(REV / 'six_trials_loss.png', 'Figure 2. Les six essais : colonnes séparées pour BCE/lr 0,001 et BCE+Dice/lr 0,003. Bleu continu : train pendant les mises à jour; orange discontinu : validation en fin d’époque. Les axes de perte partent de zéro et leur borne supérieure varie par panneau; comparer les niveaux absolus entre pertes différentes serait incorrect.', 425)
text('La perte train est une moyenne accumulée pendant les mises à jour; elle ne correspond pas exactement à l’évaluation du modèle final de l’époque. La validation utilise ce modèle de fin d’époque. Ce décalage de mesure peut participer aux écarts apparents entre courbes, sans suffire à expliquer les fluctuations. Une baisse de BCE peut coexister avec un Dice seuillé faible lorsque les probabilités restent sous le seuil.')
text('Pour la prochaine expérience, il faudra journaliser train et validation avec le même modèle en fin d’époque, le Dice doux, plusieurs seuils prédéfinis sur validation, les quantiles des probabilités et la proportion de premier plan prédit. Ces diagnostics par époque n’existent pas tous dans l’historique initial; ils ne sont pas reconstruits artificiellement.')

# 5. Every Dice plot plus observed threshold diagnostic.
heading('4.2. Instabilité et rôle du seuillage')
figure(REV / 'six_trials_dice.png', 'Figure 3. Dice validation des six essais au seuil 0,5, sur une échelle commune [0;1]. Aucun Dice train par époque n’a été enregistré dans cette première expérience. Les seuils du tableau final sont calibrés seulement après sélection des checkpoints.', 385)
text('TinyFCN/BCE reste pratiquement à zéro au seuil 0,5. TinyFCN/BCE+Dice passe de 0,361 à l’époque 16 à 0,035 à l’époque 17, soit -0,326. La variation de ce score discontinu peut résulter du franchissement du seuil et d’une variation de l’étendue des masques. Un taux élevé et un déséquilibre de pixels sont des hypothèses plausibles, pas des causes démontrées; le protocole couplé et l’absence des checkpoints de chaque époque empêchent de les isoler.')
table('Tableau 4. Diagnostic TinyFCN sur validation, checkpoints retenus seulement. Aucun seuil n’est modifié pour les résultats test.',
      [['Checkpoint', 'Seuil', 'Dice val.', 'Surface prédite moyenne', 'Masques vides']] +
      [[f"A/époque{d['checkpoint_epoch']}" if d['trial'] == 0 else f"B/époque{d['checkpoint_epoch']}",
        t['threshold'], f"{t['dice']:.3f}", f"{100*t['mean_foreground_fraction']:.1f} %", f"{t['empty_prediction_percent']:.0f} %"]
       for d in read(REV / 'tinyfcn_validation_diagnostic.json') for t in d['thresholds'] if t['threshold'] in [.5, .7]],
      [105, 55, 80, 160, 90])
text('Au checkpoint B retenu, le quantile95 % des probabilités vaut 0,511 : le score peut être sensible à un seuil proche. Au seuil 0,5, la surface prédite moyenne atteint41,2 % contre 15,3 % de surface annotée moyenne en validation. Ce constat confirme une sur-prédiction à ce checkpoint, sans établir le mécanisme exact de la chute de l’époque 17.')

# 6. Comparative scores and dispersion.
heading('5. Résultats comparatifs à 20 époques')
table('Tableau 5. Scores test de suivi : moyenne [IC95 % image]. Validation sélectionne l’architecture; le test ne re-sélectionne pas le gagnant.',
      [['Algorithme', 'Dice val.', 'Dice test [IC95 %]', 'IoU test [IC95 %]']] +
      [[r['algorithm'], f"{r['val_dice']:.3f}", interval(ci[r['algorithm']]['dice']), interval(ci[r['algorithm']]['iou'])] for r in results],
      [95, 65, 165, 165])
table('Tableau 6. Dispersion entre images (écart-type) et précision/rappel macro-moyens du comparatif.',
      [['Algorithme', 'SD Dice', 'SD IoU', 'Précision', 'Rappel']] +
      [[r['algorithm'], f"{ci[r['algorithm']]['dice']['sd_images']:.3f}", f"{ci[r['algorithm']]['iou']['sd_images']:.3f}",
        f"{r['precision']:.3f}", f"{r['recall']:.3f}"] for r in results], [110, 95, 95, 95, 95])
text(f"U-Net est retenu sur validation (0,542 contre 0,478 pour U-Net++). L’écart de Dice test apparié vaut {pair['mean_dice_difference']:.3f}, IC95 % [{pair['ci95_low']:.3f}; {pair['ci95_high']:.3f}]. Cela soutient ce choix dans le protocole observé, sans prouver une supériorité à budget long égal; la campagne de la section 7 ne la reproduit pas. Les scores absolus restent limités et leur dispersion entre images importante.")
figure(REV / 'comparison_readable.png', 'Figure 4. À gauche : Dice test de suivi [0;1], avec IC95 % image et valeurs numériques. À droite : nouvelles médianes de forward CPU, en millisecondes. Les grandeurs et échelles sont distinctes; la latence du prior correspond à une réplication de carte.', 200)
text('TinyFCN présente un rappel élevé mais une précision faible, compatible avec des masques excessifs. Le prior spatial montre que la position habituelle des annotations fournit déjà une référence informative. Entre5 et20 époques, le Dice validation passe de 0,178 à 0,389 pour TinyFCN, de 0,475 à 0,542 pour U-Net et de 0,440 à 0,478 pour U-Net++. Les six nouveaux essais ont été relancés depuis zéro et leurs cinq premières époques reproduisent les mesures archivées; cela ne remplace pas plusieurs initialisations (voir section 7).')

# 7. Timing protocol and original training costs kept distinct.
heading('5.1. Coût de calcul et nouvelles mesures CPU')
text('Une nouvelle campagne chronométrique complète les anciennes médianes, dont les échantillons bruts n’avaient pas été conservés. Elle ne crée pas rétroactivement un écart-type pour les anciens7,290 et12,503 ms. Les mesures ci-dessous utilisent PyTorch en float32, CPU/quatre threads, batch1, dix forwards de chauffe puis50 passages sur dix images test fixes parcourues cinq fois. Les poids ne sont pas modifiés. La machine n’est pas un banc isolé et l’ordre des modèles est séquentiel; les fluctuations du système restent une limite.')
text('Environnement CPU : ' + html.escape(timing['protocol']['processor']) + '; PyTorch ' + timing['protocol']['torch'] + '.', 'Caption')
for key, title, number in [('network_ms', 'Forward seul : tenseur déjà préparé, sans sigmoid ni seuillage', 7),
                           ('local_pipeline_ms', 'Pipeline local : lecture/décodage, RGB/resize/normalisation, tenseur, forward, sigmoid et seuil', 8)]:
    table(f'Tableau {number}. {title}. Millisecondes; SD = dispersion des 50 durées, pas variabilité d’entraînement.',
          [['Modèle', 'P05 (ms)', 'P50 (ms)', 'P95 (ms)', 'SD (ms)']] +
          [[r['algorithm']] + [f"{r[key][k]:.3f}" for k in ['p05', 'median', 'p95', 'std']] for r in timing['models']],
          [150, 85, 85, 85, 85])
text('Le pipeline utilise des fichiers locaux déjà en cache; il exclut téléversement, HTTP, orchestration, écriture de sortie et interface. Il ne représente donc pas la latence utilisateur de bout en bout. Pour le prior, le calcul est la copie d’une carte et non l’exécution d’un CNN; la même préparation d’image est néanmoins incluse dans son pipeline local. Les deux chronométrages sont des séries séparées, leur différence n’est pas un estimateur apparié exact du prétraitement.')
table('Tableau 9. Coûts historiques de l’entraînement initial; les temps ne proviennent pas de la nouvelle campagne CPU.',
      [['Algorithme', 'Paramètres / valeurs', 'Essai retenu (s)', 'Recherche (s)']] +
      [[r['algorithm'], f"{r['parameters']:,}".replace(',', ' '), f"{r['selected_trial_train_s']:.1f}", f"{r['search_train_s']:.1f}"] for r in results], [110, 140, 120, 120])
text('Le checkpoint final U-Net présente un forward CPU plus lent dans cette campagne malgré une architecture identique : la cause de ce comportement n’a pas été isolée. Les durées dépendent aussi de l’état d’exécution et des calculs numériques, pas seulement du nombre de paramètres. Aucune accélération du modèle final n’est déduite de son entraînement sur GPU.')

# 8. Separate GPU experiment, whole metric ranges and no convergence claim.
heading('6. U-Net prolongé : protocole et généralisation')
text('L’audit initial, effectué sans entraînement au checkpoint19, donne Dice train 0,547, validation 0,542 et test 0,545. L’écart train-validation de 0,005, IC95 % image [-0,038;0,049], ne montre pas de décalage important à ce point; il ne garantit pas un comportement futur. Le raffinement initialise ce poids puis crée un nouvel Adam. Les100 époques sont supplémentaires, non un total incluant l’expérience initiale, et ne constituent pas une reprise exacte de l’ancien optimiseur.')
table('Tableau 10. Configuration du raffinement U-Net; plusieurs facteurs changent simultanément.',
      [['Élément', 'Valeur'], ['GPU / logiciel', 'RTX2060,6Go; PyTorch2.6.0+cu124, CUDA12.4'],
       ['Optimisation / perte', 'Adam neuf; lr 0,0003; weight decay0,00001; BCE+Dice; lot 16'],
       ['Augmentations train', 'Flips H/V, rotations multiples de 90°, image/masque appariés'],
       ['Scheduler / arrêt anticipé', 'Facteur0,5/patience 5/lr min.1e-6; arrêt patience 15, gain0,001'],
       ['Contrôles conservés', 'Même split et seed 2026; résolution128; seuil 0,3 figé']], [155, 335])
figure(REV / 'gpu_curves_full_scale.png', 'Figure 5. Session GPU complète : perte BCE+Dice avec origine0; Dice sur [0;1]. Train et validation sont évalués avec le même modèle en fin d’époque. Ces axes ne sont plus tronqués.', 175)
table('Tableau 11. Checkpoint final GPU. Les IC test sont descriptifs et conditionnels à cet entraînement.',
      [['Partition', 'Perte', 'Dice', 'IoU', 'Précision', 'Rappel']] +
      [[label] + [f"{gpu[key][m]:.3f}" for m in ['loss', 'dice', 'iou', 'precision', 'recall']]
       for label, key in [('Train', 'best_train'), ('Validation', 'best_validation'), ('Test de suivi', 'followup_test')]],
      [110, 76, 76, 76, 76, 76])
text('Le meilleur checkpoint est l’époque supplémentaire100 après 628,99 s, à l’épuisement du budget; l’early stopping ne s’est pas déclenché. Dice test : ' + interval(errors['U-Net GPU final']['metrics']['dice']) + '; IoU test : ' + interval(errors['U-Net GPU final']['metrics']['iou']) + '. L’écart Dice train-validation final est0,037. Il n’indique pas un surapprentissage massif, mais une seed ne permet pas d’évaluer sa stabilité. Être meilleur au dernier point ne prouve ni convergence, ni gain à 150 époques; la reprise de ce raffinement et les entraînements répliqués sont rapportés en section 7.')

# 9. Genuine final checkpoint examples and quantitative contours.
heading('6.1. Erreurs du checkpoint final')
figure(REV / 'final_examples.png', 'Figure 6. Prédictions réelles du U-Net final (100 époques supplémentaires) : pire, cas médian supérieur et meilleur Dice test. Image, référence, prédiction et overlay; TP vert, FP rouge, FN bleu. Dice et IoU individuels sont indiqués. Les cas sont sélectionnés pour description, pas pour réglage.', 300)
table('Tableau 12. Erreurs moyennes à 128 × 128 : FP/FN en pixels par image, F1 de contour et distance symétrique moyenne.',
      [['Modèle', 'FP pixels', 'FN pixels', 'F1 contour', 'ASSD (px)', 'n ASSD']] +
      [[name, f"{d['mean_fp_pixels']:.1f}", f"{d['mean_fn_pixels']:.1f}", f"{d['metrics']['boundary_f1_2px']['mean']:.3f}",
        f"{d['mean_assd_px_nonempty']:.2f}", d['assd_nonempty_n']] for name, d in errors.items()],
      [130, 75, 75, 75, 75, 60])
text('Le contour est le masque moins son érosion4-connexe. La précision/rappel de contour autorise une distance euclidienne de 2 pixels, puis leur F1 est moyenné par image. ASSD est la moyenne des deux distances moyennes entre contours; elle est indéfinie si un contour est vide et n’est agrégée que sur les cas indiqués. Une prédiction vide a un F1 contour nul si la référence est non vide. Ces distances au maillage128 ne sont pas des distances physiques.')
text('Du U-Net initial au final, les FP moyens chutent de 1722,1 à 469,9 pixels/image, mais les FN passent de 942,9 à 966,0. Le F1 contour progresse de 0,254 à 0,508; ASSD diminue de 11,52 à 7,08 pixels sur151 cas non vides. Le gain global ne correspond donc pas à une amélioration de toutes les erreurs. Une prédiction finale vide persiste; les exemples et statistiques requièrent une inspection humaine avant toute interprétation médicale.')

# 10. Relative size analysis, paired uncertainty and resolution sensitivity.
heading('6.2. Taille des régions et sensibilité à la résolution')
table('Tableau 13. Test de suivi par surface de référence à 128. Dice initial/final : moyenne [IC95 %]; IoU final moyen.',
      [['Strate', 'n', 'Dice U-Net initial', 'Dice U-Net final', 'IoU final']] +
      [[a['size'], a['n'], interval(a['dice']), interval(b['dice']), f"{b['iou']['mean']:.3f}"]
       for a, b in zip(errors['U-Net']['strata'], errors['U-Net GPU final']['strata'])],
      [65, 30, 170, 170, 55])
figure(REV / 'final_size_strata.png', 'Figure 7. Initial contre final, sur les mêmes images de chaque strate. IC95 % image sur Dice; les effectifs varient selon la strate. Les bornes des deux indicateurs sont [0;1].', 165)
text('Le changement apparié de Dice vaut +0,305 [0,246;0,361] pour les petites régions et +0,126 [0,086;0,166] pour les moyennes. Pour les grandes régions : -0,014 [-0,092;0,055], intervalle contenant zéro. Le raffinement profite donc surtout aux petites régions observées; un gain pour les grandes n’est pas établi. Il ne s’agit ni d’un effet causal de la taille ni d’une mesure de diamètre lésionnel. Les IC complets Dice/IoU/contours et différences appariées sont conservés dans les JSON.')
text('6.3. Sensibilité exploratoire à l’inférence, sans réentraînement', 'Subsection')
table('Tableau 14. Même checkpoint final entraîné à 128, seuil 0,3, mêmes151 images de validation. Probabilités réinterpolées sur les masques originaux pour un maillage d’évaluation commun.',
      [['Entrée (pixels)', 'Résolution train', 'Dice grille originale [IC95 %]', 'IoU grille originale [IC95 %]']] +
      [[f"{r['input_size']} ×{r['input_size']}", '128 × 128', interval(r['original_grid']['dice']), interval(r['original_grid']['iou'])] for r in resolution],
      [90, 85, 160, 155])
text('Sur la grille originale, le Dice validation vaut0,702 à 128,0,548 à 256 et0,386 à 352. Ce test mesure un changement d’échelle subi par un modèle appris à 128, pas l’effet de former un modèle à haute résolution. Il ne prouve pas que128 soit optimal. Les masques natifs sont binarisés à 128; les probabilités sont réinterpolées bilinéairement avant le seuil 0,3. Les scores sur chaque grille d’entrée figurent séparément dans le JSON. Aucun test supplémentaire n’est utilisé pour choisir une nouvelle résolution.')

# 11. Three-seed replication campaign, run on 16 November 2026 after the previous revision.
heading('7. Campagne de réplication à trois seeds')
text('Cette campagne répond à la principale limite des sections 5 et 6 : une seule initialisation par architecture. Elle a été exécutée le 16 novembre 2026, après la révision du 15 novembre; ses résultats sont donc absents de la version précédente de ce manuscrit, conservée dans revision/archive_before_seed_campaign. Les six réseaux sont entraînés depuis zéro; aucun poids des sections 5 et 6 n’est réutilisé.')
text('7.1. Protocole', 'Subsection')
table('Tableau 15. Protocole commun de la campagne de réplication, figé dans replication_protocol.json avant l’entraînement.',
      [['Élément', 'Valeur'],
       ['Réseaux', 'U-Net compact (122 113 paramètres) et U-Net++ compact (140 033), architectures inchangées'],
       ['Seeds / initialisation', '2026, 2027, 2028; depuis zéro, sans reprise de poids'],
       ['Partition / prétraitement', f"Même partition 697/151/152 (SHA-256 {rep['split_sha256'][:8]}…); RGB 128 × 128; masques binaires"],
       ['Optimisation / perte', 'Adam; lr initial 0,001; weight decay 0,00001; BCE + Dice; lot 16; clipping de norme 1; float32'],
       ['Augmentations train', 'Flips H/V et rotations multiples de 90°, image/masque appariés, apprentissage seulement'],
       ['Budget', '100 époques au maximum par réseau'],
       ['Scheduler / arrêt anticipé', 'ReduceLROnPlateau (max; facteur 0,5; patience 8; lr min. 1e-6) et arrêt anticipé (patience 20; gain 0,001), actifs à partir de l’époque 30'],
       ['Checkpoint / seuil', 'Meilleur Dice validation au seuil 0,5; puis seuil parmi 0,3/0,5/0,7 choisi sur validation'],
       ['Choix d’architecture', 'Dice validation calibré moyen sur les trois seeds; résultats de validation verrouillés avant tout accès au test'],
       ['Matériel / suivi', 'RTX 2060, 6 Go; PyTorch 2.6.0+cu124; déterminisme CUDA en mode avertissement; W&B hors ligne']],
      [140, 350])
text('Ce protocole modifie simultanément plusieurs facteurs par rapport au comparatif initial (Tableau 3) : augmentations, scheduler, budget cinq fois plus long et combinaison lr 0,001 avec BCE+Dice, absente des candidats A et B. Il ne constitue donc ni une répétition du comparatif à 20 époques, ni l’ablation factorielle lr/perte. Il diffère aussi du raffinement de la section 6 (départ de zéro, lr 0,001, scheduler à partir de l’époque 30, seuil calibré au lieu d’être fixé à 0,3).')
text('7.2. Résultats', 'Subsection')
table('Tableau 16. Les six entraînements : meilleure époque sur 100, seuil calibré, Dice train et validation du checkpoint retenu, scores test de suivi et durée d’entraînement GPU.',
      [['Réseau', 'Seed', 'Meilleure époque', 'Seuil', 'Dice train', 'Dice val.', 'Dice test', 'IoU test', 'Durée (s)']] +
      [[r['architecture'], r['seed'], f"{r['best_epoch']} / {r['epochs_completed']}", r['threshold'], f"{r['train_dice']:.3f}",
        f"{r['val_dice']:.3f}", f"{r['test_dice']:.3f}", f"{r['test_iou']:.3f}", f"{r['training_seconds']:.0f}"] for r in rep['runs']],
      [60, 40, 80, 40, 55, 55, 55, 55, 50])
table('Tableau 17. Moyenne ± écart-type entre seeds (échantillon, n = 3) par architecture.',
      [['Réseau', 'Dice val.', 'Dice test', 'IoU test', 'Précision test', 'Rappel test']] +
      [[name] + [f"{d[m]['mean']:.3f} ± {d[m]['sd_between_seeds']:.3f}" for m in ['val_dice', 'test_dice', 'test_iou', 'test_precision', 'test_recall']]
       for name, d in [('U-Net', U), ('U-Net++', P)]], [75, 88, 88, 80, 80, 80])
table('Tableau 18. Différence U-Net++ moins U-Net, seed par seed (mêmes seeds, même partition).',
      [['Mesure', 'Seed 2026', 'Seed 2027', 'Seed 2028', 'Moyenne']] +
      [[label] + [f"{d['unetpp_minus_unet_by_seed'][s]:+.3f}" for s in ['2026', '2027', '2028']] + [f"{d['mean']:+.3f}"]
       for label, d in [('Dice validation', vdiff), ('Dice test de suivi', tdiff)]], [130, 85, 85, 85, 85])
text(f"La règle fixée avant l’accès au test désigne {rep['selected_by_validation']} : Dice validation calibré moyen {fr(P['val_dice']['mean'])} pour U-Net++ contre {fr(U['val_dice']['mean'])} pour U-Net, soit {fr(vdiff['mean'])} d’écart. Cet écart est inférieur à l’étendue entre seeds de chaque architecture ({fr(U['val_dice']['max'] - U['val_dice']['min'])} pour U-Net, {fr(P['val_dice']['max'] - P['val_dice']['min'])} pour U-Net++) et son signe change selon la seed (Tableau 18); U-Net++ est supérieur pour {vdiff['seeds_where_unetpp_higher']} seeds sur 3. La sélection du checkpoint, du seuil et de l’architecture utilise les mêmes 151 images de validation : l’optimisme de ce choix n’est pas corrigé.")
text(f"Au test de suivi, U-Net atteint {fr(U['test_dice']['mean'])} ± {fr(U['test_dice']['sd_between_seeds'])} et U-Net++ {fr(P['test_dice']['mean'])} ± {fr(P['test_dice']['sd_between_seeds'])} (moyenne ± écart-type entre seeds). La différence moyenne U-Net++ moins U-Net vaut {fr(tdiff['mean'])}; U-Net++ est supérieur pour {tdiff['seeds_where_unetpp_higher']} seed sur 3. Un bootstrap apparié sur les {ub['n_images']} images, appliqué au Dice moyenné sur les trois seeds, donne {fr(ub['mean_unetpp_minus_unet'])} [{fr(ub['ci95_low'])}; {fr(ub['ci95_high'])}]. Cet intervalle contient zéro et ne mesure que la dispersion liée aux images, conditionnellement aux six réseaux : il ne tient pas compte de la variabilité d’entraînement. Avec trois seeds, aucun test d’hypothèse n’est calculé. Les classements de validation (U-Net++) et de test (U-Net) sont opposés, mais aucun n’est distinguable de la variabilité entre seeds.")
text(f"À 20 époques, U-Net devançait U-Net++ de {pair['mean_dice_difference']:.3f} Dice test (IC95 % image [{pair['ci95_low']:.3f}; {pair['ci95_high']:.3f}], une seule seed; Tableau 5). Cette avance n’est pas reproduite à 100 époques avec trois seeds. Elle peut refléter le budget court, l’unique initialisation ou la configuration : ces explications n’ont pas été isolées, puisque la campagne change simultanément les augmentations, le scheduler, le taux d’apprentissage et le budget.")
best_epochs = [r['best_epoch'] for r in rep['runs']]
assert all(r['stop_reason'] == 'maximum_epoch_budget' and r['epochs_completed'] == 100 for r in rep['runs'])
figure(REV / 'replication_dice_curves.png', 'Figure 8. Dice par époque des six entraînements de la campagne, au seuil 0,5, sur l’échelle commune [0;1]. Trait plein : validation; pointillé : train, évalué avec le même modèle en fin d’époque. Ligne verticale pointillée : début du scheduler et de l’arrêt anticipé (époque 30).', 215)
text(f"Aucun des six entraînements ne s’arrête avant la limite de 100 époques; les meilleures époques se situent entre {min(best_epochs)} et {max(best_epochs)}. Les courbes de validation de la Figure 8 restent en tendance croissantes et bruitées jusqu’à la fin. La convergence n’est donc pas établie : un budget plus long pourrait modifier les scores et peut-être leur ordre. La dispersion entre seeds est du même ordre que les écarts entre architectures (écart-type test {fr(U['test_dice']['sd_between_seeds'])} pour U-Net, {fr(P['test_dice']['sd_between_seeds'])} pour U-Net++), ce qui montre qu’une seule seed ne suffisait pas à classer les deux réseaux.")
spread, spread_run = max((max(r['val_dice_by_threshold'].values()) - min(r['val_dice_by_threshold'].values()), r) for r in rep['runs'])[0:2]
thr_pp = ', '.join(fr(runs_by[('U-Net++', s)]['threshold'], 1) for s in [2026, 2027, 2028])
ratio = P['training_seconds']['mean'] / U['training_seconds']['mean']
fwd = {m['algorithm']: m['network_ms']['median'] for m in timing['models']}
text(f"Le seuil calibré vaut 0,5 pour les trois U-Net; il vaut {thr_pp} pour U-Net++ aux seeds 2026, 2027 et 2028. L’écart de Dice validation entre les trois seuils atteint {fr(spread)} ({spread_run['architecture']}, seed {spread_run['seed']}). À budget maximal identique, l’entraînement GPU dure en moyenne {U['training_seconds']['mean']:.0f} s pour U-Net et {P['training_seconds']['mean']:.0f} s pour U-Net++ (× {fr(ratio, 1)}); le forward CPU médian du Tableau 7 vaut {fr(fwd['U-Net'], 1)} ms contre {fr(fwd['U-Net++'], 1)} ms. Ces temps ne proviennent pas d’une campagne chronométrique contrôlée.")
text('Seules les métriques globales sont rapportées pour ces six réseaux : ni strates de taille, ni erreurs de contour, ni latence n’ont été recalculées. Le test de suivi, déjà observé, ne constitue pas une confirmation indépendante.')
text('7.3. Position par rapport au U-Net prolongé', 'Subsection')
warm_val, warm_test = gpu['best_validation']['dice'], gpu['followup_test']['dice']
assert U['val_dice']['min'] > warm_val and U['test_dice']['min'] > warm_test
text(f"Le raffinement de la section 6 (reprise du checkpoint de l’époque 19, lr 0,0003, seuil fixé à 0,3, seed 2026) atteint {fr(warm_val)} en validation et {fr(warm_test)} au test de suivi. Les trois U-Net entraînés depuis zéro dépassent ces deux valeurs (validation {fr(U['val_dice']['min'])}-{fr(U['val_dice']['max'])}; test {fr(U['test_dice']['min'])}-{fr(U['test_dice']['max'])}). Les protocoles diffèrent par plusieurs facteurs (point de départ, lr, scheduler, seuil, budget total) : cette observation n’en identifie aucun, mais elle montre que la reprise d’un checkpoint à 20 époques n’est pas nécessaire pour atteindre ce niveau, et que le score du U-Net prolongé ne peut pas être attribué à ce seul protocole de raffinement.")
text(f"La reprise de ce même raffinement (continuation_unet_150) s’est arrêtée par arrêt anticipé après {cont['additional_epochs_completed']} époques supplémentaires au total, avec un meilleur point à l’époque {cont['best_additional_epoch']} : Dice validation {fr(cont['best_validation']['dice'], 4)} et test de suivi {fr(cont['followup_test']['dice'], 4)}. Le gain de validation par rapport à la version à 100 époques est de {fr(cont['best_validation']['dice'] - warm_val, 4)}, soit moins que l’amélioration minimale de 0,001 exigée par l’arrêt anticipé; le test n’a pas servi à décider de cette prolongation. Ce résultat répond à la réserve de la section 6 sur un éventuel gain à 150 époques : il n’est pas observé pour cette seed.")

# 12. What remains empirically untested, with actionable protocol.
text('8. Limites, expériences nécessaires et conclusion', 'Section')
text('8.1. Expériences non réalisées', 'Subsection')
table('Tableau 19. Plan d’expériences et statut mis à jour. Seule la ligne « Stabilité des architectures » s’appuie sur des résultats d’entraînement, rapportés en section 7; aucune autre ligne ne constitue un résultat.',
      [['Question', 'Plan contrôlé et statut'],
       ['Effet lr/perte', 'Plan 2 × 2 : lr{0,001;0,003} × perte{BCE;BCE+Dice}; mêmes seeds/split/budget. Deux cellules initiales manquent. La campagne de la section 7 utilise lr 0,001 avec BCE+Dice mais change aussi augmentations, scheduler et budget : ce n’est pas l’ablation. Non réalisé.'],
       ['Résolution d’apprentissage', 'Former séparément à 128/256/352 depuis zéro, augmentations et budget d’optimisation contrôlés; publier mémoire, temps et scores sur grille commune. Non réalisé.'],
       ['Origine du gain prolongé', 'À départ de poids identique : contrôle sans ajouts, puis Adam/LR, augmentation, scheduler, weight decay, budget; interactions ensuite. Non réalisé; la campagne montre seulement que des entraînements depuis zéro atteignent un niveau supérieur (section 7.3).'],
       ['Stabilité des architectures', 'Partiellement réalisée (section 7) : seeds 2026/2027/2028 sur la même partition, depuis zéro, protocole commun, moyenne/SD entre seeds et écarts par seed. Non réalisé : davantage de seeds pour une inférence, répétition du comparatif à 20 époques, budget supérieur à 100 époques (courbes encore croissantes).'],
       ['Confirmation indépendante', 'Un test non consulté, défini avant expériences; groupes patients si disponibles. Le test courant reste un suivi. Non réalisé.']],
      [120, 370])
text('Dans l’ablation du raffinement, tous les bras doivent avoir le même budget maximal et la même règle de choix sur validation; le test ne doit pas servir au choix des modifications. Une analyse séquentielle peut explorer des facteurs mais ne remplace pas un plan factoriel pour leurs interactions. Pour les résolutions, ajuster le batch pour mémoire change aussi le protocole : il faut alors documenter batch effectif et nombre de mises à jour, et conserver une règle commune de mesure.')
text('8.2. Portée des conclusions', 'Subsection')
text('Le test a été observé lors des expériences de 5 puis 20 époques, du raffinement et de la campagne de réplication. Ses intervalles ne sont pas une confirmation indépendante; des analyses supplémentaires du même test ne corrigent pas ce problème. Les tailles sont déséquilibrées, les patients ne sont pas identifiés et seules trois initialisations par architecture sont disponibles, dans la campagne seulement (une seule pour le comparatif initial et le raffinement). Les contrôles GPU valident l’exécution, pas la généralisation. Le déterminisme CUDA en mode avertissement ne garantit pas une identité bit à bit sur toute machine.')
text(f"Deux conclusions de développement coexistent et ne doivent pas être confondues. À 20 époques et avec une seule seed, U-Net est retenu sur validation (Tableau 5). À 100 époques avec trois seeds depuis zéro, la règle fixée avant le test désigne U-Net++ ({fr(P['val_dice']['mean'])} contre {fr(U['val_dice']['mean'])}), mais l’écart est inférieur à la variabilité entre seeds, le classement s’inverse au test de suivi ({fr(P['test_dice']['mean'])} contre {fr(U['test_dice']['mean'])}) et aucune différence n’est établie. U-Net est environ {fr(ratio, 1)} fois moins long à entraîner et {fr(fwd['U-Net++'] / fwd['U-Net'], 1)} fois plus rapide en forward CPU dans nos mesures non contrôlées; le choix entre les deux relève donc d’un arbitrage coût/précision, non d’un écart de performance démontré. Le Dice test de suivi du U-Net prolongé (0,715) est dépassé par les trois U-Net de la campagne ({fr(U['test_dice']['min'])}-{fr(U['test_dice']['max'])}) : ce niveau ne peut pas être attribué au seul protocole de raffinement. Les analyses de la section 6 (gain sur les petites régions, faux positifs réduits, faux négatifs persistants, absence de gain établi sur les grandes régions) portent sur ce réseau à seed unique et n’ont pas été répétées sur les six réseaux de la campagne. Aucune validation clinique n’est disponible. Les microservices/Flutter sont spécifiés dans le dépôt; leur intégration n’est pas validée par cette étude.")
text('Reproductibilité et disponibilité', 'Subsection')
text('Notebook exécuté : comparaison CPU. Session GPU : script, configurations, historique et sauvegardes de reprise. Révision : analyze_reviewer_revision.py puis make_scientific_article.py; inférence seulement, zéro époque et zéro pas d’optimiseur. Campagne de réplication : train_robustness_campaign.py (protocole figé dans replication_protocol.json, vérification PASS, partition identique); synthèse par analyze_replication_campaign.py, qui lit uniquement les JSON de runs/robustness_20261116 (zéro époque). Les empreintes des anciens checkpoints sont inchangées; données et poids restent locaux. Empreinte SHA256 du poids final du raffinement :<br/>' + gpu['best_weights_sha256'][:32] + '<br/>' + gpu['best_weights_sha256'][32:] + '.', 'Caption')
text('Empreintes SHA256 des six meilleurs poids de la campagne (12 premiers caractères) : ' + '; '.join(f"{r['architecture']} seed {r['seed']} : {r['weights_sha256'][:12]}" for r in rep['runs']) + '.', 'Caption')
text('<link href="' + gpu['wandb_url'] + '">Suivi W&amp;B du raffinement (campagne de réplication hors ligne) : medvision-smart-segmentation / dziw8sgw</link>', 'Caption')
text('Références', 'Section')
text('[1] D. Jha et al. <i>Kvasir-SEG: A Segmented Polyp Dataset.</i> MMM,2020. <link href="https://arxiv.org/abs/1911.07069">arXiv:1911.07069</link>. Données : <link href="https://datasets.simula.no/kvasir-seg/">datasets.simula.no/kvasir-seg/</link>.', 'Caption')
text('[2] O. Ronneberger, P. Fischer, T. Brox. <i>U-Net: Convolutional Networks for Biomedical Image Segmentation.</i> MICCAI,2015. <link href="https://arxiv.org/abs/1505.04597">arXiv:1505.04597</link>.', 'Caption')
text('[3] Z. Zhou, M. M. R. Siddiquee, N. Tajbakhsh, J. Liang. <i>UNet++: A Nested U-Net Architecture for Medical Image Segmentation.</i> DLMIA,2018. <link href="https://arxiv.org/abs/1807.10165">arXiv:1807.10165</link>.', 'Caption')


def decorations(canvas, doc):
    canvas.saveState()
    canvas.setStrokeColor(colors.HexColor('#999999')); canvas.setLineWidth(.35)
    if doc.page > 1:
        canvas.setFont('Times-Italic', 8)
        canvas.drawString(50, 813, 'MedVision Smart / Manuscrit révisé - analyses descriptives, réplication à trois seeds et limites')
        canvas.line(50, 805, 545, 805)
    canvas.setFont('Times-Roman', 8)
    canvas.drawString(50, 27, 'Projet pédagogique - test de suivi déjà consulté - aucune validation clinique')
    canvas.drawRightString(545, 27, str(doc.page))
    canvas.restoreState()


pdf = REPORT / 'MedVision_Article_Scientifique.pdf'
SimpleDocTemplate(str(pdf), pagesize=(595.28, 841.89), leftMargin=50, rightMargin=50,
                  topMargin=45, bottomMargin=43,
                  title='MedVision Smart : segmentation de polypes - article révisé',
                  author='Amin EL aarouchi; youness benbakka; yassir moulzim el alaoui',
                  subject='Révision scientifique et campagne de réplication à trois seeds; la génération du document n’exécute aucun entraînement').build(
                      story, onFirstPage=decorations, onLaterPages=decorations)
reader = PdfReader(pdf)
PAGES = len(reader.pages)
full_text = '\n'.join(p.extract_text() for p in reader.pages)
assert all(t in full_text for t in ['Amin EL aarouchi', '0,715', 'Expériences non réalisées', '0,709',
                                    'Campagne de réplication', fr(U['test_dice']['mean']), fr(P['test_dice']['mean'])])
assert 'wandb_v1_' not in full_text
(REPORT / 'MedVision_Article_Scientifique.md').write_text('\n'.join(source), encoding='utf-8')
print(f'PASS: {PAGES} pages, revised analyses and replication campaign, authors retained, checkpoint hashes verified: {pdf}')
