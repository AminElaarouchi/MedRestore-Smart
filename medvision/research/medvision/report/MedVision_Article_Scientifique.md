MedVision Smart : comparaison de réseaux légers pour la segmentation de polypes sur Kvasir-SEG

Amin EL aarouchi · youness benbakka · yassir moulzim el alaoui

Manuscrit expérimental révisé le 15 novembre 2026, mis à jour le 1er décembre 2026Document de projet non publié et non évalué par les pairs

## Résumé

Quatre approches de segmentation binaire sont comparées sur Kvasir-SEG : un prior spatial, TinyFCN, U-Net et U-Net++ compacts. Les 1 000 paires image-masque sont regroupées selon leur similarité avant un découpage figé en 697 images d’apprentissage, 151 de validation et 152 de test. À 128 × 128 pixels, deux configurations couplées de taux d’apprentissage et de perte sont évaluées pendant 20 époques par essai. U-Net est retenu sur validation (Dice 0,542); son Dice test de suivi atteint 0,545 contre 0,480 pour U-Net++. Une expérience distincte prolonge uniquement U-Net de 100 époques GPU avec plusieurs modifications du protocole. Elle atteint un Dice validation de 0,702 et un Dice test de suivi de 0,715, IC95 % image [0,679; 0,748]. Les analyses ajoutées révèlent un déséquilibre des tailles entre partitions, une amélioration surtout marquée sur les petites régions et la persistance d’erreurs de contour et de faux négatifs. Le Dice des régions occupant moins de 10 % de l’image passe de 0,405 à 0,709, alors que le gain moyen des grandes régions n’est pas établi. Le changement de résolution à l’inférence, sans réentraînement, dégrade les résultats de validation; cette observation ne permet pas de choisir la résolution d’apprentissage optimale. Les intervalles par image, les six essais et les mesures de latence sont documentés. Une campagne de réplication ultérieure entraîne depuis zéro U-Net et U-Net++ avec trois seeds, 100 époques au maximum et un protocole commun. La règle de sélection fixée avant l’accès au test désigne U-Net++ (Dice validation moyen 0,730 contre 0,726), mais cet écart de 0,005 est inférieur à l’étendue entre seeds de chaque architecture et son signe change selon la seed. Au test de suivi, U-Net obtient 0,734 ± 0,011 et U-Net++ 0,724 ± 0,022 (écarts-types entre seeds) : l’avance de U-Net observée à 20 époques n’est pas reproduite et aucune différence entre architectures n’est établie. Les trois U-Net entraînés depuis zéro dépassent le U-Net prolongé à seed unique. Trois seeds par architecture et un test déjà consulté interdisent toute conclusion confirmatoire ou clinique.

Mots-clés : segmentation biomédicale; Kvasir-SEG; U-Net; U-Net++; reproductibilité; analyse des erreurs.

## 1. Introduction

La segmentation binaire attribue une étiquette de premier plan ou d’arrière-plan à chaque pixel. Ici, le premier plan correspond au masque de polype annoté. L’objectif est de retenir une base neuronale pour un projet pédagogique en considérant le recouvrement, le coût et les limites de généralisation. Un Dice moyen amélioré ne prouve ni la préservation de détails pertinents ni une efficacité diagnostique. Les deux réseaux imposés par le sujet sont conservés et comparés à deux références de complexité différente.

Le travail distingue quatre niveaux de preuve : un comparatif initial à budget identique; une prolongation d’un seul réseau, qui modifie plusieurs facteurs; des analyses descriptives sans entraînement ajoutées lors de la révision; et une campagne de réplication à trois seeds (section 7) ajoutée ensuite. Cette séparation empêche d’interpréter un gain de la seconde expérience comme une démonstration causale de l’effet des époques, du GPU ou d’un mécanisme de régularisation.

## 2. Travaux connexes

Kvasir-SEG fournit des images endoscopiques et leurs masques pour l’étude de la segmentation de polypes [1]. U-Net associe encodeur, décodeur et connexions entre résolutions correspondantes [2]. U-Net++ introduit des chemins de connexion imbriqués [3]. Les versions compactes évaluées ici, sans préentraînement et sans supervision profonde de U-Net++, ne reproduisent pas toutes les configurations originales. Leurs scores ne sont pas directement comparables aux résultats publiés de ces architectures.


<!-- saut de page -->

## 3. Matériels et méthodes

### 3.1. Exploration, dimensions et découpage

Seul Kvasir-SEG est utilisé, conformément au sujet. Les contrôles de décodage, d’appariement et de dimensions acceptent 1 000 paires, sans rejet. Le manifeste conserve les identifiants, dimensions et empreintes. Les doublons exacts et images proches (dHash ≤ 3) sont réunis en composantes connexes avant séparation; sept paires proches sont détectées. Un groupe reste dans une seule partition. Aucun identifiant patient n’est disponible : ce contrôle ne démontre pas une séparation par patient ou séquence.

Tableau 1. Dimensions originales. Les minimums et maximums marginaux ne désignent pas nécessairement la même image.

| Dimension | Min. (px) | Médiane (px) | Max. (px) | P05-P95 (px) |
| --- | --- | --- | --- | --- |
| Largeur | 332 | 621 | 1920 | 547.0-627.0 |
| Hauteur | 352 | 530 | 1072 | 506.0-547.0 |

Figure 1a. Distributions des largeurs et hauteurs originales, en pixels; effectifs absolus et médianes explicites.

![Figure 1a. Distributions des largeurs et hauteurs originales, en pixels; effectifs absolus et médianes explicites.](../revision/original_dimensions.png)

Tableau 2. Tailles relatives des masques à 128 : effectifs et pourcentages dans chaque partition.

| Partition | n | <10 % | 10-30 % | ≥30 % |
| --- | --- | --- | --- | --- |
| Train | 697 | 312 (44.8 %) | 296 (42.5 %) | 89 (12.8 %) |
| Validation | 151 | 62 (41.1 %) | 76 (50.3 %) | 13 (8.6 %) |
| Test de suivi | 152 | 60 (39.5 %) | 63 (41.4 %) | 29 (19.1 %) |

Figure 1b. Surfaces annotées par partition; fréquences normalisées pour comparer des effectifs différents. Les tailles sont des surfaces relatives, pas des diamètres cliniques.

![Figure 1b. Surfaces annotées par partition; fréquences normalisées pour comparer des effectifs différents. Les tailles sont des surfaces relatives, pas des diamètres cliniques.](../revision/split_sizes.png)

Les grandes régions représentent 12,8 % du train, 8,6 % de la validation et 19,1 % du test : l’écart maximal est de 10,5 points. Les partitions ne sont donc pas équilibrées selon cette variable. Elles restent figées pour préserver la provenance et éviter un redécoupage opportuniste après consultation du test. Les résultats par strate sont nécessaires; le seul score global peut masquer un effet de composition.


<!-- saut de page -->

## 3.2. Réseaux et protocole commun

Les images RGB sont ramenées à 128 × 128 par interpolation bilinéaire et divisées par 255. Les masques JPEG sont binarisés au seuil 128 avant redimensionnement au plus proche voisin. Entrées : N × 3 × 128 × 128; cibles et logits : N × 1 × 128 × 128. La sigmoid donne une probabilité ensuite seuillée. La faible résolution peut supprimer des détails; elle n’est pas présentée comme optimale.

Prior spatial. Carte moyenne des masques train, indépendante de l’image. Ses 16 384 valeurs ne sont pas des paramètres de réseau. TinyFCN. Convolutions 3→8 (5 × 5), 8→8 (3 × 3), 8→1 (1 × 1), avec ReLU; 1 201 paramètres. Cette baseline neuronale conserve la résolution.

U-Net compact. Niveaux de 8/16/32/64 canaux, trois max-poolings et trois étages de décodage. Les résolutions de l’encodeur sont 128/64/32/16. Chaque bloc contient deux convolutions 3 × 3 et ReLU. Interpolation bilinéaire, concaténation des skips et tête 1 × 1; 122 113 paramètres. U-Net++ compact. Mêmes niveaux, avec concaténations denses imbriquées et tête sur le dernier nœud de pleine résolution; 140 033 paramètres. Aucun poids préentraîné ni supervision profonde.

Tableau 3. Comparatif initial : deux candidats par CNN, 20 époques chacun, six essais depuis zéro.

| Élément | Valeur |
| --- | --- |
| Optimisation / lot / seed | Adam / 16 / 2026; clipping de norme 1 |
| Candidat A | lr 0,001 et BCE |
| Candidat B | lr 0,003 et BCE + Dice |
| Sélection des poids | Meilleur Dice validation au seuil 0,5 |
| Calibration et choix | Seuil parmi0,3/0,5/0,7 puis architecture, sur validation |
| Budget et environnement | 20 époques par essai; CPU, quatre threads |
| Régularisation du comparatif | Pas de scheduler ni augmentation dans les six essais initiaux |

Le taux d’apprentissage et la perte sont couplés : il manque les cellules lr 0,001/BCE+Dice et lr 0,003/BCE pour une ablation factorielle. Aucune différence observée ne peut être attribuée exclusivement à un de ces facteurs. La comparaison reste une comparaison de configurations complètes; les essais manquants sont indiqués comme non réalisés.

### 3.3. Pertes, mesures et incertitude

La BCE utilise les logits. La perte combinée est BCE + [1 - moyenneimage((2 Σ p y + 1)/(Σ p + Σ y + 1))], où p = sigmoid(logit) et y est la cible. BCE et BCE+Dice ont des échelles différentes; leurs valeurs brutes ne permettent pas de classer les architectures.

Dice = 2TP/(2TP+FP+FN); IoU = TP/(TP+FP+FN) &nbsp; (1)

Précision = TP/(TP+FP); Rappel = TP/(TP+FN) &nbsp; (2)

Les scores sont calculés par image puis moyennés. Dice/IoU utilisent un epsilon de 10-7; précision/rappel valent zéro si leur dénominateur est nul. Les IC95 % descriptifs emploient 1 000 rééchantillonnages d’images, seed 2026; les différences appariées réutilisent les mêmes indices. Ces intervalles mesurent la dispersion liée aux images, pas la variabilité entre entraînements ni entre patients. Aucun ajustement pour comparaisons multiples n’est effectué.


<!-- saut de page -->

## 4. Dynamique des six essais initiaux

### 4.1. Pertes d’apprentissage et de validation

Figure 2. Les six essais : colonnes séparées pour BCE/lr 0,001 et BCE+Dice/lr 0,003. Bleu continu : train pendant les mises à jour; orange discontinu : validation en fin d’époque. Les axes de perte partent de zéro et leur borne supérieure varie par panneau; comparer les niveaux absolus entre pertes différentes serait incorrect.

![Figure 2. Les six essais : colonnes séparées pour BCE/lr 0,001 et BCE+Dice/lr 0,003. Bleu continu : train pendant les mises à jour; orange discontinu : validation en fin d’époque. Les axes de perte partent de zéro et leur borne supérieure varie par panneau; comparer les niveaux absolus entre pertes différentes serait incorrect.](../revision/six_trials_loss.png)

La perte train est une moyenne accumulée pendant les mises à jour; elle ne correspond pas exactement à l’évaluation du modèle final de l’époque. La validation utilise ce modèle de fin d’époque. Ce décalage de mesure peut participer aux écarts apparents entre courbes, sans suffire à expliquer les fluctuations. Une baisse de BCE peut coexister avec un Dice seuillé faible lorsque les probabilités restent sous le seuil.

Pour la prochaine expérience, il faudra journaliser train et validation avec le même modèle en fin d’époque, le Dice doux, plusieurs seuils prédéfinis sur validation, les quantiles des probabilités et la proportion de premier plan prédit. Ces diagnostics par époque n’existent pas tous dans l’historique initial; ils ne sont pas reconstruits artificiellement.


<!-- saut de page -->

## 4.2. Instabilité et rôle du seuillage

Figure 3. Dice validation des six essais au seuil 0,5, sur une échelle commune [0;1]. Aucun Dice train par époque n’a été enregistré dans cette première expérience. Les seuils du tableau final sont calibrés seulement après sélection des checkpoints.

![Figure 3. Dice validation des six essais au seuil 0,5, sur une échelle commune [0;1]. Aucun Dice train par époque n’a été enregistré dans cette première expérience. Les seuils du tableau final sont calibrés seulement après sélection des checkpoints.](../revision/six_trials_dice.png)

TinyFCN/BCE reste pratiquement à zéro au seuil 0,5. TinyFCN/BCE+Dice passe de 0,361 à l’époque 16 à 0,035 à l’époque 17, soit -0,326. La variation de ce score discontinu peut résulter du franchissement du seuil et d’une variation de l’étendue des masques. Un taux élevé et un déséquilibre de pixels sont des hypothèses plausibles, pas des causes démontrées; le protocole couplé et l’absence des checkpoints de chaque époque empêchent de les isoler.

Tableau 4. Diagnostic TinyFCN sur validation, checkpoints retenus seulement. Aucun seuil n’est modifié pour les résultats test.

| Checkpoint | Seuil | Dice val. | Surface prédite moyenne | Masques vides |
| --- | --- | --- | --- | --- |
| A/époque1 | 0.5 | 0.000 | 0.0 % | 100 % |
| A/époque1 | 0.7 | 0.000 | 0.0 % | 100 % |
| B/époque19 | 0.5 | 0.389 | 41.2 % | 0 % |
| B/époque19 | 0.7 | 0.000 | 0.0 % | 100 % |

Au checkpoint B retenu, le quantile95 % des probabilités vaut 0,511 : le score peut être sensible à un seuil proche. Au seuil 0,5, la surface prédite moyenne atteint41,2 % contre 15,3 % de surface annotée moyenne en validation. Ce constat confirme une sur-prédiction à ce checkpoint, sans établir le mécanisme exact de la chute de l’époque 17.


<!-- saut de page -->

## 5. Résultats comparatifs à 20 époques

Tableau 5. Scores test de suivi : moyenne [IC95 % image]. Validation sélectionne l’architecture; le test ne re-sélectionne pas le gagnant.

| Algorithme | Dice val. | Dice test [IC95 %] | IoU test [IC95 %] |
| --- | --- | --- | --- |
| TinyFCN | 0.389 | 0.398 [0.360; 0.437] | 0.277 [0.245; 0.311] |
| U-Net | 0.542 | 0.545 [0.511; 0.577] | 0.405 [0.372; 0.438] |
| U-Net++ | 0.478 | 0.480 [0.443; 0.518] | 0.348 [0.315; 0.383] |
| SpatialPrior | 0.365 | 0.384 [0.352; 0.417] | 0.259 [0.234; 0.285] |

Tableau 6. Dispersion entre images (écart-type) et précision/rappel macro-moyens du comparatif.

| Algorithme | SD Dice | SD IoU | Précision | Rappel |
| --- | --- | --- | --- | --- |
| TinyFCN | 0.232 | 0.202 | 0.340 | 0.794 |
| U-Net | 0.217 | 0.208 | 0.517 | 0.763 |
| U-Net++ | 0.235 | 0.214 | 0.478 | 0.696 |
| SpatialPrior | 0.210 | 0.166 | 0.430 | 0.466 |

U-Net est retenu sur validation (0,542 contre 0,478 pour U-Net++). L’écart de Dice test apparié vaut 0.066, IC95 % [0.046; 0.085]. Cela soutient ce choix dans le protocole observé, sans prouver une supériorité à budget long égal; la campagne de la section 7 ne la reproduit pas. Les scores absolus restent limités et leur dispersion entre images importante.

Figure 4. À gauche : Dice test de suivi [0;1], avec IC95 % image et valeurs numériques. À droite : nouvelles médianes de forward CPU, en millisecondes. Les grandeurs et échelles sont distinctes; la latence du prior correspond à une réplication de carte.

![Figure 4. À gauche : Dice test de suivi [0;1], avec IC95 % image et valeurs numériques. À droite : nouvelles médianes de forward CPU, en millisecondes. Les grandeurs et échelles sont distinctes; la latence du prior correspond à une réplication de carte.](../revision/comparison_readable.png)

TinyFCN présente un rappel élevé mais une précision faible, compatible avec des masques excessifs. Le prior spatial montre que la position habituelle des annotations fournit déjà une référence informative. Entre5 et20 époques, le Dice validation passe de 0,178 à 0,389 pour TinyFCN, de 0,475 à 0,542 pour U-Net et de 0,440 à 0,478 pour U-Net++. Les six nouveaux essais ont été relancés depuis zéro et leurs cinq premières époques reproduisent les mesures archivées; cela ne remplace pas plusieurs initialisations (voir section 7).


<!-- saut de page -->

## 5.1. Coût de calcul et nouvelles mesures CPU

Une nouvelle campagne chronométrique complète les anciennes médianes, dont les échantillons bruts n’avaient pas été conservés. Elle ne crée pas rétroactivement un écart-type pour les anciens7,290 et12,503 ms. Les mesures ci-dessous utilisent PyTorch en float32, CPU/quatre threads, batch1, dix forwards de chauffe puis50 passages sur dix images test fixes parcourues cinq fois. Les poids ne sont pas modifiés. La machine n’est pas un banc isolé et l’ordre des modèles est séquentiel; les fluctuations du système restent une limite.

Environnement CPU : Intel64 Family 6 Model 165 Stepping 2, GenuineIntel; PyTorch 2.6.0+cu124.

Tableau 7. Forward seul : tenseur déjà préparé, sans sigmoid ni seuillage. Millisecondes; SD = dispersion des 50 durées, pas variabilité d’entraînement.

| Modèle | P05 (ms) | P50 (ms) | P95 (ms) | SD (ms) |
| --- | --- | --- | --- | --- |
| SpatialPrior | 0.010 | 0.016 | 0.021 | 0.004 |
| TinyFCN | 0.789 | 0.971 | 2.789 | 2.851 |
| U-Net | 6.219 | 7.724 | 24.437 | 5.906 |
| U-Net++ | 10.927 | 13.593 | 24.182 | 4.972 |
| U-Net GPU final | 47.941 | 54.279 | 142.959 | 74.573 |

Tableau 8. Pipeline local : lecture/décodage, RGB/resize/normalisation, tenseur, forward, sigmoid et seuil. Millisecondes; SD = dispersion des 50 durées, pas variabilité d’entraînement.

| Modèle | P05 (ms) | P50 (ms) | P95 (ms) | SD (ms) |
| --- | --- | --- | --- | --- |
| SpatialPrior | 3.359 | 4.791 | 5.461 | 0.769 |
| TinyFCN | 6.049 | 6.871 | 17.356 | 3.779 |
| U-Net | 13.716 | 17.249 | 57.703 | 13.497 |
| U-Net++ | 21.184 | 23.733 | 39.154 | 7.840 |
| U-Net GPU final | 51.765 | 61.541 | 175.106 | 43.898 |

Le pipeline utilise des fichiers locaux déjà en cache; il exclut téléversement, HTTP, orchestration, écriture de sortie et interface. Il ne représente donc pas la latence utilisateur de bout en bout. Pour le prior, le calcul est la copie d’une carte et non l’exécution d’un CNN; la même préparation d’image est néanmoins incluse dans son pipeline local. Les deux chronométrages sont des séries séparées, leur différence n’est pas un estimateur apparié exact du prétraitement.

Tableau 9. Coûts historiques de l’entraînement initial; les temps ne proviennent pas de la nouvelle campagne CPU.

| Algorithme | Paramètres / valeurs | Essai retenu (s) | Recherche (s) |
| --- | --- | --- | --- |
| TinyFCN | 1 201 | 40.6 | 81.3 |
| U-Net | 122 113 | 324.3 | 649.6 |
| U-Net++ | 140 033 | 562.4 | 1176.3 |
| SpatialPrior | 16 384 | 0.1 | 0.0 |

Le checkpoint final U-Net présente un forward CPU plus lent dans cette campagne malgré une architecture identique : la cause de ce comportement n’a pas été isolée. Les durées dépendent aussi de l’état d’exécution et des calculs numériques, pas seulement du nombre de paramètres. Aucune accélération du modèle final n’est déduite de son entraînement sur GPU.


<!-- saut de page -->

## 6. U-Net prolongé : protocole et généralisation

L’audit initial, effectué sans entraînement au checkpoint19, donne Dice train 0,547, validation 0,542 et test 0,545. L’écart train-validation de 0,005, IC95 % image [-0,038;0,049], ne montre pas de décalage important à ce point; il ne garantit pas un comportement futur. Le raffinement initialise ce poids puis crée un nouvel Adam. Les100 époques sont supplémentaires, non un total incluant l’expérience initiale, et ne constituent pas une reprise exacte de l’ancien optimiseur.

Tableau 10. Configuration du raffinement U-Net; plusieurs facteurs changent simultanément.

| Élément | Valeur |
| --- | --- |
| GPU / logiciel | RTX2060,6Go; PyTorch2.6.0+cu124, CUDA12.4 |
| Optimisation / perte | Adam neuf; lr 0,0003; weight decay0,00001; BCE+Dice; lot 16 |
| Augmentations train | Flips H/V, rotations multiples de 90°, image/masque appariés |
| Scheduler / arrêt anticipé | Facteur0,5/patience 5/lr min.1e-6; arrêt patience 15, gain0,001 |
| Contrôles conservés | Même split et seed 2026; résolution128; seuil 0,3 figé |

Figure 5. Session GPU complète : perte BCE+Dice avec origine0; Dice sur [0;1]. Train et validation sont évalués avec le même modèle en fin d’époque. Ces axes ne sont plus tronqués.

![Figure 5. Session GPU complète : perte BCE+Dice avec origine0; Dice sur [0;1]. Train et validation sont évalués avec le même modèle en fin d’époque. Ces axes ne sont plus tronqués.](../revision/gpu_curves_full_scale.png)

Tableau 11. Checkpoint final GPU. Les IC test sont descriptifs et conditionnels à cet entraînement.

| Partition | Perte | Dice | IoU | Précision | Rappel |
| --- | --- | --- | --- | --- | --- |
| Train | 0.509 | 0.739 | 0.630 | 0.761 | 0.802 |
| Validation | 0.570 | 0.702 | 0.591 | 0.728 | 0.753 |
| Test de suivi | 0.615 | 0.715 | 0.595 | 0.754 | 0.762 |

Le meilleur checkpoint est l’époque supplémentaire100 après 628,99 s, à l’épuisement du budget; l’early stopping ne s’est pas déclenché. Dice test : 0.715 [0.679; 0.748]; IoU test : 0.595 [0.558; 0.631]. L’écart Dice train-validation final est0,037. Il n’indique pas un surapprentissage massif, mais une seed ne permet pas d’évaluer sa stabilité. Être meilleur au dernier point ne prouve ni convergence, ni gain à 150 époques; la reprise de ce raffinement et les entraînements répliqués sont rapportés en section 7.


<!-- saut de page -->

## 6.1. Erreurs du checkpoint final

Figure 6. Prédictions réelles du U-Net final (100 époques supplémentaires) : pire, cas médian supérieur et meilleur Dice test. Image, référence, prédiction et overlay; TP vert, FP rouge, FN bleu. Dice et IoU individuels sont indiqués. Les cas sont sélectionnés pour description, pas pour réglage.

![Figure 6. Prédictions réelles du U-Net final (100 époques supplémentaires) : pire, cas médian supérieur et meilleur Dice test. Image, référence, prédiction et overlay; TP vert, FP rouge, FN bleu. Dice et IoU individuels sont indiqués. Les cas sont sélectionnés pour description, pas pour réglage.](../revision/final_examples.png)

Tableau 12. Erreurs moyennes à 128 × 128 : FP/FN en pixels par image, F1 de contour et distance symétrique moyenne.

| Modèle | FP pixels | FN pixels | F1 contour | ASSD (px) | n ASSD |
| --- | --- | --- | --- | --- | --- |
| SpatialPrior | 1508.2 | 1683.6 | 0.094 | 15.62 | 152 |
| TinyFCN | 4850.4 | 756.2 | 0.121 | 17.31 | 152 |
| U-Net | 1722.1 | 942.9 | 0.254 | 11.52 | 151 |
| U-Net++ | 2028.1 | 1128.1 | 0.216 | 13.36 | 152 |
| U-Net GPU final | 469.9 | 966.0 | 0.508 | 7.08 | 151 |

Le contour est le masque moins son érosion4-connexe. La précision/rappel de contour autorise une distance euclidienne de 2 pixels, puis leur F1 est moyenné par image. ASSD est la moyenne des deux distances moyennes entre contours; elle est indéfinie si un contour est vide et n’est agrégée que sur les cas indiqués. Une prédiction vide a un F1 contour nul si la référence est non vide. Ces distances au maillage128 ne sont pas des distances physiques.

Du U-Net initial au final, les FP moyens chutent de 1722,1 à 469,9 pixels/image, mais les FN passent de 942,9 à 966,0. Le F1 contour progresse de 0,254 à 0,508; ASSD diminue de 11,52 à 7,08 pixels sur151 cas non vides. Le gain global ne correspond donc pas à une amélioration de toutes les erreurs. Une prédiction finale vide persiste; les exemples et statistiques requièrent une inspection humaine avant toute interprétation médicale.


<!-- saut de page -->

## 6.2. Taille des régions et sensibilité à la résolution

Tableau 13. Test de suivi par surface de référence à 128. Dice initial/final : moyenne [IC95 %]; IoU final moyen.

| Strate | n | Dice U-Net initial | Dice U-Net final | IoU final |
| --- | --- | --- | --- | --- |
| <10% | 60 | 0.405 [0.357; 0.459] | 0.709 [0.658; 0.759] | 0.582 |
| 10-30% | 63 | 0.628 [0.586; 0.670] | 0.754 [0.699; 0.803] | 0.644 |
| >=30% | 29 | 0.655 [0.585; 0.721] | 0.640 [0.537; 0.727] | 0.514 |

Figure 7. Initial contre final, sur les mêmes images de chaque strate. IC95 % image sur Dice; les effectifs varient selon la strate. Les bornes des deux indicateurs sont [0;1].

![Figure 7. Initial contre final, sur les mêmes images de chaque strate. IC95 % image sur Dice; les effectifs varient selon la strate. Les bornes des deux indicateurs sont [0;1].](../revision/final_size_strata.png)

Le changement apparié de Dice vaut +0,305 [0,246;0,361] pour les petites régions et +0,126 [0,086;0,166] pour les moyennes. Pour les grandes régions : -0,014 [-0,092;0,055], intervalle contenant zéro. Le raffinement profite donc surtout aux petites régions observées; un gain pour les grandes n’est pas établi. Il ne s’agit ni d’un effet causal de la taille ni d’une mesure de diamètre lésionnel. Les IC complets Dice/IoU/contours et différences appariées sont conservés dans les JSON.

### 6.3. Sensibilité exploratoire à l’inférence, sans réentraînement

Tableau 14. Même checkpoint final entraîné à 128, seuil 0,3, mêmes151 images de validation. Probabilités réinterpolées sur les masques originaux pour un maillage d’évaluation commun.

| Entrée (pixels) | Résolution train | Dice grille originale [IC95 %] | IoU grille originale [IC95 %] |
| --- | --- | --- | --- |
| 128 ×128 | 128 × 128 | 0.702 [0.660; 0.744] | 0.591 [0.549; 0.634] |
| 256 ×256 | 128 × 128 | 0.548 [0.510; 0.586] | 0.415 [0.380; 0.451] |
| 352 ×352 | 128 × 128 | 0.386 [0.353; 0.419] | 0.261 [0.235; 0.288] |

Sur la grille originale, le Dice validation vaut0,702 à 128,0,548 à 256 et0,386 à 352. Ce test mesure un changement d’échelle subi par un modèle appris à 128, pas l’effet de former un modèle à haute résolution. Il ne prouve pas que128 soit optimal. Les masques natifs sont binarisés à 128; les probabilités sont réinterpolées bilinéairement avant le seuil 0,3. Les scores sur chaque grille d’entrée figurent séparément dans le JSON. Aucun test supplémentaire n’est utilisé pour choisir une nouvelle résolution.


<!-- saut de page -->

## 7. Campagne de réplication à trois seeds

Cette campagne répond à la principale limite des sections 5 et 6 : une seule initialisation par architecture. Elle a été exécutée le 16 novembre 2026, après la révision du 15 novembre; ses résultats sont donc absents de la version précédente de ce manuscrit, conservée dans revision/archive_before_seed_campaign. Les six réseaux sont entraînés depuis zéro; aucun poids des sections 5 et 6 n’est réutilisé.

### 7.1. Protocole

Tableau 15. Protocole commun de la campagne de réplication, figé dans replication_protocol.json avant l’entraînement.

| Élément | Valeur |
| --- | --- |
| Réseaux | U-Net compact (122 113 paramètres) et U-Net++ compact (140 033), architectures inchangées |
| Seeds / initialisation | 2026, 2027, 2028; depuis zéro, sans reprise de poids |
| Partition / prétraitement | Même partition 697/151/152 (SHA-256 1ae2f8e3…); RGB 128 × 128; masques binaires |
| Optimisation / perte | Adam; lr initial 0,001; weight decay 0,00001; BCE + Dice; lot 16; clipping de norme 1; float32 |
| Augmentations train | Flips H/V et rotations multiples de 90°, image/masque appariés, apprentissage seulement |
| Budget | 100 époques au maximum par réseau |
| Scheduler / arrêt anticipé | ReduceLROnPlateau (max; facteur 0,5; patience 8; lr min. 1e-6) et arrêt anticipé (patience 20; gain 0,001), actifs à partir de l’époque 30 |
| Checkpoint / seuil | Meilleur Dice validation au seuil 0,5; puis seuil parmi 0,3/0,5/0,7 choisi sur validation |
| Choix d’architecture | Dice validation calibré moyen sur les trois seeds; résultats de validation verrouillés avant tout accès au test |
| Matériel / suivi | RTX 2060, 6 Go; PyTorch 2.6.0+cu124; déterminisme CUDA en mode avertissement; W&B hors ligne |

Ce protocole modifie simultanément plusieurs facteurs par rapport au comparatif initial (Tableau 3) : augmentations, scheduler, budget cinq fois plus long et combinaison lr 0,001 avec BCE+Dice, absente des candidats A et B. Il ne constitue donc ni une répétition du comparatif à 20 époques, ni l’ablation factorielle lr/perte. Il diffère aussi du raffinement de la section 6 (départ de zéro, lr 0,001, scheduler à partir de l’époque 30, seuil calibré au lieu d’être fixé à 0,3).

### 7.2. Résultats

Tableau 16. Les six entraînements : meilleure époque sur 100, seuil calibré, Dice train et validation du checkpoint retenu, scores test de suivi et durée d’entraînement GPU.

| Réseau | Seed | Meilleure époque | Seuil | Dice train | Dice val. | Dice test | IoU test | Durée (s) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| U-Net | 2026 | 86 / 100 | 0.5 | 0.773 | 0.731 | 0.746 | 0.634 | 526 |
| U-Net | 2027 | 99 / 100 | 0.5 | 0.732 | 0.713 | 0.725 | 0.607 | 517 |
| U-Net | 2028 | 98 / 100 | 0.5 | 0.757 | 0.733 | 0.732 | 0.620 | 519 |
| U-Net++ | 2026 | 96 / 100 | 0.5 | 0.747 | 0.747 | 0.734 | 0.617 | 1093 |
| U-Net++ | 2027 | 98 / 100 | 0.7 | 0.724 | 0.714 | 0.700 | 0.585 | 1094 |
| U-Net++ | 2028 | 99 / 100 | 0.3 | 0.745 | 0.731 | 0.739 | 0.629 | 1096 |

Tableau 17. Moyenne ± écart-type entre seeds (échantillon, n = 3) par architecture.

| Réseau | Dice val. | Dice test | IoU test | Précision test | Rappel test |
| --- | --- | --- | --- | --- | --- |
| U-Net | 0.726 ± 0.011 | 0.734 ± 0.011 | 0.620 ± 0.014 | 0.793 ± 0.007 | 0.772 ± 0.013 |
| U-Net++ | 0.730 ± 0.016 | 0.724 ± 0.022 | 0.610 ± 0.023 | 0.770 ± 0.006 | 0.775 ± 0.037 |

Tableau 18. Différence U-Net++ moins U-Net, seed par seed (mêmes seeds, même partition).

| Mesure | Seed 2026 | Seed 2027 | Seed 2028 | Moyenne |
| --- | --- | --- | --- | --- |
| Dice validation | +0.016 | +0.002 | -0.003 | +0.005 |
| Dice test de suivi | -0.012 | -0.025 | +0.007 | -0.010 |

La règle fixée avant l’accès au test désigne U-Net++ : Dice validation calibré moyen 0,730 pour U-Net++ contre 0,726 pour U-Net, soit 0,005 d’écart. Cet écart est inférieur à l’étendue entre seeds de chaque architecture (0,020 pour U-Net, 0,032 pour U-Net++) et son signe change selon la seed (Tableau 18); U-Net++ est supérieur pour 2 seeds sur 3. La sélection du checkpoint, du seuil et de l’architecture utilise les mêmes 151 images de validation : l’optimisme de ce choix n’est pas corrigé.

Au test de suivi, U-Net atteint 0,734 ± 0,011 et U-Net++ 0,724 ± 0,022 (moyenne ± écart-type entre seeds). La différence moyenne U-Net++ moins U-Net vaut -0,010; U-Net++ est supérieur pour 1 seed sur 3. Un bootstrap apparié sur les 152 images, appliqué au Dice moyenné sur les trois seeds, donne -0,010 [-0,024; 0,003]. Cet intervalle contient zéro et ne mesure que la dispersion liée aux images, conditionnellement aux six réseaux : il ne tient pas compte de la variabilité d’entraînement. Avec trois seeds, aucun test d’hypothèse n’est calculé. Les classements de validation (U-Net++) et de test (U-Net) sont opposés, mais aucun n’est distinguable de la variabilité entre seeds.

À 20 époques, U-Net devançait U-Net++ de 0.066 Dice test (IC95 % image [0.046; 0.085], une seule seed; Tableau 5). Cette avance n’est pas reproduite à 100 époques avec trois seeds. Elle peut refléter le budget court, l’unique initialisation ou la configuration : ces explications n’ont pas été isolées, puisque la campagne change simultanément les augmentations, le scheduler, le taux d’apprentissage et le budget.

Figure 8. Dice par époque des six entraînements de la campagne, au seuil 0,5, sur l’échelle commune [0;1]. Trait plein : validation; pointillé : train, évalué avec le même modèle en fin d’époque. Ligne verticale pointillée : début du scheduler et de l’arrêt anticipé (époque 30).

![Figure 8. Dice par époque des six entraînements de la campagne, au seuil 0,5, sur l’échelle commune [0;1]. Trait plein : validation; pointillé : train, évalué avec le même modèle en fin d’époque. Ligne verticale pointillée : début du scheduler et de l’arrêt anticipé (époque 30).](../revision/replication_dice_curves.png)

Aucun des six entraînements ne s’arrête avant la limite de 100 époques; les meilleures époques se situent entre 86 et 99. Les courbes de validation de la Figure 8 restent en tendance croissantes et bruitées jusqu’à la fin. La convergence n’est donc pas établie : un budget plus long pourrait modifier les scores et peut-être leur ordre. La dispersion entre seeds est du même ordre que les écarts entre architectures (écart-type test 0,011 pour U-Net, 0,022 pour U-Net++), ce qui montre qu’une seule seed ne suffisait pas à classer les deux réseaux.

Le seuil calibré vaut 0,5 pour les trois U-Net; il vaut 0,5, 0,7, 0,3 pour U-Net++ aux seeds 2026, 2027 et 2028. L’écart de Dice validation entre les trois seuils atteint 0,015 (U-Net++, seed 2027). À budget maximal identique, l’entraînement GPU dure en moyenne 521 s pour U-Net et 1094 s pour U-Net++ (× 2,1); le forward CPU médian du Tableau 7 vaut 7,7 ms contre 13,6 ms. Ces temps ne proviennent pas d’une campagne chronométrique contrôlée.

Seules les métriques globales sont rapportées pour ces six réseaux : ni strates de taille, ni erreurs de contour, ni latence n’ont été recalculées. Le test de suivi, déjà observé, ne constitue pas une confirmation indépendante.

### 7.3. Position par rapport au U-Net prolongé

Le raffinement de la section 6 (reprise du checkpoint de l’époque 19, lr 0,0003, seuil fixé à 0,3, seed 2026) atteint 0,702 en validation et 0,715 au test de suivi. Les trois U-Net entraînés depuis zéro dépassent ces deux valeurs (validation 0,713-0,733; test 0,725-0,746). Les protocoles diffèrent par plusieurs facteurs (point de départ, lr, scheduler, seuil, budget total) : cette observation n’en identifie aucun, mais elle montre que la reprise d’un checkpoint à 20 époques n’est pas nécessaire pour atteindre ce niveau, et que le score du U-Net prolongé ne peut pas être attribué à ce seul protocole de raffinement.

La reprise de ce même raffinement (continuation_unet_150) s’est arrêtée par arrêt anticipé après 115 époques supplémentaires au total, avec un meilleur point à l’époque 110 : Dice validation 0,7029 et test de suivi 0,7194. Le gain de validation par rapport à la version à 100 époques est de 0,0005, soit moins que l’amélioration minimale de 0,001 exigée par l’arrêt anticipé; le test n’a pas servi à décider de cette prolongation. Ce résultat répond à la réserve de la section 6 sur un éventuel gain à 150 époques : il n’est pas observé pour cette seed.

## 8. Limites, expériences nécessaires et conclusion

### 8.1. Expériences non réalisées

Tableau 19. Plan d’expériences et statut mis à jour. Seule la ligne « Stabilité des architectures » s’appuie sur des résultats d’entraînement, rapportés en section 7; aucune autre ligne ne constitue un résultat.

| Question | Plan contrôlé et statut |
| --- | --- |
| Effet lr/perte | Plan 2 × 2 : lr{0,001;0,003} × perte{BCE;BCE+Dice}; mêmes seeds/split/budget. Deux cellules initiales manquent. La campagne de la section 7 utilise lr 0,001 avec BCE+Dice mais change aussi augmentations, scheduler et budget : ce n’est pas l’ablation. Non réalisé. |
| Résolution d’apprentissage | Former séparément à 128/256/352 depuis zéro, augmentations et budget d’optimisation contrôlés; publier mémoire, temps et scores sur grille commune. Non réalisé. |
| Origine du gain prolongé | À départ de poids identique : contrôle sans ajouts, puis Adam/LR, augmentation, scheduler, weight decay, budget; interactions ensuite. Non réalisé; la campagne montre seulement que des entraînements depuis zéro atteignent un niveau supérieur (section 7.3). |
| Stabilité des architectures | Partiellement réalisée (section 7) : seeds 2026/2027/2028 sur la même partition, depuis zéro, protocole commun, moyenne/SD entre seeds et écarts par seed. Non réalisé : davantage de seeds pour une inférence, répétition du comparatif à 20 époques, budget supérieur à 100 époques (courbes encore croissantes). |
| Confirmation indépendante | Un test non consulté, défini avant expériences; groupes patients si disponibles. Le test courant reste un suivi. Non réalisé. |

Dans l’ablation du raffinement, tous les bras doivent avoir le même budget maximal et la même règle de choix sur validation; le test ne doit pas servir au choix des modifications. Une analyse séquentielle peut explorer des facteurs mais ne remplace pas un plan factoriel pour leurs interactions. Pour les résolutions, ajuster le batch pour mémoire change aussi le protocole : il faut alors documenter batch effectif et nombre de mises à jour, et conserver une règle commune de mesure.

### 8.2. Portée des conclusions

Le test a été observé lors des expériences de 5 puis 20 époques, du raffinement et de la campagne de réplication. Ses intervalles ne sont pas une confirmation indépendante; des analyses supplémentaires du même test ne corrigent pas ce problème. Les tailles sont déséquilibrées, les patients ne sont pas identifiés et seules trois initialisations par architecture sont disponibles, dans la campagne seulement (une seule pour le comparatif initial et le raffinement). Les contrôles GPU valident l’exécution, pas la généralisation. Le déterminisme CUDA en mode avertissement ne garantit pas une identité bit à bit sur toute machine.

Deux conclusions de développement coexistent et ne doivent pas être confondues. À 20 époques et avec une seule seed, U-Net est retenu sur validation (Tableau 5). À 100 époques avec trois seeds depuis zéro, la règle fixée avant le test désigne U-Net++ (0,730 contre 0,726), mais l’écart est inférieur à la variabilité entre seeds, le classement s’inverse au test de suivi (0,724 contre 0,734) et aucune différence n’est établie. U-Net est environ 2,1 fois moins long à entraîner et 1,8 fois plus rapide en forward CPU dans nos mesures non contrôlées; le choix entre les deux relève donc d’un arbitrage coût/précision, non d’un écart de performance démontré. Le Dice test de suivi du U-Net prolongé (0,715) est dépassé par les trois U-Net de la campagne (0,725-0,746) : ce niveau ne peut pas être attribué au seul protocole de raffinement. Les analyses de la section 6 (gain sur les petites régions, faux positifs réduits, faux négatifs persistants, absence de gain établi sur les grandes régions) portent sur ce réseau à seed unique et n’ont pas été répétées sur les six réseaux de la campagne. Aucune validation clinique n’est disponible. Les microservices/Flutter sont spécifiés dans le dépôt; leur intégration n’est pas validée par cette étude.

### Reproductibilité et disponibilité

Notebook exécuté : comparaison CPU. Session GPU : script, configurations, historique et sauvegardes de reprise. Révision : analyze_reviewer_revision.py puis make_scientific_article.py; inférence seulement, zéro époque et zéro pas d’optimiseur. Campagne de réplication : train_robustness_campaign.py (protocole figé dans replication_protocol.json, vérification PASS, partition identique); synthèse par analyze_replication_campaign.py, qui lit uniquement les JSON de runs/robustness_20261116 (zéro époque). Les empreintes des anciens checkpoints sont inchangées; données et poids restent locaux. Empreinte SHA256 du poids final du raffinement :e9ab119698ce8a966243e57951a050f049b9a57ef15e49dd2974a77d9ae04f8c.

Empreintes SHA256 des six meilleurs poids de la campagne (12 premiers caractères) : U-Net seed 2026 : adbe942c385e; U-Net seed 2027 : 87d48f3a8b14; U-Net seed 2028 : 3eb653da3e41; U-Net++ seed 2026 : d54e9cd05d70; U-Net++ seed 2027 : 59f2a0a7d895; U-Net++ seed 2028 : f5cbc0018c87.

Suivi W&B du raffinement (campagne de réplication hors ligne) : medvision-smart-segmentation / dziw8sgw

## Références

[1] D. Jha et al. Kvasir-SEG: A Segmented Polyp Dataset. MMM,2020. arXiv:1911.07069. Données : datasets.simula.no/kvasir-seg/.

[2] O. Ronneberger, P. Fischer, T. Brox. U-Net: Convolutional Networks for Biomedical Image Segmentation. MICCAI,2015. arXiv:1505.04597.

[3] Z. Zhou, M. M. R. Siddiquee, N. Tajbakhsh, J. Liang. UNet++: A Nested U-Net Architecture for Medical Image Segmentation. DLMIA,2018. arXiv:1807.10165.
