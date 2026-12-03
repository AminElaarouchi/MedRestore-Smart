# Réponse aux 15 remarques scientifiques

Révision du 15 novembre 2026. Auteurs : Amin EL aarouchi, youness benbakka, yassir moulzim el alaoui.

L'article révisé compte 11 pages. Les anciens poids et partitions restent figés. Aucune nouvelle époque d'entraînement, aucun pas d'optimiseur et aucune calibration sur le test n'ont été exécutés pendant cette révision. Les nouveaux résultats proviennent d'inférences des checkpoints existants, d'historiques conservés ou de statistiques des données. Le test a déjà été observé : aucune de ces analyses ne le transforme en validation indépendante.

## 1. Résolution 128 / 256 / 352 — réponse partielle, entraînements à réaliser

Section 6.3, tableau 14 : même checkpoint final appris à128, seuil0,3 fixe, 151 images de validation. Les probabilités sont réinterpolées bilinéairement sur les masques originaux, binarisés à128, avant seuillage : la grille d'évaluation est commune. Dice original : 0,702 / 0,548 / 0,386; IoU : 0,591 / 0,415 / 0,261. Les scores sur chaque grille d'entrée sont également disponibles.

Cette expérience mesure la sensibilité d'un checkpoint à une nouvelle échelle; elle ne compare pas des modèles formés à chaque résolution et ne démontre pas que128 est optimal. Un véritable comparatif d'apprentissage à128/256/352 reste proposé au tableau15, avec mêmes partitions, seeds, nombre de mises à jour/batch effectif documentés et grille de mesure commune.

Preuve : [sensibilité et IC](../revision/resolution_inference_sensitivity.json).

## 2. Dimensions et surfaces annotées — corrigé

Tableau1 et figure1a : largeur min./médiane/max. =332/621/1920 pixels; hauteur =352/530/1072 pixels, avec percentiles et axes en pixels/effectifs. Les extrema marginaux ne décrivent pas forcément la même image. Figure1b : surfaces annotées séparées par partition et fréquences normalisées.

Preuve : [distribution des données](../revision/dataset_distribution.json).

## 3. Comparabilité des tailles dans les partitions — vérifié, déséquilibre explicité

Tableau2 : train 312/296/89, validation 62/76/13, test60/63/29 pour les classes <10 %, 10–30 %, ≥30 % de surface. Les grandes régions représentent12,8 %/8,6 %/19,1 %. Les partitions ne sont pas équilibrées : écart maximal10,5 points. Aucun redécoupage après observation du test n'est effectué. Les résultats sont complétés par strate. La taille relative d'un masque ne mesure pas un diamètre clinique.

## 4. Instabilité de TinyFCN — diagnostic approfondi, cause non isolée

Figure3 : les six essais sont montrés, Dice validation sur[0;1]. La configuration BCE/lr0,001 reste presque nulle au seuil0,5. Avec BCE+Dice/lr0,003, chute0,361→0,035 entre époques16 et17. Le tableau4 montre le comportement des checkpoints disponibles sur validation : le checkpoint BCE ne prédit aucun premier plan à0,5; le checkpoint BCE+Dice retenu prédit en moyenne41,2 % de la surface contre15,3 % annotés. Son quantile95 % des probabilités vaut0,511.

Les hypothèses taux/perte, déséquilibre et franchissement du seuil sont discutées, sans causalité affirmée. Les snapshots/probabilités de chaque époque n'ont pas été conservés : la cause exacte de la chute n'est pas reconstructible sans nouveaux essais.

Preuves : [historique des chutes](../revision/historical_instability.json), [diagnostic sur validation](../revision/tinyfcn_validation_diagnostic.json).

## 5. Échelles des pertes et Dice — corrigé

Figure2 : six pertes, avec couleur/style train-validation et nom exact BCE ou BCE+Dice. Figure3 : six Dice validation au seuil0,5, échelle[0;1]. Les deux indicateurs sont séparés. Le Dice train par époque n'existe pas dans le comparatif initial et n'est pas inventé. Train pendant mises à jour et validation en fin d'époque ne sont pas strictement des mesures du même modèle.

## 6. Confusion lr / perte — limite maintenue, factoriel non exécuté

Tableau15 : plan2×2 {0,001;0,003} × {BCE;BCE+Dice}, mêmes partitions/seeds/budgets. Les cellules0,001/BCE+Dice et0,003/BCE manquent dans l'expérience initiale. L'article compare des configurations complètes et n'attribue aucune différence exclusivement à lr ou à la perte. Aucun résultat d'ablation n'est fabriqué.

## 7. Faux positifs, faux négatifs et contours — complété

Section6.1, tableau12 : analyse des quatre modèles initiaux et du U-Net final, pixels FP/FN, F1 de contour avec tolérance euclidienne2px à128, ASSD en pixels pour les contours non vides. Du U-Net initial au final, FP1722,1→469,9 pixels/image mais FN942,9→966,0; F1 contour0,254→0,508. Un gain Dice n'améliore donc pas nécessairement toutes les erreurs. Méthodes, cas vides et effectifs ASSD sont explicités.

Preuve : [mesures par image et résumés](../revision/error_analysis_all_models.json).

## 8. Dispersion Dice / IoU de toutes les architectures — corrigé

Tableaux5 et6 : moyennes, IC95 % bootstrap et écarts-types entre images pour les quatre comparateurs. Les valeurs CPU proviennent du CSV original par image; le final est re-mesuré par inférence et vérifié contre son résultat antérieur. Bootstrap1000, seed2026. Ces IC sont conditionnels aux poids et ne représentent ni variabilité entre seeds, ni incertitude patient.

Preuves : [IC du comparatif](../revision/comparison_confidence_intervals.json), [IC final](../revision/error_analysis_all_models.json).

## 9. Lisibilité de la comparaison — corrigé

Figure4 agrandie : Dice[0;1] avec IC, et forward CPU en millisecondes dans un panneau distinct. Les valeurs sont inscrites au-dessus des barres et les unités explicites. Les échelles ne sont pas directement comparables. Le graphique de latence utilise la nouvelle campagne, pas une dispersion inventée sur les anciennes mesures.

## 10. Distribution des temps et coût du pipeline — nouvelle campagne réalisée

Tableaux7 et8 : P05/P50/P95/SD pour50 mesures par modèle, dix images fixes parcourues cinq fois, dix forwards de chauffe, batch1, float32, CPU/quatre threads. Le forward seul est séparé du pipeline local : lecture/décodage, conversion RGB, resize/normalisation, tenseur, réseau, sigmoid et seuil. Cache local chaud; pas d'HTTP, upload, écriture ni interface. Les deux séries ne forment pas une différence appariée du coût de préparation.

Le banc n'est pas isolé et les modèles passent séquentiellement; les limites sont affichées. Le final présente une latence CPU accrue dans cette campagne malgré la même architecture, sans cause attribuée. Les durées historiques d'entraînement restent au tableau9. Les anciennes médianes7,290/12,503ms ne reçoivent pas de dispersion rétroactive.

Preuves : [protocole et distributions](../revision/latency_summary.json), [250 échantillons bruts](../revision/latency_raw.csv).

## 11. Attribution de l'amélioration GPU — limite explicite, ablations non exécutées

Sections6 et7 : warm start avec nouvel Adam, lr/decay/augmentation/scheduler/budget modifiés. Le gain est attribué à la configuration complète, pas au GPU ni uniquement aux époques. Un plan de bras contrôlés depuis les mêmes poids, puis d'interactions, est proposé au tableau15. Il reste à exécuter.

## 12. Axes tronqués du raffinement — corrigé

Figure5 : perte BCE+Dice partant de zéro; Dice sur[0;1]. Courbes reconstruites uniquement depuis l'historique réel. Le meilleur checkpoint au dernier point ne prouve pas la convergence.

## 13. Surapprentissage et seeds — réponse partielle

Écart final train-validation0,037, dispersion par image et limites explicites. Aucun certificat d'absence de surapprentissage n'est donné. Le tableau15 propose au moins2026/2027/2028, moyenne/SD entre runs et différences appariées. Ces nouvelles initialisations n'ont pas été entraînées. Un bootstrap d'images ne les remplace pas.

## 14. Exemples du modèle final — corrigé par inférence réelle

Figure6 : pire/cas médian supérieur/meilleur selon le Dice du checkpoint GPU final, avec image, référence, prédiction et overlay TP vert/FP rouge/FN bleu. Dice et IoU individuels affichés. Les identifiants et scores des cas sont sauvegardés; cette sélection descriptive ne modifie ni poids ni seuil. Elle ne constitue pas une validation humaine des masques.

Preuve : [cas illustrés](../revision/qualitative_examples.json).

## 15. Taille des régions après raffinement et test consulté — analyse réalisée

Tableau13 et figure7 : petites régions Dice0,405→0,709, moyennes0,628→0,754, grandes0,655→0,640. Différence appariée petite+0,305[0,246;0,361], moyenne+0,126[0,086;0,166], grande−0,014[−0,092;0,055]. Un gain des grandes régions n'est pas établi. IC Dice/IoU/contours disponibles pour chaque strate; mêmes images initial/final.

La conclusion rappelle que le test déjà vu ne devient pas une confirmation indépendante. Une future confirmation doit utiliser un protocole préspécifié et des données non consultées, avec groupes patients si disponibles.

Preuve : [changements appariés par taille](../revision/paired_size_changes.json).

## Reproduction et vérification

Depuis la racine du projet, avec l'environnement et les données/poids existants :

```powershell
.venv-seg/Scripts/python research/medvision/analyze_reviewer_revision.py
.venv-seg/Scripts/python research/medvision/make_scientific_article.py
.venv-seg/Scripts/python research/medvision/verify_reviewer_revision.py
```

Aucun entraînement n'est appelé par ces scripts. Les timings changent avec l'environnement; les résultats descriptifs sont figés dans `revision/`. La version précédente de l'article est conservée dans `revision/archive_before_review/`.
