# Entraînement complémentaire du 16 novembre 2026

La demande utilisateur autorise de nouveaux entraînements de segmentation MedVision. Cette campagne ne modifie ni les API de débruitage MedRestore ni les anciens poids. Aucun mock n'est utilisé pour l'apprentissage; seules les données Kvasir-SEG déjà téléchargées sont utilisées.

## 1. Reprise du modèle existant

Les fichiers `last_resume.pt`, `best_weights.pt` et `config.json` de `runs/unet_gpu_warmstart100/` ont été copiés dans `runs/robustness_20261116/continuation_unet_150/`. L'ancien dossier est préservé et ses empreintes sont enregistrées dans `campaign_plan.json`.

La commande réelle a été :

```powershell
.venv-seg/Scripts/python research/medvision/train_unet_gpu.py --max-epochs 150 --resume --run-dir research/medvision/runs/robustness_20261116/continuation_unet_150
```

Le modèle, Adam, le scheduler, les compteurs et les RNG ont été restaurés depuis l'époque supplémentaire100. Le budget était de50 nouvelles époques au maximum. L'arrêt anticipé a effectivement arrêté cette reprise à115, avec meilleur checkpoint à110. Il s'agit d'époques supplémentaires depuis le checkpoint CPU19, pas de115 époques totales depuis zéro. Le déterminisme CUDA reste en mode avertissement : reprendre exactement les états ne garantit pas l'identité bit à bit sur toute machine.

Résultats mesurés au meilleur checkpoint : Dice train0,7464, validation0,7029 et test de suivi0,7194; IoU test0,5990. Le gain validation sur l'expérience100 époques est inférieur à0,001 et n'est pas une preuve de progrès significatif. Le test était déjà consulté; il ne sert pas à prolonger le budget ou à re-sélectionner les poids.

## 2. Campagne de réplications contrôlées

Le processus `train_robustness_campaign.py` exécute séquentiellement les six couples :

| Seed | Premier réseau | Second réseau |
|---|---|---|
| 2026 | U-Net | U-Net++ |
| 2027 | U-Net | U-Net++ |
| 2028 | U-Net | U-Net++ |

Ces six réseaux repartent de zéro; ils ne réutilisent pas les poids prolongés. Ils ont un protocole commun, figé dans `replication_protocol.json` avant leur entraînement :

- Même partition697/151/152, même RGB128 et masques binaires, mêmes architectures compactes.
- Adam, lr initial0,001, weight decay0,00001, BCE+Dice, batch16, clipping1, float32.
- Flips H/V et rotations90° appariés uniquement en apprentissage; permutations et transformations reproductibles par seed.
- Validation et train évalués avec le même modèle en fin d'époque.
- Budget maximal100 époques par réseau. Le scheduler et le compteur d'arrêt anticipé commencent à l'époque30 pour laisser les premières probabilités de premier plan émerger. Scheduler : facteur0,5, patience8, minimum1e-6. Arrêt : patience20, amélioration minimale0,001.
- Meilleur checkpoint selon Dice validation au seuil0,5. Calibration finale du seuil parmi0,3/0,5/0,7 sur validation pour chacun.
- Architecture choisie par moyenne du Dice validation calibré des trois seeds. Les six résultats de validation sont verrouillés dans `validation_selection.json` avant chargement du test pour cette campagne.
- Évaluation des six checkpoints sur le test de suivi après ce verrouillage. Publication de chaque seed et moyenne/écart-type entre seeds; aucun seed défavorable n'est omis.

Le protocole modifie plusieurs facteurs par rapport au comparatif CPU initial : il ne constitue pas l'ablation factorielle lr/perte manquante. Il ne traite pas encore l'entraînement à256/352. La nouvelle comparaison a le même budget maximal et la même règle d'arrêt pour les deux réseaux; les nombres d'époques réellement exécutés peuvent différer. Trois seeds fournissent une première estimation de stabilité, pas une garantie statistique ou clinique.

## Suivi et reprise

La campagne a été démarrée en tâche de fond, sur RTX2060, après un préflight réussi. Les journaux W&B sont hors ligne : aucune clé n'est configurée dans l'environnement; aucun secret n'est écrit dans les sources. Les fichiers JSON locaux font foi.

```powershell
Get-Content research/medvision/runs/robustness_20261116/status.json
Get-Content research/medvision/runs/robustness_20261116/stdout.log -Tail 5
```

Chaque sous-dossier contient `config.json`, `history.json`, `status.json`, `best_weights.pt` et `last_resume.pt` (optimiseur/scheduler/RNG inclus). `result.json` contient la validation; `followup_test.json` est créé seulement après entraînement et sélection des six runs. À la fin : `comparison.json`, `verification.json` et courbes par run. Les anciens checkpoints ne sont pas remplacés et aucun modèle n'est automatiquement déployé.

Ne pas lancer une deuxième copie. Si le processus s'est arrêté, reprendre dans le même environnement :

```powershell
.venv-seg/Scripts/python research/medvision/train_robustness_campaign.py --resume
```

La reprise exige un protocole identique, contrôle le verrou de processus, les fichiers de configuration et les empreintes; elle reprend le run incomplet et conserve les runs terminés. En cas d'interruption de la continuation elle-même, restaurer d'abord cette étape avec sa commande `--resume` ci-dessus. Le notebook historique reste un instantané du comparatif CPU à 20 époques. L'article scientifique rapporte désormais cette campagne terminée (section 7, synthèse produite par `analyze_replication_campaign.py`, lecture seule); sa version précédente est conservée dans `revision/archive_before_seed_campaign/`.

## Vérification réellement exécutée

```powershell
.venv-seg/Scripts/python research/medvision/train_robustness_campaign.py --preflight
```

Résultat : **PASS** pour les formes/gradients finis des deux modèles sur tenseurs synthétiques, absence de modification des poids par ces tests, cohérence exacte des augmentations image-masque, reproductibilité de ces transformations par seed, présence des états Adam/CUDA RNG à l'époque100, empreintes historiques et partition figée. Zéro pas d'optimiseur et zéro époque sont exécutés par le préflight. Les entraînements réels sont réalisés ensuite par les processus dédiés.
