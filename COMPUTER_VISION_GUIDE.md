# Computer Vision InsurAI

## Modèle réellement configuré

`storage/vision_models/yolo11n-seg.pt` (6,18 Mo) est chargé localement avec Ultralytics. Le smoke test réel de l'audit a chargé ses 80 classes COCO et exécuté `predict` sur une image vierge temporaire. Il vérifie le chargement et l'inférence seulement, pas la qualité de détection sur un véhicule. Le dataset Car Damage est disponible localement; ses sept classes ne sont pas dans le checkpoint COCO.

L'application sépare donc deux capacités :

- **Présence de véhicule** : disponible avec le checkpoint COCO local; seules les classes `car`, `motorcycle`, `bus`, `truck` sont remontées.
- **Classification de dommages** : indisponible tant qu'un checkpoint finement entraîné avec les classes InsurAI n'est pas configuré. La route historique `/documents/{id}/detect-damages` renvoie une erreur explicite au lieu d'enregistrer `car` comme un dommage.

Depuis l'interface, téléverser une photo réelle dans un sinistre, ouvrir **Documents et images** puis lancer **Analyser l'image**. Les résultats de l'API sont persistés dans la table `image_analyses`; ils distinguent `vehicle_presence_only` et `vehicle_and_damage`. Le flux API et la persistance sont couverts par les tests backend; l'essai sur photo réelle depuis l'interface n'a pas été exécuté ici. Aucun résultat COCO n'augmente le compteur de dégâts.

Configuration locale par défaut :

```text
YOLO_MODEL_PATH=../storage/vision_models/yolo11n-seg.pt
```

Dans Docker Compose le chemin est monté en lecture seule sous `/models/vision/yolo11n-seg.pt`. Pour utiliser un modèle spécialisé, définir `YOLO_MODEL_PATH` vers les poids compatibles et vérifier les noms de classe avant l'inférence.

## Dataset de détection préparé

Le dataset brut contient 13 945 images et 36 081 régions polygonales. Le préflight a relevé 1 593 régions hors limites et 18 groupes d'images exactes, dont cinq répartis entre train et validation. Les originaux et leurs JSON restent intacts.

Un baseline **YOLO détection par boîtes** est préparé dans `data/processed/car_damage_yolo_detect_v1/`. Les polygones source sont convertis en boîtes englobantes, adaptées à la tâche de détection et à la sortie `bbox_xyxy` déjà consommée par le backend. Les noms source sont conservés sans traduction ni renommage :

`be_den`, `mat_bo_phan`, `mop_lom`, `rach`, `thung`, `tray_son`, `vo_kinh`.

| Split | Images | Boîtes |
|---|---:|---:|
| Train | 11 608 | 30 022 |
| Validation | 2 319 | 6 024 |
| Total | 13 927 | 36 046 |

Les 1 580 boîtes dont l'intersection avec l'image conservait au moins 90 % de l'aire ont été clippées aux limites. Les 13 régions hors limites restantes (12 conservant moins de 90 % de leur aire et une entièrement hors image), plus une région dégénérée sans aire, sont consignées dans `exclusions.csv`. Le seuil de 90 % correspond à la séparation observée dans les données : 1 580 anomalies dépassent ce seuil, tandis que 12 régions partielles restent en dessous.

Les 18 groupes SHA-256 ont été réduits à une seule image par groupe. Un groupe présent dans train et validation est affecté au train; la validation conserve 2 319 images et les sept classes. Les 21 boîtes correspondant à la même classe et à un IoU de boîte d'au moins 0,50 ont été fusionnées en prenant l'enveloppe des boîtes; les annotations non correspondantes sont conservées. `duplicate_merges.csv` garde la provenance de chaque fusion. Cette préparation produit des labels YOLO détection au format `classe x_centre y_centre largeur hauteur`, normalisés dans [0,1].

`manifest.csv`, `annotations_corrected.json`, `corrections.csv`, `exclusions.csv`, `duplicate_merges.csv` et `dataset_report.json` tracent respectivement les fichiers/splits, les boîtes finales et les opérations. La validation complète a confirmé 13 927 images lisibles, 36 046 boîtes valides, les sept classes dans les deux splits, la cohérence image/label/manifeste et aucun hash commun entre splits.

Reproduire la préparation dans un dossier neuf (le script refuse d'écraser une sortie existante), puis valider :

```powershell
python scripts\prepare_yolo_dataset.py --task detect --apply --output-dir data\processed\car_damage_yolo_detect_rebuild
python scripts\validate_annotations.py --yolo-detect --dataset-root data\processed\car_damage_yolo_detect_rebuild
```

L'entraînement n'a pas été lancé. Il faudra utiliser un modèle de tâche `detect` avec ces labels; le poids local `yolo11n-seg.pt` est un modèle de segmentation et ne constitue pas le checkpoint de détection choisi pour le baseline.

Le rapport historique de revue des polygones est conservé sous `data/processed/car_damage_review/`. La préparation du baseline détection ci-dessus applique une politique géométrique explicite aux boîtes, sans modifier ce rapport ni les annotations source.

## Endpoints

| Méthode | Endpoint | Résultat |
|---|---|---|
| `POST` | `/api/v1/documents/{id}/analyze-image` | Inférence réelle, classes, confiance, boîte/polygone, et sauvegarde de l'analyse |
| `GET` | `/api/v1/documents/{id}/image-analyses` | Historique des analyses de cette image, limité au propriétaire du sinistre |
| `POST` | `/api/v1/documents/{id}/detect-damages` | Écriture de dommages seulement si le checkpoint expose une classe de dommage reconnue; sinon `503` explicite |

Une prédiction de véhicule ne prouve pas qu'il soit endommagé. Une sortie vide n'est pas une preuve d'absence de dommage; les résultats doivent être vérifiés par un gestionnaire.
