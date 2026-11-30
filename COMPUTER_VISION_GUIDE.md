# Computer Vision InsurAI

## Modèle réellement configuré

Deux checkpoints locaux ont des rôles différents :

- `YOLO_MODEL_PATH=../storage/vision_models/yolo11n-seg.pt` : YOLO11n-seg COCO, 80 classes; il peut signaler une présence de véhicule (`car`, `motorcycle`, `bus`, `truck`) mais ne reconnaît pas les dommages InsurAI.
- `EXPERIMENTAL_DAMAGE_MODEL_PATH=../runs/damage_detection/baseline_yolo11n_detection_416_b1_3ep/weights/best.pt` : baseline YOLO11n Detection à sept classes de dommages InsurAI. Une inférence réelle sur une photo existante du dataset a retourné trois boîtes/classes/scores. Le mAP@50 documenté est **0,127**, insuffisant pour un usage métier ou une décision d'indemnisation.

`POST /documents/{id}/analyze-image` utilise le checkpoint expérimental, persiste les détections, et la page **Documents** superpose les bounding boxes à l'image avec classes et confiances. `POST /documents/{id}/detect-damages` conserve la validation des classes et renvoie `503` si `YOLO_MODEL_PATH` ne fournit pas des classes InsurAI; les classes COCO ne sont jamais enregistrées comme dégâts.

Dans l'interface, ajouter la photo au dossier, ouvrir **Documents et images** puis lancer **Analyser l'image**. Les sorties sont enregistrées dans `image_analyses` et reprises comme observations expérimentales dans le rapport. Une absence de détection ne signifie pas une absence de dommage.

Configuration locale par défaut :

```text
YOLO_MODEL_PATH=../storage/vision_models/yolo11n-seg.pt
EXPERIMENTAL_DAMAGE_MODEL_PATH=../runs/damage_detection/baseline_yolo11n_detection_416_b1_3ep/weights/best.pt
```

Dans Docker Compose, les poids sont montés en lecture seule. Le modèle expérimental expose les classes source `be_den`, `mat_bo_phan`, `mop_lom`, `rach`, `thung`, `tray_son`, `vo_kinh`. Les scores sont des confiances du réseau, pas des probabilités de dommage réel.

L'interface et les rapports affichent aussi un libellé français tout en conservant le nom et l'identifiant d'origine : `be_den` (phare brisé), `mat_bo_phan` (élément manquant), `mop_lom` (enfoncement), `rach` (rayure), `thung` (perforation), `tray_son` (peinture éraflée), `vo_kinh` (vitre brisée). Les coordonnées des boîtes, scores et avertissements restent inchangés.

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
