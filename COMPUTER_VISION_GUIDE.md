# Computer Vision InsurAI

## Modèle réellement configuré

`storage/vision_models/yolo11n-seg.pt` (6,18 Mo) est chargé localement avec Ultralytics. Le smoke test réel de cette session a chargé ses 80 classes COCO et exécuté `predict` sur une image vierge temporaire, sans sauvegarder de résultat dans le dépôt. Il vérifie le chargement et l'inférence seulement, pas la qualité de détection sur un véhicule. Le dossier local `data/raw/car_damage/image/` ne contient actuellement que `.gitkeep`; aucune photo réelle du dataset n'a pu être testée. Les classes du modèle ne comprennent aucune des sept catégories de dommages InsurAI.

L'application sépare donc deux capacités :

- **Présence de véhicule** : disponible avec le checkpoint COCO local; seules les classes `car`, `motorcycle`, `bus`, `truck` sont remontées.
- **Classification de dommages** : indisponible tant qu'un checkpoint finement entraîné avec les classes InsurAI n'est pas configuré. La route historique `/documents/{id}/detect-damages` renvoie une erreur explicite au lieu d'enregistrer `car` comme un dommage.

Depuis l'interface, téléverser une photo réelle dans un sinistre, ouvrir **Documents et images** puis lancer **Analyser l'image**. Les résultats de l'API sont persistés dans la table `image_analyses`; ils distinguent `vehicle_presence_only` et `vehicle_and_damage`. Le flux API et la persistance sont couverts par les tests backend; l'essai sur photo réelle depuis l'interface n'a pas été exécuté ici. Aucun résultat COCO n'augmente le compteur de dégâts.

Configuration locale par défaut :

```text
YOLO_MODEL_PATH=../storage/vision_models/yolo11n-seg.pt
```

Dans Docker Compose le chemin est monté en lecture seule sous `/models/vision/yolo11n-seg.pt`. Pour utiliser un modèle spécialisé, définir `YOLO_MODEL_PATH` vers les poids compatibles et vérifier les noms de classe avant l'inférence.

## Audit des annotations Car Damage

Le validateur en lecture seule a été exécuté sur les sources :

| Split | Images / annotations | Régions | Régions hors limites | Écart supérieur à 10 px |
|---|---:|---:|---:|---:|
| Train | 11 621 | 30 046 | 1 297 | 102 |
| Validation | 2 324 | 6 035 | 296 | 29 |
| Total | 13 945 | 36 081 | 1 593 | 131 |

Les sept classes et leur volume sont imprimés par `scripts/validate_annotations.py`. Le manifeste de revue documente également 5 groupes de doublons entre splits et 13 groupes exacts. `decision_log.json` n'approuve que l'exclusion future d'une région totalement hors de l'image; `reconciliation_decisions.json` ne contient aucune décision validée. Les images d'origine restent en place et les JSON bruts n'ont pas été modifiés.

**La conversion YOLO et l'entraînement restent bloqués** : 1 592 régions hors limites sont encore à arbitrer, les masques des doublons ne sont pas réconciliés et la liste des corrections n'est pas un journal d'approbation finale. Le manifeste propose des choix mais n'a pas valeur de validation. Il ne faut pas lancer `scripts/prepare_yolo_dataset.py --apply` tant que les décisions et la correspondance des classes ne sont pas approuvées.

Quand la revue sera terminée, le script existant exige une table explicite de correspondance des classes, un manifeste de splits et un journal de corrections revues. La sortie est limitée à `data/processed/` et refuse d'écraser un dossier. Un entraînement léger sur YOLO-seg pourra ensuite être scripté, mais il n'a pas été lancé : la qualité des labels doit d'abord être établie et le temps GPU/CPU mesuré.

## Endpoints

| Méthode | Endpoint | Résultat |
|---|---|---|
| `POST` | `/api/v1/documents/{id}/analyze-image` | Inférence réelle, classes, confiance, boîte/polygone, et sauvegarde de l'analyse |
| `GET` | `/api/v1/documents/{id}/image-analyses` | Historique des analyses de cette image, limité au propriétaire du sinistre |
| `POST` | `/api/v1/documents/{id}/detect-damages` | Écriture de dommages seulement si le checkpoint expose une classe de dommage reconnue; sinon `503` explicite |

Une prédiction de véhicule ne prouve pas qu'il soit endommagé. Une sortie vide n'est pas une preuve d'absence de dommage; les résultats doivent être vérifiés par un gestionnaire.
