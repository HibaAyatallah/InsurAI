# Rapport d’exploration des datasets InsurAI

## Périmètre et méthode

Analyse effectuée en lecture seule sur les quatre dossiers demandés. Aucun fichier sous `data/raw/` n’a été modifié, déplacé ou supprimé; aucun modèle n’a été entraîné. Les fichiers ont été inventoriés par extension et taille. Le CSV a été parcouru intégralement sans afficher de lignes individuelles. Les images ont été vérifiées avec Pillow et comparées par SHA-256. Les annotations JSON ont été validées contre les fichiers image et leurs dimensions. Les PDF ont été ouverts avec PyMuPDF; seuls les nombres de pages et caractères extractibles ont été retenus, pas leur texte.

## Résumé des résultats

| Dossier | Fichiers analysés | Structure observée | Évaluation initiale |
| --- | ---: | --- | --- |
| `car_damage/` | 13 945 JPEG + 2 JSON, ~2,19 Gio | 13 945 images et polygones de dommages répartis train/validation | Exploitable pour segmentation après contrôle des coordonnées et dédoublonnage des splits |
| `insurance_claims/` | 1 CSV, ~3,45 Mio | `fraud_oracle.csv`, 15 420 lignes × 33 colonnes | Exploitable pour classification de fraude après traitement des sentinelles et prise en compte du déséquilibre |
| `accident_reports/` | 2 PDF, ~0,38 Mio | 7 pages au total, texte extractible sur toutes les pages | Corpus documentaire exploitable pour un prototype, trop petit pour un apprentissage NLP |
| `insurance_documents/` | 3 PDF, ~2,49 Mio | 126 pages au total; 124 pages avec du texte extractible | Bon point de départ pour indexation/RAG, avec OCR ou contrôle ciblé de deux pages |

## 1. Images et annotations de dommages automobiles

### Fichiers et structure

- 13 945 fichiers `.jpg`, tous ouverts et vérifiés comme images valides; aucun fichier image illisible lors du contrôle.
- Deux annotations : `0Train_via_annos.json` (11 621 images, 30 046 régions) et `0Val_via_annos.json` (2 324 images, 6 035 régions).
- Les images se trouvent dans des chemins à double niveau (`image/image/` et `validation/validation/`). Les noms des clés JSON et le champ `name` correspondent aux fichiers; aucune référence manquante, image sans annotation ou intersection de noms entre les deux JSON n’a été trouvée.
- Les dimensions sont hétérogènes : 68 formats largeur/hauteur distincts, de 204×153 à 2 519×2 560. Les formats fréquents incluent 800×600 (4 491 images), 2 016×1 512 (4 348), 1 632×1 224 (2 793) et 1 066×600 (1 125). Les images de 204×153 méritent un examen particulier avant entraînement.
- L’inspection visuelle d’échantillons montre des dommages automobiles visibles, mais aussi du texte incrusté sur certaines images (immatriculations et coordonnées/contact en filigrane). C’est un risque de confidentialité et de fuite d’information pour un modèle; cadrer les droits d’usage et prévoir une anonymisation contrôlée avant partage ou entraînement.

### Format d’annotation vérifié

Les JSON sont des dictionnaires indexés par nom d’image. Chaque entrée contient `name` et `regions`; chaque région contient `all_x`, `all_y` et `class`. Les listes de points forment des polygones (3 à 322 points observés). **Ce n’est pas le format YOLO** : les coordonnées ne sont pas les quatre valeurs normalisées d’une boîte, et les fichiers ne sont pas des `.txt` YOLO. Il s’agit d’annotations polygonales personnalisées, adaptées à une tâche de segmentation après conversion explicite.

36 081 régions et 7 classes ont été trouvées :

| Classe source | Régions |
| --- | ---: |
| `tray_son` | 14 647 |
| `mop_lom` | 5 681 |
| `rach` | 5 509 |
| `mat_bo_phan` | 2 818 |
| `be_den` | 2 782 |
| `thung` | 2 423 |
| `vo_kinh` | 2 221 |

Les libellés sont en vietnamien. Il faut créer une table de correspondance métier documentée avant de les renommer; ne pas déduire leur sémantique uniquement du code du modèle.

### Qualité, doublons et risques de fuite

- Les listes de coordonnées sont présentes et appariées. Toutefois, 1 593 régions (1 297 train, 296 validation; environ 4,4 %) ont au moins un point strictement en dehors des dimensions déclarées de l’image. Parmi elles, 131 dépassent les bords de plus de 10 px. Une anomalie majeure est dans `image/image/06012020_095245image469079.jpg` : coordonnées X jusqu’à 2 860 pour une image large de 1 632 px. Vérifier ces annotations et leur correspondance image avant toute conversion; ne pas les écrêter silencieusement.
- Le hachage exact révèle 18 groupes d’images dupliquées. Cinq groupes traversent le split train/validation, ce qui peut gonfler les métriques. Les originaux ont été conservés. Définir les splits après regroupement par hash et examiner les duplicatas avant évaluation.
- Aucun doublon de nom de fichier entre les répertoires n’a été trouvé, mais cela ne détecte pas les copies renommées; le hachage a confirmé ce risque.

### Exploitabilité

Bonne base pour un modèle de segmentation de dommages : les images sont lisibles, toutes sont annotées et les polygones portent une classe. Avant entraînement, résoudre les polygones hors limites, séparer par groupes sans doublon, documenter les classes, décider du traitement des images très petites et convertir vers un format cible vérifié (par exemple COCO segmentation ou YOLO-seg) avec tests visuels de superposition. Ne pas convertir en boîtes YOLO par défaut.

## 2. Données d’assurance — `fraud_oracle.csv`

### Structure

- 15 420 lignes et 33 colonnes; taille ~3,45 Mio; lecture CSV UTF-8 avec BOM réussie.
- Colonnes : `Month`, `WeekOfMonth`, `DayOfWeek`, `Make`, `AccidentArea`, `DayOfWeekClaimed`, `MonthClaimed`, `WeekOfMonthClaimed`, `Sex`, `MaritalStatus`, `Age`, `Fault`, `PolicyType`, `VehicleCategory`, `VehiclePrice`, `FraudFound_P`, `PolicyNumber`, `RepNumber`, `Deductible`, `DriverRating`, `Days_Policy_Accident`, `Days_Policy_Claim`, `PastNumberOfClaims`, `AgeOfVehicle`, `AgeOfPolicyHolder`, `PoliceReportFiled`, `WitnessPresent`, `AgentType`, `NumberOfSuppliments`, `AddressChange_Claim`, `NumberOfCars`, `Year`, `BasePolicy`.
- Pas de cellule vide, aucun doublon de ligne exacte et aucun `PolicyNumber` répété dans ce fichier.
- `FraudFound_P` est binaire : 14 497 négatifs et 923 positifs, soit environ 5,99 % de positifs (déséquilibre d’environ 15,7:1).

### Valeurs à contrôler

- `Age` vaut 0 pour 320 lignes. Traiter cette valeur comme potentiellement inconnue/invalide à confirmer dans la documentation du dataset, et non comme un âge réel ni comme une cellule vide.
- `MonthClaimed` contient une valeur `0` et `DayOfWeekClaimed` contient une valeur `0` chacun. Ce sont vraisemblablement des sentinelles; les convertir explicitement en valeur manquante après vérification de la documentation.
- Les années `Year` vont de 1994 à 1996 : distribution historique et potentiellement obsolète. Les performances ne prouvent pas une généralisation aux sinistres modernes.
- `PolicyNumber` est unique par ligne et agit comme identifiant; l’exclure des variables prédictives. Examiner également `RepNumber` et les variables de processus pour éviter une fuite de cible.
- Aucun encodage de valeurs manquantes classiques n’a été observé, mais les sentinelles ne sont pas représentées comme des blancs/NA. Les types doivent être définis par colonne; plusieurs variables sont catégorielles encodées en texte.

### Exploitabilité

Exploitable pour un premier problème supervisé de classification de fraude si la cible est confirmée et si les sentinelles sont traitées. Utiliser une séparation stratifiée, mesurer précision/rappel, F1 et PR-AUC en plus de l’accuracy, et fixer la graine. Documenter l’origine et la licence du dataset, l’ancienneté et la signification de chaque champ avant toute conclusion métier.

## 3. Documents de sinistre — PDF

Deux PDF, 7 pages en tout. Les deux s’ouvrent et contiennent du texte extractible sur toutes leurs pages :

| Fichier | Pages | Caractères extractibles | Observation |
| --- | ---: | ---: | --- |
| `assurance_automobile_fr_version_finale.pdf` | 6 | 6 106 | Texte disponible sur les 6 pages |
| `constat-amiable-accident-auto-remplipdf.pdf` | 1 | 10 692 | Texte disponible sur la page |

Ce sont des documents de petit volume, pas une table d’exemples NLP. Vérifier manuellement s’il s’agit de formulaires vierges, d’exemples ou de constats effectivement renseignés avant de les considérer comme des dossiers annotés. Pour l’extraction, conserver identifiant de fichier, page et provenance; utiliser OCR seulement lorsqu’une page n’a pas de couche texte ou si le texte extrait est incomplet.

## 4. Contrats et documents d’assurance — PDF

Trois PDF, 126 pages au total. Les trois sont lisibles par PyMuPDF et il n’y a pas de doublon PDF exact. Deux pages d’`axa_conditions.pdf` n’ont aucun texte extractible : page 2 contient une image sans couche texte, page 43 ne renvoie ni texte ni image intégrée. Une autre page renvoie seulement 9 caractères. Les deux autres documents ont du texte sur toutes leurs pages.

| Fichier | Pages | Pages avec texte | Caractères extractibles |
| --- | ---: | ---: | ---: |
| `arrete_1053_06_0.pdf` | 24 | 24 | 57 944 |
| `axa_conditions.pdf` | 44 | 42 | 271 326 |
| `CG_AssurAuto_Plus_-_Version_11_2025_hCsirdU.pdf` | 58 | 58 | 184 934 |

Corpus adapté à un prototype de recherche documentaire/RAG, mais encore limité à trois sources. Appliquer OCR et contrôle humain aux pages sans texte, découper en conservant le nom du PDF et le numéro de page, et vérifier les conditions contractuelles à la source avant toute recommandation. Un PDF textuellement extractible n’est pas nécessairement bien structuré pour l’OCR ou les citations : tester tableaux, colonnes, en-têtes et pieds de page.

## Recommandations avant modélisation

1. **Ne pas entraîner immédiatement sur `car_damage`** : résoudre/qualifier les coordonnées anormales et les 5 groupes exacts qui traversent les splits; visualiser les polygones superposés aux images.
2. **Conserver les sources immuables** : produire les corrections et manifestes dans `data/processed/`, avec scripts/versionnement, jamais en écrasant `data/raw/`.
3. **Pour `fraud_oracle.csv`**, documenter `0` comme sentinelle, exclure les identifiants, définir une validation adaptée au déséquilibre et au contexte 1994–1996.
4. **Pour les PDF**, conserver les métadonnées de page et la provenance; OCR seulement pour les pages réellement non extractibles ou insuffisantes, puis revue humaine.
5. **Avant usage partagé**, vérifier licence, droits de traitement, présence d’informations personnelles et règles de conservation. Ne pas publier ces fichiers dans Git.

Le notebook reproductible associé est `notebooks/01_data_exploration.ipynb`. Il ne télécharge rien, n’écrit pas dans `data/raw/` et n’entraîne aucun modèle.
