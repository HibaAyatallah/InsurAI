# Jeux de données InsurAI

Cette arborescence accueille les jeux de données fournis manuellement pour le projet. Aucun jeu de données n'est inclus ou téléchargé par le dépôt. Les fichiers volumineux ou contenant des données métier restent locaux et sont ignorés par Git.

## Emplacements

| Type de données | Dossier | Contenu attendu |
| --- | --- | --- |
| Images automobiles | `data/raw/car_damage/` | Photos des véhicules et annotations associées, en conservant un lien stable entre images et labels. |
| Données d'assurance | `data/raw/insurance_claims/` | CSV, JSON ou Parquet de dossiers, avec schéma et dictionnaire de données si disponibles. |
| Contrats PDF | `data/raw/insurance_documents/` | Contrats et conditions générales, classés dans des sous-dossiers si utile. |
| Documents de sinistres | `data/raw/accident_reports/` | Constats amiables, déclarations et pièces justificatives. |

## Autres répertoires

- `data/processed/` : sorties reproductibles du nettoyage, manifestes et jeux préparés. Ne pas y placer les originaux.
- `data/external/` : ressources externes ou référentiels ajoutés manuellement et autorisés pour le projet.
- `../notebooks/` : notebooks d'exploration, de nettoyage et de préparation à l'entraînement.

## Ajouter les données manuellement

1. Obtenir les fichiers depuis une source que tu es autorisée à utiliser et vérifier les conditions d'utilisation, licences et règles de confidentialité applicables.
2. Copier chaque fichier dans le dossier correspondant ci-dessus. Garde les noms, sous-dossiers et éventuels fichiers d'annotations associés cohérents.
3. Ne remplace pas les originaux lors du nettoyage : les notebooks lisent depuis `raw/` et écrivent leurs résultats dans `processed/`.
4. Pour les tables, ajoute si possible un petit dictionnaire de données décrivant les colonnes, unités, labels et valeurs manquantes. Pour les images, documente le format des annotations et les classes.
5. Exécute `notebooks/01_exploration_datasets.ipynb` pour inventorier les fichiers, puis les notebooks de nettoyage et de préparation.

Les fichiers de données sous `raw/`, `processed/` et `external/` sont exclus de Git. Les fichiers `.gitkeep` conservent uniquement la structure des dossiers dans le dépôt.

## Dépendances notebooks

Dans un environnement Python dédié, installer les dépendances usuelles avant d'ouvrir les notebooks :

```powershell
python -m pip install jupyter pandas numpy pillow pymupdf
```

Les notebooks n'importent ni ne téléchargent de jeu de données automatiquement.
