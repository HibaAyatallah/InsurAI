# Architecture InsurAI

## Flux de données

```text
React/TypeScript ──HTTP + bearer token──> FastAPI
                                             ├── SQLAlchemy ──> PostgreSQL (SQLite local)
                                             ├── storage/uploads/<claim-id>/ (noms UUID)
                                             ├── OCR PDF / EasyOCR local optionnel
                                             ├── règles NLP transparentes
                                             ├── BM25 ──> PDFs d'assurance locaux
                                             ├── adaptateur YOLO configurable
                                             └── orchestration déterministe ──> AnalysisReport
```

## Backend

- `app/main.py` : création FastAPI, CORS, routeurs, démarrage des migrations.
- `app/api/routes/` : santé, authentification, CRUD claim, documents, analytics, rapports et recherche.
- `app/core/security.py` : dérivation scrypt, signature/expiration de jetons, dépendance du propriétaire courant.
- `app/models/entities.py` : entités et relations SQLAlchemy.
- `app/schemas/` : contrats Pydantic d'entrée et de sortie.
- `app/db/` et `alembic/` : moteur, sessions, métadonnées et migrations versionnées.
- `app/ai/{vision,ocr,nlp,rag,agent}/` : adaptateurs isolés, limites documentées et erreurs explicites quand les ressources manquent.

Les claims et documents sont toujours filtrés par l'utilisateur authentifié. Les chemins servis sont vérifiés sous le répertoire de stockage. Les uploads ont un nom interne aléatoire, une limite configurable, une liste de types, une signature binaire et une validation Pillow pour les images. L'authentification est un JWT-like HMAC interne sans dépendance JWT: bearer token signé, format interne et expiration. En production, fournir un `AUTH_SECRET` aléatoire secret, définir TLS et une politique de rotation/révocation appropriée.

## Frontend

`frontend/src/App.tsx` gère l'état d'authentification et les pages Dashboard, Sinistres, Documents, Analyses, Assistant (recherche documentaire) et Paramètres. Les cartes statistiques, lignes et extraits proviennent des APIs. Les pages ne fabriquent pas de résultat de détection ou de réponse IA.

## Données et migrations

SQLite permet le démarrage local sans service. PostgreSQL est la cible Docker. Alembic applique une migration initiale additive qui conserve les tables et données déjà présentes tout en ajoutant les colonnes structurées manquantes. Les fichiers bruts et uploads sont exclus de Git. Le modèle de dommages conserve `coordinates` JSON pour bbox/polygones provenant du détecteur réellement configuré.

## Extension des modèles

- Vision: placer et valider un poids YOLO compatible segmentation, régler `YOLO_MODEL_PATH`, installer l'extra IA. Les libellés de sortie viennent du poids; la correspondance aux sept classes car_damage doit être établie/validée séparément.
- OCR image/PDF scanné: installer l'extra EasyOCR et obtenir/placer manuellement les poids dans `OCR_MODEL_DIR`; l'application n'en télécharge aucun.
- RAG sémantique: remplacer/compléter le BM25 par un index vectoriel construit avec versions et provenance suivies. Les résultats doivent inclure nom du document, page, extrait; le corpus et la pertinence doivent être évalués.
- Agent LLM/graph: introduire seulement après détermination des modèles, coûts, secrets, garde-fous et tests. L'agent actuel reste une orchestration déterministe et traçable.
- Déploiement réel: ajouter stockage objet chiffré, antivirus, quotas, rétention, sauvegarde, audit de sécurité, gestion révocable des sessions et migrations PostgreSQL testées.

## Datasets car_damage

Le validateur, navigateur de revue, manifeste de splits et corrections proposées sont dans `scripts/` et `data/processed/car_damage_review/`. Les sources JSON n'utilisent pas le format YOLO standard et comportent des anomalies/homonymies documentées. La décision déjà approuvée d'exclure une région invalide est journalisée. Les autres décisions restent à arbitrer: ne pas exécuter `prepare_yolo_dataset.py` ni entraîner avant validation finale du manifeste et des corrections.
