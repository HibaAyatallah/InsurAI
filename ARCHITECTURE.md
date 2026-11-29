# Architecture InsurAI

## Flux de données

```text
React/TypeScript ──HTTP + bearer token──> FastAPI
                                             ├── SQLAlchemy ──> PostgreSQL (SQLite local)
                                             ├── storage/uploads/<claim-id>/ (noms UUID)
                                             ├── OCR PDF / EasyOCR local pour pages scannées
                                             ├── règles NLP transparentes
                                             ├── BM25 + multilingual-e5-small ──> index SQLite
                                             │                                   └── Ollama/API compatible
                                             ├── YOLO COCO ──> présence de véhicule uniquement
                                             └── orchestration déterministe ──> AnalysisReport
```

## Backend

- `app/main.py` : création FastAPI, CORS, routeurs, démarrage des migrations.
- `app/api/routes/` : santé, authentification, CRUD claim, documents, analytics, rapports, RAG et analyses d'image.
- `app/core/security.py` : dérivation scrypt, signature/expiration de jetons, dépendance du propriétaire courant.
- `app/models/entities.py` : entités et relations SQLAlchemy.
- `app/schemas/` : contrats Pydantic d'entrée et de sortie.
- `app/db/` et `alembic/` : moteur, sessions, métadonnées et migrations versionnées.
- `app/ai/{vision,ocr,nlp,rag,agent}/` : inférence par classes réelles du checkpoint, OCR, règles NLP et orchestration; RAG hybride avec embeddings locaux, persistance SQLite et LLM configurable.

Les claims et documents sont toujours filtrés par l'utilisateur authentifié. Les imports RAG privés et leurs chunks sont cloisonnés par compte; les contrats de `INSURANCE_DOCS_DIR` sont partagés et protégés contre suppression dans l'interface. Les chemins servis sont vérifiés sous le répertoire de stockage. Les uploads ont un nom interne aléatoire, une limite configurable, une liste de types, une signature binaire et une validation Pillow pour les images. L'authentification est un JWT-like HMAC interne sans dépendance JWT: bearer token signé, format interne et expiration. En production, fournir un `AUTH_SECRET` aléatoire secret, définir TLS et une politique de rotation/révocation appropriée.

## Frontend

`frontend/src/App.tsx` gère l'état d'authentification et les pages Dashboard, Sinistres, Documents, Analyses, Assistant RAG (ingestion, questions et citations) et Paramètres. La page Documents présente les sorties réelles de présence de véhicule et de dommage spécialisé séparément.

## Données et migrations

SQLite permet le démarrage local sans service. PostgreSQL est la cible Docker. Les migrations Alembic additives conservent les données existantes et ajoutent la persistance d'analyses d'images. Les fichiers bruts, uploads et index RAG sont exclus de Git. Les vecteurs/chunks sont enregistrés dans `storage/rag/index.sqlite3`. Les `Damage` ne contiennent que des classes de dommage reconnues; les détections COCO de véhicule sont conservées dans `ImageAnalysis`.

## Extension des modèles

- Vision: un smoke test a chargé et exécuté le checkpoint local COCO sur une image temporaire vierge; le dossier local des photos dataset est actuellement vide (`.gitkeep` seul). Le checkpoint expose les classes génériques de véhicule mais aucune classe de dommage InsurAI. Une photo réelle et un checkpoint spécialisé avec table de classes validée sont requis pour valider la détection de dégâts.
- OCR image/PDF scanné: EasyOCR et les poids locaux sont présents dans l'environnement de développement; un smoke test OCR temporaire a extrait du texte avec une erreur sur un mot. Le mode OCR n'effectue aucun téléchargement et les résultats doivent être revus.
- RAG: `intfloat/multilingual-e5-small` (cache local, sans téléchargement applicatif) alimente un index vectoriel SQLite persistant combiné à BM25. Ollama `llama3.2` ou un endpoint OpenAI-compatible génère des réponses sur le contexte récupéré; chaque affirmation est contrôlée pour sa pertinence, sa provenance, ses nombres et sa négation. Les affirmations non étayées sont isolées. Cette validation lexicale n'est pas une preuve logique et les réponses exigent une revue humaine. Recherche et génération réelle ont été exercées sur la question de référence page 11.
- Agent LLM/graph: introduire seulement après détermination des modèles, coûts, secrets, garde-fous et tests. L'agent actuel reste une orchestration déterministe et traçable.
- Déploiement réel: ajouter stockage objet chiffré, antivirus, quotas, rétention, sauvegarde, audit de sécurité, gestion révocable des sessions et migrations PostgreSQL testées.

## Datasets car_damage

Le validateur, navigateur de revue, manifeste de splits et corrections proposées sont dans `scripts/` et `data/processed/car_damage_review/`. L'exécution read-only a relevé 13 945 images, 36 081 polygones et 1 593 régions hors limites. Les 5 groupes inter-splits ont des conflits d'annotations, 13 autres groupes exacts attendent une décision et le journal de réconciliation est vide. Une seule région totalement hors image est approuvée pour exclusion future. Ne pas convertir ni entraîner avant l'arbitrage manuel et la validation finale du manifeste/corrections.
