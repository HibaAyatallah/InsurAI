# InsurAI

Plateforme d'assistance à la gestion de sinistres automobiles. Cette version fournit une API FastAPI authentifiée, une base SQLAlchemy, le dépôt et la lecture de documents, des règles de contrôle de déclarations, une recherche de contrats avec citations, des rapports persistés et une interface React connectée. L'outil prépare une revue humaine : il ne prend pas de décision d'indemnisation.

## État réellement implémenté

- Authentification par compte et jeton bearer signé, mots de passe hachés avec scrypt et séparation des dossiers par propriétaire.
- CRUD complet des sinistres, véhicules associés, pagination, validation métier et pièces jointes PDF/JPEG/PNG/WebP contrôlées (taille, signature, décodage image).
- Documents consultables et téléchargeables par leur propriétaire. Extraction de la couche texte PDF réelle via PyMuPDF; OCR image EasyOCR seulement si ses poids locaux sont installés (aucun téléchargement implicite).
- Analyse textuelle par règles transparentes (dates/mentions d'événements, incohérences simples); pas d'inférence de responsabilité.
- Recherche contractuelle BM25 lexicale sur les PDFs configurés, extraits paginés cités; ce n'est pas une recherche sémantique avec embeddings ni une réponse générative.
- Agent déterministe qui assemble les champs, pièces manquantes, règles NLP et extraits retrouvés. Rapport enregistré avec sources et validation humaine requise.
- Inférence YOLO réelle avec poids locaux et Ultralytics configurés. Le checkpoint nano-segmentation livré localement est pré-entraîné COCO, pas encore ajusté aux classes de dommages InsurAI.
- Dashboard, pages dossiers, documents, rapports et paramètres alimentés par les réponses API.
- Modèles SQLAlchemy : `User`, `Claim`, `Vehicle`, `Document`, `Damage`, `InsurancePolicy`, `AnalysisReport`; migration Alembic additive et idempotente.
- Datasets locaux et outils de revue Car Damage conservés. Aucune annotation source n'est modifiée. La conversion YOLO et l'entraînement restent bloqués par l'arbitrage non terminé des anomalies/duplicats déjà documentés.

Voir [PROJECT_AUDIT.md](PROJECT_AUDIT.md) pour les constats de départ et [ARCHITECTURE.md](ARCHITECTURE.md) pour les composants et limites.

## Arborescence principale

```text
backend/app/{api,ai,core,db,models,schemas}/  API, services IA, sécurité et persistance
backend/alembic/                             Migrations de schéma
backend/tests/                               Tests API, IA locale et migration
frontend/src/                                React + TypeScript + Tailwind/CSS
data/raw/                                    Datasets locaux (ignorés par Git)
data/processed/car_damage_review/            Journal et interface de réconciliation
scripts/                                     Exploration et revue des annotations
storage/uploads/                              Fichiers reçus par l'API
```

## Lancement local (PowerShell)

### Backend SQLite — sans PostgreSQL

```powershell
cd backend
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
$env:AUTH_SECRET = (python -c "import secrets; print(secrets.token_urlsafe(48))")
uvicorn app.main:app --reload
```

L'API est sur <http://localhost:8000>, OpenAPI sur <http://localhost:8000/docs>, santé sur <http://localhost:8000/api/v1/health>. SQLite local est utilisé par défaut; Alembic initialise/complète son schéma au démarrage. En environnement de développement, un secret aléatoire de processus est généré s'il n'est pas fourni et les jetons expirent au redémarrage. Configurez `AUTH_SECRET` explicitement pour conserver les sessions et toujours en production.

### PostgreSQL via Docker Compose

À la racine, créer `.env` (il est ignoré par Git) à partir du modèle `.env.example` et définir des secrets locaux :

```powershell
$postgresSecret = python -c "import secrets; print(secrets.token_urlsafe(32))"
$authSecret = python -c "import secrets; print(secrets.token_urlsafe(48))"
"POSTGRES_PASSWORD=$postgresSecret`nAUTH_SECRET=$authSecret" | Set-Content .env
docker compose up --build
```

Compose démarre PostgreSQL 16, applique les migrations avant de servir l'API et publie l'interface sur <http://localhost:5173>. Les documents PDF et les poids EasyOCR/YOLO sous `storage/` sont montés en lecture seule; ils ne sont pas copiés dans l'image et aucun modèle n'est téléchargé au démarrage. EasyOCR s'exécute sur CPU. YOLO utilise CUDA si l'override GPU est activé et que Docker Desktop expose le GPU; sinon il reste utilisable sur CPU.

```powershell
# Mode CPU (fonctionne aussi avec le wheel PyTorch CUDA si aucun GPU conteneur n'est disponible)
docker compose up --build

# Mode GPU NVIDIA, avec Docker Desktop sur WSL 2 et passthrough NVIDIA fonctionnel
docker compose -f docker-compose.yml -f docker-compose.gpu.yml up --build
```

`TORCH_INDEX_URL` choisit les wheels PyTorch verrouillées : CUDA 12.6 par défaut, ou `https://download.pytorch.org/whl/cpu` pour construire une image CPU seule. Vérifier avec `docker compose ps`, `Invoke-RestMethod http://localhost:8000/api/v1/health` et `docker compose exec backend python -c "import torch; print(torch.cuda.is_available())"`. Pour un serveur Postgres externe, définir `DATABASE_URL` et `AUTH_SECRET` dans l'environnement backend.

### Frontend seul

```powershell
cd frontend
npm install
npm run dev
```

Par défaut, le navigateur contacte `http://localhost:8000`. Pour une autre URL, définir `VITE_API_URL` avant `npm run dev` (racine de l'API, sans `/api/v1`). Le frontend fonctionne après l'inscription d'un compte sur la page d'accueil.

Les versions de base et IA sont épinglées pour aligner le venv Windows et Docker. Pour installer les runtimes IA localement sous Windows, depuis `backend`, installer d'abord la paire PyTorch/TorchVision correspondant au CUDA local depuis l'index PyTorch, puis `pip install -r requirements-ai.txt`. Le code EasyOCR désactive les téléchargements; YOLO reçoit un chemin local et vérifie que le fichier existe avant chargement.

## Variables de configuration

| Variable | Valeur de développement | Rôle |
|---|---|---|
| `DATABASE_URL` | `sqlite:///./insurai.db` | URL SQLAlchemy; Postgres: `postgresql+psycopg://...` |
| `AUTH_SECRET` | Généré aléatoirement si vide en développement | Signature des jetons; obligatoire hors développement |
| `ACCESS_TOKEN_EXPIRE_MINUTES` | `60` | Durée du jeton |
| `STORAGE_DIR` | `../storage/uploads` depuis `backend` | Dépôt des uploads |
| `MAX_UPLOAD_SIZE` | `20971520` | Limite d'upload, octets |
| `ALLOWED_ORIGINS` | `http://localhost:5173` | Origines CORS, séparées par virgules |
| `INSURANCE_DOCS_DIR` | `../data/raw/insurance_documents` depuis `backend` | PDFs sources de recherche BM25 |
| `OCR_MODEL_DIR` | `../storage/ocr_models` depuis `backend` | Poids EasyOCR locaux, sans téléchargement automatique |
| `YOLO_MODEL_PATH` | Non configuré | Chemin d'un poids YOLO-Segmentation fourni et validé séparément |
| `VITE_API_URL` | `http://localhost:8000` | Racine de l'API vue par le navigateur |

Un `.env.example` racine sert au lancement Compose et peut être copié dans `backend/.env` pour le backend local. `frontend/.env.example` configure l'URL API de Vite. Ne jamais versionner de secret réel.

## Endpoints principaux

Tous les endpoints métier sont sous `/api/v1`; sauf santé et inscription/connexion, ils nécessitent `Authorization: Bearer <access_token>`.

| Méthode | Endpoint | Usage |
|---|---|---|
| `GET` | `/health` | Santé API |
| `POST` | `/auth/register`, `/auth/login` | Compte et connexion |
| `GET` | `/auth/me` | Utilisateur courant |
| `GET/POST` | `/claims` | Lister/créer les sinistres |
| `GET/PATCH/DELETE` | `/claims/{id}` | Lire, modifier, supprimer un sinistre propriétaire |
| `POST` | `/claims/{id}/documents` | Upload multipart `file` et `document_type` |
| `GET` | `/documents` | Liste des pièces accessibles |
| `GET` | `/documents/{id}/download` | Télécharger une pièce |
| `POST` | `/documents/{id}/extract` | Extraction texte PDF ou OCR image configuré |
| `POST` | `/documents/{id}/detect-damages` | Inférence YOLO configurée ou erreur explicite 503 |
| `GET` | `/analytics/summary` | Agrégats de la base de l'utilisateur |
| `POST` | `/claims/{id}/analyze` | Générer/persister une revue déterministe avec citations |
| `GET` | `/claims/{id}/reports`, `/reports` | Consulter les rapports |
| `POST` | `/rag/search` | Recherche `{ "query": "..." }` dans les contrats locaux |

## IA : état et limites

- **Computer Vision** : adaptateur Ultralytics qui retourne les classes, scores, boîtes et polygones réels du modèle fourni. Sans modèle de dommages entraîné/validé, la détection n'est pas disponible. Les annotations Car Damage sont des polygones personnalisés et leur réconciliation reste en attente; aucun mapping de classe arbitraire, conversion définitive ou entraînement n'a été lancé.
- **OCR** : extraction PDF textuelle opérationnelle. Pour OCR d'image/PDF scanné, installer l'extra `backend/requirements-ai.txt`, placer manuellement les poids EasyOCR dans `storage/ocr_models/`, puis appeler l'endpoint; les téléchargements automatiques sont désactivés.
- **NLP** : règles heuristiques pour repérer des dates/mentions incohérentes, sans modèle Transformers ni conclusions de responsabilité.
- **RAG** : BM25 sur les pages PDF réelles avec fichier/page/extrait. Pas d'embeddings, de vecteur FAISS/Chroma, de génération LLM ni de décision contractuelle. Pour évoluer vers une recherche sémantique/génération LangChain, il faut sélectionner et configurer explicitement des modèles, puis évaluer citations et réponses.
- **Agent** : orchestration déterministe des composants disponibles; identifie des pièces minimales manquantes et propose des vérifications. Pas de LangGraph ni d'autonomie d'indemnisation dans cette version.
- Pas d'entraînement de modèle réalisé. Pas de métriques de performance revendiquées.

## Tests et vérifications

```powershell
cd backend
.\.venv\Scripts\python.exe -m pytest -q
cd ..\frontend
npm run build
```

Tests backend actuels : authentification et cloisonnement, CRUD, validation, upload/limites/signature, téléchargement, extraction PDF, recherche avec citations, rapport agent, configuration/métadonnées des modèles et migrations. Les tests de recherche utilisent les contrats PDF présents sous `data/raw/insurance_documents/`. Un test PostgreSQL réel exige un serveur Postgres; le dialecte d'URL seul ne suffit pas à le valider.

## Données et confidentialité

Les jeux originaux restent sous `data/raw/` et sont ignorés par Git. Le rapport d'exploration et les notebooks se trouvent dans `data/` et `notebooks/`. Voir `data/README.md` et `data/DATASET_ANALYSIS_REPORT.md`. Les fichiers téléversés sont locaux, sans antivirus ni chiffrement au repos intégrés; configurez un stockage et une politique de rétention adaptés avant tout usage réel de données personnelles.

## Limites connues

- Docker Desktop était indisponible dans l'environnement de réalisation : Compose est préparé mais `docker compose up` n'a pas pu être validé ici.
- Aucun serveur PostgreSQL externe n'était actif; la suite emploie SQLite temporaire.
- Pas d'E2E navigateur automatisé. La compilation TypeScript/Vite et les endpoints via FastAPI TestClient sont vérifiés.
- L'interface représente les statuts et donne accès aux opérations supportées par l'API; aucun dashboard Power BI ou modèle IA non disponible n'est simulé.
- Le dataset Car Damage a encore des anomalies et groupes de doublons à arbitrer selon `data/processed/car_damage_review/`. La conversion et l'entraînement attendent la validation finale déjà convenue.
