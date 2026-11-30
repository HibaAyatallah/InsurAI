# InsurAI

Plateforme d'assistance à la gestion de sinistres automobiles. Cette version fournit une API FastAPI authentifiée, une base SQLAlchemy, le dépôt et la lecture de documents, des règles de contrôle de déclarations, une recherche de contrats avec citations, des rapports persistés et une interface React connectée. L'outil prépare une revue humaine : il ne prend pas de décision d'indemnisation.

## État réellement implémenté

- Authentification par compte et jeton bearer signé, mots de passe hachés avec scrypt et séparation des dossiers par propriétaire.
- CRUD complet des sinistres, véhicules associés, pagination, validation métier et pièces jointes PDF/JPEG/PNG/WebP contrôlées (taille, signature, décodage image).
- Documents consultables et téléchargeables par leur propriétaire. Extraction PDF via PyMuPDF et OCR EasyOCR local pour images/pages scannées si les poids sont disponibles (aucun téléchargement implicite).
- Analyse textuelle par règles transparentes (dates, mentions, montants, références); pas d'inférence de causalité ou de responsabilité.
- RAG hybride BM25 + embeddings `multilingual-e5-small` avec index SQLite persistant, ingestion PDF/OCR, citations fichier/page et génération Ollama ou OpenAI-compatible. La validation est faite affirmation par affirmation, vérifie la provenance et le lien lexical avec la question, et isole les éléments non confirmés; elle reste heuristique et n'est pas une preuve logique.
- Agent d'aide à la revue qui assemble les champs, les extraits OCR persistés, les règles NLP, les résultats visuels persistés et les extraits RAG. Rapport enregistré avec provenance et validation humaine requise.
- Inférence YOLO réelle avec poids locaux et Ultralytics. Le checkpoint COCO sert à la présence de véhicules; un checkpoint de détection de dommages InsurAI à sept classes existe aussi, mais reste expérimental et de faible performance (mAP@50 mesuré : 0,127).
- Dashboard, pages dossiers, documents, rapports et paramètres alimentés par les réponses API.
- Modèles SQLAlchemy : `User`, `Claim`, `Vehicle`, `Document`, `Damage`, `InsurancePolicy`, `AnalysisReport`, `ImageAnalysis`; migrations Alembic additives et idempotentes.
- Datasets locaux et outils de revue Car Damage conservés. Aucune annotation source n'est modifiée. La conversion YOLO et l'entraînement restent bloqués par l'arbitrage non terminé des anomalies/duplicats déjà documentés.

Voir [PROJECT_AUDIT.md](PROJECT_AUDIT.md) pour les constats de départ et [ARCHITECTURE.md](ARCHITECTURE.md) pour les composants et limites.

## Technologies, modèles et jeux de données

| Partie | Technologies / modèle | Rôle |
|---|---|---|
| Interface | React 18, TypeScript, Vite 6, Tailwind/CSS | Parcours de gestion et visualisation des preuves |
| API et persistance | Python 3.12, FastAPI, SQLAlchemy, Alembic, SQLite | API authentifiée et base locale migrée |
| OCR / PDF | PyMuPDF, EasyOCR local | Texte PDF et OCR des images/pages scannées |
| Recherche documentaire | BM25, `intfloat/multilingual-e5-small`, SQLite | Recherche hybride avec fichier, page et extrait |
| Génération RAG | Ollama `llama3.2` (ou endpoint OpenAI-compatible configuré) | Reformulation des passages retrouvés, puis vérification lexicale conservatrice |
| Vision | Ultralytics YOLO11n-seg COCO et baseline YOLO11n Detection à sept classes | Véhicules pour COCO; détections de dommages expérimentales pour le baseline |
| NLP / agent | Regex explicites et orchestration Python déterministe | Champs, incohérences, preuves et recommandations; pas de décision autonome |

Les données locales comprennent `car_damage` (13 945 images, 36 081 polygones, sept classes), `fraud_oracle.csv` (15 420 lignes × 33 colonnes), deux PDF de déclarations/rapports d'accident et trois PDF contractuels. Les jeux tabulaires ne sont pas branchés à un modèle de fraude dans l'application. Les annotations images comportent des doublons et des coordonnées à examiner; les photos peuvent inclure des identifiants/filigranes. Les données sources, modèles et résultats d'exécution ne sont pas destinés à être publiés. Voir [data/DATASET_ANALYSIS_REPORT.md](data/DATASET_ANALYSIS_REPORT.md), [COMPUTER_VISION_GUIDE.md](COMPUTER_VISION_GUIDE.md) et [RAG_GUIDE.md](RAG_GUIDE.md).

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
.\.venv\Scripts\python.exe -m uvicorn app.main:app --reload
```

Cette commande utilise l'environnement Python 3.12 présent dans ce dépôt. Pour créer un nouvel environnement, utiliser Python 3.12, installer `requirements.txt`, puis `requirements-rag.txt`; l'installation d'un nouveau PyTorch peut être volumineuse.

L'API est sur <http://localhost:8000>, OpenAPI sur <http://localhost:8000/docs>, santé sur <http://localhost:8000/api/v1/health>. SQLite local est utilisé par défaut; Alembic initialise/complète son schéma au démarrage. En environnement de développement, un secret aléatoire de processus est généré s'il n'est pas fourni et les jetons expirent au redémarrage. Configurez `AUTH_SECRET` explicitement pour conserver les sessions et toujours en production.

### PostgreSQL via Docker Compose

À la racine, créer `.env` (il est ignoré par Git) à partir du modèle `.env.example` et définir des secrets locaux :

```powershell
$postgresSecret = python -c "import secrets; print(secrets.token_urlsafe(32))"
$authSecret = python -c "import secrets; print(secrets.token_urlsafe(48))"
"POSTGRES_PASSWORD=$postgresSecret`nAUTH_SECRET=$authSecret" | Set-Content .env
docker compose up --build
```

Compose démarre PostgreSQL 16, applique les migrations avant de servir l'API et publie l'interface sur <http://localhost:5173>. Les documents PDF, les poids OCR/YOLO et le cache Hugging Face local sont montés; l'index RAG reste dans `storage/rag/`. Aucun modèle n'est téléchargé au démarrage. Pour joindre Ollama depuis Docker, le fournisseur est configuré vers `host.docker.internal`; l'hôte doit exposer Ollama à Docker et `RAG_LLM_BASE_URL` peut être ajustée dans `.env`. EasyOCR s'exécute sur CPU. YOLO utilise CUDA si l'override GPU est activé et que Docker Desktop expose le GPU; sinon il reste utilisable sur CPU.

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
npm run dev
```

Par défaut, le navigateur contacte `http://localhost:8000`. Pour une autre URL, définir `VITE_API_URL` avant `npm run dev` (racine de l'API, sans `/api/v1`). Le frontend fonctionne après l'inscription d'un compte sur la page d'accueil. Avant l'Assistant, démarrer Ollama avec `ollama serve` si le service est arrêté; sur le PC audité `llama3.2` est déjà installé. Dans la page Assistant, lancer **Indexer les contrats locaux** avant la première question.

Les versions de base et IA sont épinglées pour aligner le venv Windows et Docker. Pour installer les runtimes vision/OCR localement, installer la paire PyTorch/TorchVision correspondant au CUDA local puis `pip install -r requirements-ai.txt`. Pour installer seulement la bibliothèque des embeddings RAG : `pip install -r requirements-rag.txt`. Les modèles sont chargés depuis le cache local; l'application ne les télécharge pas.

## Variables de configuration

| Variable | Valeur de développement | Rôle |
|---|---|---|
| `DATABASE_URL` | `sqlite:///./insurai.db` | URL SQLAlchemy; Postgres: `postgresql+psycopg://...` |
| `AUTH_SECRET` | Généré aléatoirement si vide en développement | Signature des jetons; obligatoire hors développement |
| `ACCESS_TOKEN_EXPIRE_MINUTES` | `60` | Durée du jeton |
| `STORAGE_DIR` | `../storage/uploads` depuis `backend` | Dépôt des uploads |
| `MAX_UPLOAD_SIZE` | `20971520` | Limite d'upload, octets |
| `ALLOWED_ORIGINS` | `http://localhost:5173` | Origines CORS, séparées par virgules |
| `INSURANCE_DOCS_DIR` | `../data/raw/insurance_documents` depuis `backend` | PDFs sources partagés à indexer explicitement |
| `OCR_MODEL_DIR` | `../storage/ocr_models` depuis `backend` | Poids EasyOCR locaux, sans téléchargement automatique |
| `YOLO_MODEL_PATH` | `../storage/vision_models/yolo11n-seg.pt` localement | Modèle générique historique, non spécialisé dommages |
| `EXPERIMENTAL_DAMAGE_MODEL_PATH` | `../runs/damage_detection/baseline_yolo11n_detection_416_b1_3ep/weights/best.pt` localement | YOLO11n Detection InsurAI expérimental; Docker monte le checkpoint local depuis `runs/` |
| `VITE_API_URL` | `http://localhost:8000` | Racine de l'API vue par le navigateur |
| `RAG_INDEX_PATH` | `../storage/rag/index.sqlite3` | Index vectoriel persistant |
| `RAG_UPLOAD_DIR` | `../storage/rag_uploads` | PDFs RAG privés téléversés par compte |
| `RAG_EMBEDDING_MODEL` | `intfloat/multilingual-e5-small` | Embeddings multilingues locaux |
| `RAG_MIN_SCORE` / `RAG_ANSWER_OVERLAP_THRESHOLD` | `0.30` / `0.80` | Seuil de recherche et recouvrement lexical minimal (plancher 0.80) pour valider une affirmation |
| `RAG_LLM_PROVIDER` / `RAG_LLM_MODEL` | `ollama` / `llama3.2` | Modèle de génération local par défaut |
| `RAG_LLM_BASE_URL` / `RAG_LLM_API_KEY` | `http://localhost:11434` / vide | Endpoint du modèle; clé seulement pour un fournisseur compatible |

Le `.env.example` racine sert au lancement Compose. Pour l'exécution locale, garder les chemins de modèle locaux, par exemple `YOLO_MODEL_PATH=../storage/vision_models/yolo11n-seg.pt` et `EXPERIMENTAL_DAMAGE_MODEL_PATH=../runs/damage_detection/baseline_yolo11n_detection_416_b1_3ep/weights/best.pt`. Le checkpoint est expérimental (mAP@50 mesuré : 0,127) : ses scores ne sont pas des probabilités et ne doivent pas soutenir une décision d'indemnisation; une absence de détection ne signifie pas absence de dommage. `frontend/.env.example` configure l'URL API de Vite. Ne jamais versionner de secret réel.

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
| `GET` | `/rag/health`, `/rag/documents` | État et documents indexés visibles par le compte |
| `POST` | `/rag/ingest` | Indexer les PDF locaux ou téléverser un document privé |
| `POST` | `/rag/query` | Recherche hybride, réponse générée et citations vérifiables |
| `DELETE` | `/rag/documents/{document_id}` | Supprimer un PDF privé et ses vecteurs |
| `POST` / `GET` | `/documents/{id}/analyze-image`, `/image-analyses` | Analyser une image et lire les résultats sauvegardés |

## IA : état et limites

- **Computer Vision** : `YOLO_MODEL_PATH` pointe vers YOLO11n-seg COCO pour les classes de véhicules uniquement. `EXPERIMENTAL_DAMAGE_MODEL_PATH` pointe vers un baseline YOLO11n Detection avec les classes `be_den`, `mat_bo_phan`, `mop_lom`, `rach`, `thung`, `tray_son`, `vo_kinh`. Une inférence réelle sur une photo du dataset a retourné des boîtes et scores; le mAP@50 documenté est 0,127. Les scores ne sont pas des probabilités et une absence de détection ne prouve pas l'absence de dommage. Voir [COMPUTER_VISION_GUIDE.md](COMPUTER_VISION_GUIDE.md).
- **OCR** : PyMuPDF a extrait 58 pages/58 221 caractères d'un PDF local; EasyOCR a détecté trois régions sur une photo du dataset. Les erreurs de lecture restent possibles; aucun poids n'est téléchargé automatiquement.
- **NLP** : règles explicites pour extraire dates, montants avec devise, références et mentions simples depuis les déclarations et textes OCR persistés; aucune causalité ni responsabilité n'est inférée.
- **RAG** : embeddings `intfloat/multilingual-e5-small` du cache local, recherche hybride cosinus/BM25 et index SQLite persistant avec page/provenance. La génération réelle Ollama `llama3.2:latest` a été testée; le validateur sélectionne les affirmations pertinentes étayées et signale séparément les autres. Le contrôle lexical n'est pas une preuve logique. Voir [RAG_GUIDE.md](RAG_GUIDE.md).
- **Agent** : orchestration déterministe des composants disponibles; identifie des pièces minimales manquantes et propose des vérifications. Pas de LangGraph ni d'autonomie d'indemnisation dans cette version.
- Aucun entraînement de modèle de dommages n'a été réalisé. Pas de métriques de performance revendiquées.

## Tests et vérifications

```powershell
cd backend
.\.venv\Scripts\python.exe -m pytest -q
cd ..\frontend
npm run build
```

Vérification finale de livraison : `backend/.venv/Scripts/python.exe -m pytest -q` : **62 réussis**, 1 avertissement de dépréciation; `frontend/npm run build` réussi (TypeScript + Vite, 1 577 modules). Le smoke test réel d'intégration SQLite a appliqué les migrations, créé un compte de démonstration, extrait un PDF, exécuté YOLO sur une photo locale, généré un rapport puis relu ses preuves persistées. La génération Ollama réelle a répondu à la question de référence page 11 avec citation exacte. Les essais utilisent une copie temporaire de l'index RAG; les sources PDF/photos n'ont pas été modifiées. Aucune inférence ne prend de décision d'indemnisation.

## Données et confidentialité

Les jeux originaux restent sous `data/raw/` et sont ignorés par Git. Le rapport d'exploration et les notebooks se trouvent dans `data/` et `notebooks/`. Voir `data/README.md` et `data/DATASET_ANALYSIS_REPORT.md`. Les fichiers téléversés sont locaux, sans antivirus ni chiffrement au repos intégrés; configurez un stockage et une politique de rétention adaptés avant tout usage réel de données personnelles.

## Limites connues

- Docker Desktop était indisponible dans l'environnement de réalisation : Compose est préparé mais `docker compose up` n'a pas pu être validé ici.
- Aucun serveur PostgreSQL externe n'était actif; la suite emploie SQLite temporaire.
- Pas de suite E2E navigateur automatisée; répéter le parcours manuel avec [DEMO_GUIDE.md](DEMO_GUIDE.md). La compilation, les endpoints et le workflow IA complet via FastAPI TestClient sont vérifiés.
- L'interface représente les statuts et donne accès aux opérations supportées par l'API; aucun dashboard Power BI ou modèle IA non disponible n'est simulé.
- Le dataset Car Damage a encore des anomalies et groupes de doublons à arbitrer selon `data/processed/car_damage_review/`. La conversion et l'entraînement attendent la validation finale déjà convenue.

## Démonstration locale

Un compte et un dossier fictifs sont préparés dans la base SQLite locale. Les identifiants sont fournis séparément à l'équipe; ils ne sont pas enregistrés dans ce README. Le PDF et les copies de photos sont placés sous `storage/demo/`, ignoré par Git. Voir [DEMO_GUIDE.md](DEMO_GUIDE.md) pour le parcours détaillé, la question RAG de référence et les avertissements à présenter au jury.
