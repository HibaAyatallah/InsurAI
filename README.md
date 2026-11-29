# InsurAI

Plateforme d'assistance à la gestion de sinistres automobiles. Cette version fournit une API FastAPI authentifiée, une base SQLAlchemy, le dépôt et la lecture de documents, des règles de contrôle de déclarations, une recherche de contrats avec citations, des rapports persistés et une interface React connectée. L'outil prépare une revue humaine : il ne prend pas de décision d'indemnisation.

## État réellement implémenté

- Authentification par compte et jeton bearer signé, mots de passe hachés avec scrypt et séparation des dossiers par propriétaire.
- CRUD complet des sinistres, véhicules associés, pagination, validation métier et pièces jointes PDF/JPEG/PNG/WebP contrôlées (taille, signature, décodage image).
- Documents consultables et téléchargeables par leur propriétaire. Extraction PDF via PyMuPDF et OCR EasyOCR local pour images/pages scannées si les poids sont disponibles (aucun téléchargement implicite).
- Analyse textuelle par règles transparentes (dates, mentions, montants, références); pas d'inférence de causalité ou de responsabilité.
- RAG hybride BM25 + embeddings `multilingual-e5-small` avec index SQLite persistant, ingestion PDF/OCR, citations fichier/page et génération Ollama ou OpenAI-compatible. La validation est faite affirmation par affirmation, vérifie la provenance et le lien lexical avec la question, et isole les éléments non confirmés; elle reste heuristique et n'est pas une preuve logique.
- Agent d'aide à la revue qui assemble les champs, les extraits OCR persistés, les règles NLP, les résultats visuels persistés et les extraits RAG. Rapport enregistré avec provenance et validation humaine requise.
- Inférence YOLO réelle avec poids locaux et Ultralytics. Le checkpoint fourni est COCO : présence de véhicules uniquement, pas de classification des dommages InsurAI.
- Dashboard, pages dossiers, documents, rapports et paramètres alimentés par les réponses API.
- Modèles SQLAlchemy : `User`, `Claim`, `Vehicle`, `Document`, `Damage`, `InsurancePolicy`, `AnalysisReport`, `ImageAnalysis`; migrations Alembic additives et idempotentes.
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

- **Computer Vision** : YOLO11n-seg COCO a été chargé et exécuté en smoke test sur une image temporaire, et expose 80 classes COCO sans aucune classe de dommage InsurAI. Aucune photo d'origine n'était présente dans `data/raw/car_damage/image/` pendant ce contrôle; l'inférence sur une photo réelle n'est donc pas validée. L'endpoint de dégâts refuse tout modèle sans classe InsurAI. Les annotations décrites dans les rapports restent à arbitrer avant entraînement. Voir [COMPUTER_VISION_GUIDE.md](COMPUTER_VISION_GUIDE.md).
- **OCR** : PyMuPDF extrait les PDF texte et EasyOCR local est installé avec ses poids; un smoke test réel sur une image temporaire a lu « SINISTRE ASSURANCE / 10 JOUF » au lieu de « JOURS », donc l'OCR fonctionne mais peut faire des erreurs. Aucun poids n'est téléchargé. Les pages OCR indisponibles sont signalées sans inventer de texte.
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

Dernière vérification : `pytest tests -q` : 58 réussis, 1 avertissement non bloquant; `npm run build` réussi; smoke test HTTP santé/CORS réussi sur une base temporaire. L'intégration E5 et les essais Llama utilisent une copie temporaire de l'index. Une génération réelle Ollama répond à la question de référence page 11 avec citation exacte. Un second essai réel a détecté une clause vraie mais hors sujet; le garde-fou la marque désormais non confirmée et demande une recherche complémentaire. OCR EasyOCR réel a lu une image temporaire avec une erreur sur un mot. YOLO a tourné sur une image temporaire vierge seulement pour vérifier chargement et classes; aucune photo de dataset réelle n'est disponible. Aucun entraînement n'a eu lieu.

## Données et confidentialité

Les jeux originaux restent sous `data/raw/` et sont ignorés par Git. Le rapport d'exploration et les notebooks se trouvent dans `data/` et `notebooks/`. Voir `data/README.md` et `data/DATASET_ANALYSIS_REPORT.md`. Les fichiers téléversés sont locaux, sans antivirus ni chiffrement au repos intégrés; configurez un stockage et une politique de rétention adaptés avant tout usage réel de données personnelles.

## Limites connues

- Docker Desktop était indisponible dans l'environnement de réalisation : Compose est préparé mais `docker compose up` n'a pas pu être validé ici.
- Aucun serveur PostgreSQL externe n'était actif; la suite emploie SQLite temporaire.
- Pas d'E2E navigateur automatisé. La compilation TypeScript/Vite et les endpoints via FastAPI TestClient sont vérifiés.
- L'interface représente les statuts et donne accès aux opérations supportées par l'API; aucun dashboard Power BI ou modèle IA non disponible n'est simulé.
- Le dataset Car Damage a encore des anomalies et groupes de doublons à arbitrer selon `data/processed/car_damage_review/`. La conversion et l'entraînement attendent la validation finale déjà convenue.

## Scénario de démonstration (5 à 7 minutes)

1. Se connecter avec un compte de démonstration préparé par l'équipe (ne pas exposer un compte personnel devant le jury).
2. Ouvrir **Sinistres**, créer un dossier avec les informations de démonstration clairement identifiées comme telles, puis le consulter.
3. Ajouter un PDF de constat fourni pour la soutenance; lancer **Extraire** et montrer le texte/source conservés. Ne pas présenter les champs extraits comme confirmés.
4. Ouvrir **Assistant**, indexer les contrats locaux si nécessaire, demander : « Selon la page 11 du document CG_AssurAuto_Plus, où sont mentionnées les garanties souscrites ? »
5. Montrer la réponse Llama avec `CG_AssurAuto_Plus...pdf`, page 11 et l'extrait exact. Signaler toute ligne « À vérifier » et vérifier la clause dans le PDF.
6. Dans **Documents et images**, si une vraie photo d'essai approuvée est disponible, lancer **Analyser l'image** et montrer les détections de véhicule séparément des dommages; le modèle COCO actuel ne reconnaît pas les sept classes de dégâts.
7. Générer le rapport d'aide à la revue et conclure que la décision reste humaine.
