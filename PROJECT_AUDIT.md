# InsurAI — audit initial du projet

Date de l'audit : 27 novembre 2026. Audit réalisé avant les changements d'implémentation de cette phase. Les tests ont utilisé la base temporaire définie par `backend/tests/test_api.py`; la base persistante `backend/insurai.db` a été ouverte en lecture seule.

## 1. Fonctionnalités terminées et vérifiées

| Fonctionnalité | État vérifié | Fichiers concernés |
|---|---|---|
| API FastAPI et documentation OpenAPI | Application chargeable; routes sous `/api/v1`; OpenAPI fourni par FastAPI | `backend/app/main.py`, `backend/app/api/routes/health.py`, `backend/app/api/routes/claims.py` |
| Santé | `GET /api/v1/health` testé | `backend/app/api/routes/health.py`, `backend/tests/test_api.py` |
| Modèles et relations ORM | Les 7 modèles sont enregistrés; tests de métadonnées passent | `backend/app/models/entities.py`, `backend/app/models/__init__.py`, `backend/app/db/base.py` |
| Création, liste, lecture, modification et suppression d'un sinistre | CRUD testé sur SQLite temporaire; validations, pagination, statuts inconnus/nulls et 404 testés | `backend/app/api/routes/claims.py`, `backend/app/schemas/claim.py`, `backend/tests/test_api.py` |
| Ajout de fichiers | PDF et images JPEG/PNG/WebP acceptés; type, signature, taille, fichier vide et sinistre inexistant testés; stockage aléatoire hors du nom fourni | `backend/app/api/routes/claims.py`, `backend/app/models/entities.py`, `backend/tests/test_api.py` |
| Configuration PostgreSQL | L'URL SQLAlchemy psycopg est construite et testée; le dialecte PostgreSQL n'a pas été testé contre un serveur en exécution | `backend/app/core/config.py`, `backend/app/db/session.py`, `docker-compose.yml`, `backend/tests/test_api.py` |
| CORS local | Pré-vol pour `http://localhost:5173` testé | `backend/app/main.py`, `backend/app/core/config.py`, `backend/tests/test_api.py` |
| Interface React | TypeScript strict et build Vite réussis; l'application charge santé et sinistres depuis l'API; création et upload sont reliés au backend | `frontend/src/App.tsx`, `frontend/src/main.tsx`, `frontend/src/styles.css`, `frontend/vite.config.ts` |
| Structure des datasets | Quatre jeux locaux présents et décrits | `data/README.md`, `data/DATASET_ANALYSIS_REPORT.md`, `data/raw/` |
| Revue Car Damage | Inventaire, validateur, comparaison des doublons, interface de revue et décision d'exclusion de la région approuvée sont présents | `scripts/validate_annotations.py`, `scripts/detect_duplicates.py`, `scripts/build_car_damage_review.py`, `scripts/build_car_damage_reconciliation.py`, `scripts/record_car_damage_review_decisions.py`, `data/processed/car_damage_review/` |

## 2. Fonctionnalités développées mais incomplètes

| Fonctionnalité | Limite constatée | Fichiers concernés |
|---|---|---|
| PostgreSQL | Configuration Docker et pilote présents, mais Docker Engine est arrêté/indisponible; aucun test d'intégration PostgreSQL exécuté | `docker-compose.yml`, `backend/requirements.txt` |
| Évolution du schéma | `Base.metadata.create_all()` initialise les tables mais ne migre pas les bases existantes; aucun Alembic/migration n'est présent | `backend/app/main.py`, `backend/app/db/` |
| Gestion des dossiers côté UI | Liste, recherche, modal de création et fichiers fonctionnent; navigation, filtres « Tous/Ouverts » et pages Documents/Analyses/Équipe/Paramètres ne chargent pas de vues dédiées | `frontend/src/App.tsx` |
| Données de création | Le nom assuré est incorporé au texte et au titre; le modèle `Claim` ne possède pas de champ assuré dédié et le champ véhicule est envoyé comme marque complète | `frontend/src/App.tsx`, `backend/app/schemas/claim.py`, `backend/app/models/entities.py` |
| Statistiques | Nombre de dossiers et ouverts dérivés de la liste chargée (limitée à 50); durée moyenne et graphiques explicitement indisponibles | `frontend/src/App.tsx` |
| Documents | Les métadonnées sont incluses dans le détail d'un sinistre, mais il n'y a ni route autonome de liste/téléchargement ni extraction | `backend/app/api/routes/claims.py`, `backend/app/schemas/claim.py` |
| Préparation de jeux tabulaires | Notebooks génériques lisibles; le notebook de split exige que l'étudiante configure cible/groupe. Il ne fait pas de split classifié adapté à `fraud_oracle.csv` tant que ces choix ne sont pas renseignés | `notebooks/02_nettoyage_pretraitement.ipynb`, `notebooks/03_preparation_entrainement.ipynb` |
| Dataset Car Damage | Outillage de réconciliation et propositions présents; 1 592 régions hors limites restent à valider et les 18 groupes exacts restent en arbitrage; une exclusion approuvée est documentée mais aucun dataset préparé n'est matérialisé | `data/processed/car_damage_review/`, `scripts/prepare_yolo_dataset.py` |

## 3. Fonctionnalités absentes

- Authentification, inscription, gestion des sessions/tokens, autorisation et endpoints utilisateurs; le modèle `User` seul ne les implémente pas.
- Endpoints analytiques calculant des agrégats depuis la base.
- Détection/classification CV, OCR, NLP, RAG, agent, génération de rapports et évaluation de modèle. `backend/app/ai/` ne contient qu'un README de points d'extension.
- Poids de modèle (`.pt`, `.onnx`, `.safetensors`, etc.) dans le projet ou `data/processed/`.
- Migrations DB, tests React/API navigateur, CI, contrat de sécurité et politique de rétention des documents.
- Table de correspondance métier pour les 7 libellés de classe du dataset; les valeurs d'origine restent nécessaires.

## 4. Bugs, risques et problèmes techniques

1. Les contrôles SQLAlchemy et les tests actuels utilisent SQLite; le serveur PostgreSQL n'a pas été démarré. La présence de la chaîne de connexion ne démontre pas à elle seule l'intégration opérationnelle.
2. Les composants de navigation et plusieurs boutons du frontend ne correspondent pas à des pages/filtrages réels. Les cartes indiquent correctement que des mesures sont indisponibles; le graphique est un placeholder explicite.
3. La création UI ne conserve pas séparément le nom de l'assuré; l'information est seulement concaténée à la description. Le schéma d'API ne permet pas de distinguer marque et modèle du véhicule dans ce formulaire.
4. La suppression d'un sinistre supprime les lignes avant les fichiers. Un échec du nettoyage disque peut laisser des fichiers orphelins; l'action est une suppression définitive sans confirmation applicative.
5. L'upload vérifie l'en-tête déclarée et la signature initiale, mais ne fait pas de validation complète de parseur, d'antivirus ou de décodage de l'image/PDF. L'endpoint asynchrone lit en mémoire jusqu'à 20 Mo et écrit le fichier de façon synchrone.
6. L'initialisation `create_all` n'est pas une stratégie de migration pour une base utilisée et risque de laisser le schéma persistant différent des modèles.
7. Les références de sinistre ont un suffixe aléatoire court (32 bits); une collision est improbable mais l'erreur d'unicité n'est pas traduite en réponse API contrôlée.
8. Le rapport dataset signale 1 593 polygones hors limites, cinq groupes exacts inter-splits et des filigranes contenant potentiellement des informations personnelles. La décision d'exclure la région entièrement hors image est enregistrée, mais la validation finale des autres régions et des masques de doublons reste requise.
9. La valeur PostgreSQL de développement par défaut dans Compose est volontairement publique (`change_me_local_only`); elle doit être remplacée dans `.env` pour tout partage. Aucun fichier `.env` local n'a été trouvé.
10. Docker Desktop/Engine n'est pas accessible dans cet environnement; ni `docker compose up`, ni les images conteneurisées n'ont été exécutés.

## Données et modèles observés

- `data/raw/car_damage/`: 13 945 JPEG, 2 JSON; 36 081 polygones, 7 classes. Annotations personnalisées `all_x`/`all_y`/`class`, non YOLO.
- `data/raw/insurance_claims/fraud_oracle.csv`: 15 420 × 33, déséquilibre fraude décrit dans `data/DATASET_ANALYSIS_REPORT.md`; notebook de nettoyage générique, aucun modèle entraîné.
- `data/raw/accident_reports/`: deux PDF.
- `data/raw/insurance_documents/`: trois PDF.
- Aucun modèle IA pré-entraîné/fine-tuné ou artefact d'index vectoriel trouvé.
- La base locale SQLite contient les sept tables et actuellement zéro enregistrement dans chaque table (lecture seule).

## Vérifications de départ

- `backend/.venv/Scripts/python.exe -m pytest -q`: **6 passed**. Il faut autoriser les sockets locaux pour que `TestClient` initialise l'event loop Windows dans cet environnement.
- `frontend/npm run build`: **réussi** (`tsc -b` puis Vite; 1 577 modules transformés).
- `docker version`: **indisponible**, Docker Desktop Engine n'est pas démarré.
- Les dépendances lourdes CV/OCR/NLP/RAG (OpenCV, Ultralytics, EasyOCR, Transformers, LangChain, LangGraph, FAISS/Chroma, PyMuPDF, Torch) ne sont pas installées dans l'environnement backend.

## Décision de développement

L'implémentation peut fiabiliser le backend, compléter les routes et vues réellement soutenues par des données, et préparer des adaptateurs IA qui retournent une indisponibilité explicite quand leur modèle/dépendance manque. Aucun modèle IA ne sera simulé. Le dataset Car Damage ne peut pas servir à une conversion/évaluation YOLO finale tant que les 1 592 régions restantes et les groupes de masques n'ont pas été arbitrés; aucune donnée brute ne sera modifiée.

## Résultat de l'implémentation et validation (27 novembre 2026)

Le rapport ci-dessus décrit l'état initial, avant les changements. La première version est maintenant implémentée : authentification/autorisation, migrations, endpoints documents et analytics, revue déterministe, recherche contractuelle BM25, résultats OCR persistés, pages UI réelles et documentation ont été ajoutés. Les limites IA décrites dans `README.md` et `ARCHITECTURE.md` restent explicites.

Vérifications après changements :

- `backend/.venv/Scripts/python.exe -m pytest -q`: **15 passed**, un avertissement de dépréciation provenant de Starlette/httpx TestClient.
- `frontend/npm run build`: **réussi**, TypeScript et Vite.
- Smoke test Uvicorn réel sur port temporaire avec SQLite temporaire : **GET /api/v1/health = 200, status=ok**.
- Smoke test Vite réel sur port temporaire : **GET / = 200**, page InsurAI servie.
- `docker compose config --quiet`: **réussi** avec valeurs temporaires de validation.
- Démarrage Docker/PostgreSQL : **non vérifiable**, Docker Engine absent (pipe Docker Desktop introuvable). Aucune connexion serveur Postgres revendiquée.
- Les tests API couvrent auth/isolation, CRUD, erreurs de validation (dont JSON non fini), uploads/rejet/limite, OCR PDF, téléchargement, RAG/citations, rapport agent, migrations et modèles/configuration SQLAlchemy.
- La base utilisateur de développement n'a pas été réinitialisée. Les smoke tests ont utilisé puis supprimé des bases et stockages temporaires.

Les modèles CV/NLP/RAG génératifs ne sont pas entraînés ni simulés. Les annotations originales Car Damage et les décisions encore en attente sont préservées; conversion YOLO et entraînement restent suspendus selon la validation finale demandée dans le fil précédent.
