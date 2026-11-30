# RAG InsurAI : installation et démonstration

## Fonctionnement

Le RAG extrait chaque page avec PyMuPDF. Pour une page scannée, il tente EasyOCR avec les poids déjà présents dans `storage/ocr_models/`. Il découpe le texte par paragraphes et phrases, conserve le chevauchement, le nom du fichier et la page, puis calcule des embeddings normalisés avec `intfloat/multilingual-e5-small` sur CPU. La recherche combine similarité cosinus et BM25. Les documents et vecteurs sont persistés dans `storage/rag/index.sqlite3`; ils ne sont pas recalculés au redémarrage. Les imports personnels et leurs index sont cloisonnés par utilisateur.

Le modèle d'embeddings est chargé uniquement depuis le cache Hugging Face local (`local_files_only=True`). Aucun poids n'est téléchargé par l'application. Le modèle `intfloat/multilingual-e5-small` a été chargé et testé en recherche réelle dans l'environnement local. Ollama retourne localement `llama3.2:latest` et `bge-m3:latest` avec `ollama list`; la configuration InsurAI utilise `llama3.2`, pas BGE-M3, pour la génération. La génération s'exécute seulement si des passages sont retrouvés. Ollama utilise une température de 0,1, une sortie non streamée et un budget plafonné à 384 tokens. Le validateur examine chaque affirmation, son lien avec la question, les nombres et les négations, puis conserve les affirmations étayées avec leur citation exacte. Les affirmations incertaines sont isolées au lieu de faire rejeter toute une réponse partiellement fondée. Si le fournisseur échoue ou qu'une réponse générée incomplète est rejetée, InsurAI peut renvoyer au plus deux clauses complètes copiées sans reformulation depuis les passages pertinents; l'interface les distingue comme réponse extractive. Ce contrôle lexical reste heuristique, pas une preuve logique; les citations exactes (fichier/page/extrait) restent visibles.

Les requêtes sur les exclusions générales priorisent les sections générales (ex. Assur'Auto Plus, page 33); celles qui ciblent une garantie priorisent les exclusions de cette garantie (ex. Protection du Conducteur, page 15). La portée est affichée avec chaque passage; la réponse générée reste courte et doit être contrôlée à partir des citations.

## Démarrage local Windows

Dans un terminal, démarrer Ollama si ce n'est pas déjà fait :

```powershell
ollama serve
```

Le modèle configuré est `llama3.2`. Il doit apparaître avec `ollama list`. Aucun `ollama pull` n'est requis sur le PC audité; les deux modèles `llama3.2` et `bge-m3` sont déjà présents. `bge-m3` n'est pas utilisé par la configuration actuelle.

Dans un second terminal, lancer le backend avec l'environnement local existant :

```powershell
cd backend
.\.venv\Scripts\python.exe -m uvicorn app.main:app --reload
```

Puis lancer le frontend :

```powershell
cd frontend
npm run dev
```

Si `sentence-transformers` n'est pas installé dans un autre environnement Python, installer l'extra dédié :

```powershell
cd backend
python -m pip install -r requirements-rag.txt
```

Cette installation n'installe pas de modèle. Il faut placer le modèle d'embedding dans le cache Hugging Face local avant d'interroger le RAG; l'API répondra clairement `503` si le cache est absent.

## Configuration

Les valeurs sont documentées dans `.env.example` :

| Variable | Valeur locale par défaut | Rôle |
|---|---|---|
| `RAG_INDEX_PATH` | `../storage/rag/index.sqlite3` | Index SQLite persistant |
| `RAG_UPLOAD_DIR` | `../storage/rag_uploads` | PDFs importés par les utilisateurs |
| `RAG_EMBEDDING_MODEL` | `intfloat/multilingual-e5-small` | Embeddings français/arabe compacts, chargés localement |
| `RAG_CHUNK_SIZE` / `RAG_CHUNK_OVERLAP` | `900` / `120` caractères | Paramètres du chunking |
| `RAG_MIN_SCORE` | `0.30` | Seuil avant génération; à calibrer sur un corpus évalué |
| `RAG_ANSWER_OVERLAP_THRESHOLD` | `0.80` | Recouvrement lexical minimal pour valider une affirmation; le code impose un plancher de 0.80 |
| `RAG_LLM_PROVIDER` | `ollama` | `ollama` ou `openai-compatible` |
| `RAG_LLM_BASE_URL` | `http://localhost:11434` | Adresse Ollama; pour Docker, `host.docker.internal` |
| `RAG_LLM_MODEL` | `llama3.2` | Modèle de génération déjà présent localement |
| `RAG_LLM_API_KEY` | vide | Clé facultative pour un serveur OpenAI compatible; jamais versionnée |

L'extra `requirements-rag.txt` verrouille la dépendance aux embeddings. Une clé fournisseur doit rester dans l'environnement local et ne jamais être ajoutée au dépôt.

## API

Tous les endpoints requièrent un bearer token utilisateur.

| Méthode | Endpoint | Fonction |
|---|---|---|
| `GET` | `/api/v1/rag/health` | État du magasin d'index et configuration du modèle |
| `GET` | `/api/v1/rag/documents` | Liste des PDFs partagés et des PDFs privés du compte |
| `POST` | `/api/v1/rag/ingest?include_local=true` | Indexe les PDF de `INSURANCE_DOCS_DIR`; répétable sans doublons |
| `POST` | `/api/v1/rag/ingest?include_local=false` | Importe un PDF multipart `file` dans l'espace privé |
| `POST` | `/api/v1/rag/search` | Recherche hybride et extraits cités, sans génération |
| `POST` | `/api/v1/rag/query` | Recherche hybride puis réponse générée et citée |
| `DELETE` | `/api/v1/rag/documents/{document_id}` | Supprime le PDF privé et ses chunks/vecteurs; le corpus partagé est protégé |

Les erreurs de signature, fichiers trop gros, PDF illisibles et PDF sans texte/OCR sont signalées sans enregistrer de document exploitable. Les PDF partiellement lisibles sont indexés avec un statut `partial`.

## Questions de démonstration

- « Quelle franchise est mentionnée pour le bris de glace ? »
- « Quelles exclusions concernent le vol du véhicule ? »
- « Le document indique-t-il un délai de déclaration après l'accident ? »

Présenter systématiquement la réponse avec les extraits cités et rappeler que l'application assiste l'analyse : elle ne confirme pas une garantie et ne décide pas d'indemniser.

## Vérification réelle de livraison

Avec l'index local existant, la question de référence sur les garanties souscrites à la page 11 du document CG_AssurAuto Plus a été envoyée au modèle Ollama `llama3.2`. La réponse a cité `CG_AssurAuto_Plus_-_Version_11_2025_hCsirdU.pdf`, page 11; le validateur a signalé `lexical_overlap_repaired`. Le test E5 utilise une copie temporaire de l'index. Une question sans passage pertinent n'appelle pas le modèle de génération; les réponses non citées, hors sujet, contradictoires ou contenant un nombre non sourcé sont rejetées ou isolées en « À vérifier ».

Le rapport de sinistre utilise la recherche RAG et enregistre les extraits comme preuves de contrat. Sa réponse générée dans l'Assistant reste distincte du rapport déterministe; ni l'une ni l'autre ne confirme la couverture du dossier.

## Limites à expliquer

- La génération exige qu'Ollama soit lancé (ou qu'un fournisseur compatible soit configuré). La présence de son exécutable et des modèles n'implique pas que son serveur soit démarré.
- L'installation du modèle d'embedding ou d'un modèle LLM sur un autre PC est une étape locale contrôlée; le code ne télécharge rien.
- Le seuil est configurable et doit être évalué sur des questions/réponses de référence avant une utilisation métier.
- Les comptes ne partagent pas leurs PDF téléversés. Seul le corpus administré dans `data/raw/insurance_documents/` est partagé.
- Le recouvrement lexical et les citations ne prouvent pas l'implication logique entre réponse et contrat. Vérifier le texte cité et la version contractuelle applicable avant toute conclusion.
- Un essai réel Ollama sur la question de référence de la page 11 a généré une réponse citée et validée. La validation de réponses partielles et non justifiées est couverte par tests; tout résultat de production doit encore être contrôlé par un gestionnaire.
