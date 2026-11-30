# Guide de démonstration InsurAI

Ce guide décrit le scénario local à présenter au jury. Le compte et le dossier de démonstration sont stockés dans la base SQLite locale; le mot de passe est communiqué séparément et ne figure pas dans Git.

## Préparer le poste

Vérifier que le dépôt contient `backend/.venv`, `frontend/node_modules`, les poids OCR/YOLO et le cache local du modèle E5. Aucun téléchargement ni entraînement n'est nécessaire pour la démonstration sur le poste préparé.

Dans un terminal PowerShell, lancer le backend :

```powershell
Set-Location .\backend
.\.venv\Scripts\python.exe -m uvicorn app.main:app --reload
```

Dans un second terminal :

```powershell
Set-Location .\frontend
npm run dev
```

Vérifier `http://127.0.0.1:8000/api/v1/health`, puis ouvrir `http://localhost:5173`. Ollama doit répondre sur `http://localhost:11434`; le modèle de génération configuré est `llama3.2`. La configuration locale utilise SQLite. Au premier démarrage, Alembic applique les migrations additives.

## Parcours de soutenance (7 à 10 minutes)

1. Se connecter avec les identifiants locaux remis à l'équipe. Montrer le tableau de bord et ouvrir **Sinistres**. Le dossier préparé s'intitule **Collision de démonstration** (référence actuelle `SIN-118065DBA335`).
2. Ouvrir **Documents**. Le PDF `constat-fictif.pdf` est un exemple créé pour InsurAI, pas un formulaire officiel; il contient deux dates contradictoires et un montant marqué fictif.
3. Sur le PDF, cliquer **Extraire le texte** puis ouvrir **Texte extrait**. L'extraction réelle PyMuPDF doit afficher les dates et la référence du dossier. Sur une photo, **Extraire le texte** lance EasyOCR; le résultat peut contenir du bruit.
4. Sur une photo, cliquer **Analyser l'image**. Montrer les bounding boxes, les classes et les scores de confiance. Le bandeau précise que le modèle est expérimental; les sorties ne sont pas des probabilités et ne prennent aucune décision.
5. Ouvrir **Assistant**, cliquer **Indexer les contrats locaux**, attendre le résultat, puis poser : « Selon la page 11 du document CG_AssurAuto_Plus, où sont mentionnées les garanties souscrites ? » Vérifier la réponse, le nom du PDF, la page et l'extrait cités. Si Ollama ou E5 n'est pas disponible, présenter le message explicite et ne pas prétendre qu'une réponse a été générée.
6. Revenir dans **Sinistres** et lancer le rapport avec le bouton d'activité du dossier. Ouvrir **Analyses** : montrer les deux dates et l'incohérence NLP, les documents manquants éventuels, les observations vision, les extraits de contrat et les recommandations.
7. Actualiser le navigateur. Revenir sur **Documents**, **Assistant** et **Analyses** pour montrer que les pièces, analyses, index et rapport sont relus depuis leurs stockages. La décision est toujours `human_review_required`.

## Données de démonstration et confidentialité

- Le dossier, le nom « Nadia Exemple », les dates de dossier et le PDF sont fictifs.
- Les deux photos conservées sous `storage/demo/` sont des copies locales d'images de `data/raw/car_damage/`; les sources n'ont pas été modifiées. Ce sont des illustrations de dataset, pas des photos du personnage fictif. Certaines images sources comportent des filigranes/identifiants : conserver les copies sous `storage/`, ne pas les joindre à un dépôt public et ne pas les présenter comme des pièces d'un assuré réel.
- La base `backend/insurai.db`, les uploads sous `storage/uploads/`, l'index RAG et les poids IA sont exclus de Git. Le compte est local et n'a pas de mécanisme d'envoi d'e-mail.
- Pour retirer le dossier de démonstration après la soutenance, utiliser l'interface pour supprimer le dossier ou restaurer une copie locale de la base. Ne pas supprimer manuellement la base si elle contient d'autres données.

## Technologies et flux présentés

| Étape | Composant | Résultat à montrer | Limite à dire |
|---|---|---|---|
| Authentification et dossier | React/TypeScript, FastAPI, SQLite, SQLAlchemy/Alembic | session, sinistre et pièces appartenant au compte | démonstration locale; la révocation de sessions n'est pas une fonction complète de production |
| PDF et image | PyMuPDF, EasyOCR local | texte extrait et statut de traitement | OCR susceptible d'erreurs; extraction ne vaut pas validation |
| Question contrat | BM25 + `intfloat/multilingual-e5-small` + Ollama `llama3.2` | réponse générée et citation fichier/page/extrait | garde-fou lexical heuristique; vérifier la clause et le contrat applicable |
| Vérification de déclaration | règles NLP explicites | dates, mentions d'événement, montants, références et discordances | règles, pas compréhension générale; aucune causalité/responsabilité déduite |
| Image | Ultralytics YOLO11n Detection, checkpoint expérimental local | classes, boîtes et confiances | mAP@50 documenté 0,127; faible performance, faux positifs/négatifs possibles, pas de décision |
| Rapport | orchestration déterministe de l'API | informations structurées, preuves, anomalies et étapes suivantes sauvegardées | ce n'est pas un agent autonome; validation humaine obligatoire |

## Questions fréquentes du jury

- **L'application décide-t-elle d'indemniser ?** Non; le rapport exige une validation humaine.
- **Que signifie le score YOLO ?** Une confiance de sortie du modèle, pas la probabilité qu'un dommage réel existe.
- **Les citations RAG prouvent-elles la couverture ?** Non; elles montrent l'origine de l'extrait. Il faut vérifier le contrat du dossier, ses conditions particulières et sa version.
- **Pourquoi pas d'entraînement présenté ?** Le baseline existant est expérimental et le contrôle du dataset documente des annotations/doublons restant à arbitrer. Aucun entraînement n'a été lancé pour cette livraison.
