# Services IA et disponibilité

Chaque service retourne une sortie traçable ou une indisponibilité explicite. Aucun service ne remplace une ressource absente par une valeur synthétique.

| Module | Comportement actif | Ressource/limite |
|---|---|---|
| `vision/service.py` | Inférence Ultralytics réelle, classes/score/boîte/masque stockables | `YOLO_MODEL_PATH` + Ultralytics + poids compatibles; aucune prédiction par défaut |
| `ocr/service.py` | Texte intégré des PDF via PyMuPDF; EasyOCR optionnel pour images | Images: EasyOCR et poids locaux; téléchargement désactivé |
| `nlp/service.py` | Règles regex sur dates et indices textuels, détection de discordances | Heuristique explicable, aucune attribution de faute |
| `rag/service.py` | Segmentation page PDF, classement lexical BM25, citation fichier/page/extrait | Pas de modèle d'embedding ni de génération. Lecture dans `INSURANCE_DOCS_DIR` |
| `agent/service.py` | Vérification des pièces minimales, appels NLP/RAG, étapes proposées et rapport humain | Orchestration Python déterministe, pas LangGraph/LLM autonome |

Les PDF contiennent des conditions générales de référence. Ils ne doivent pas être confondus avec le contrat individuel de l'assuré. Une citation retrouvée n'établit ni applicabilité ni couverture.
