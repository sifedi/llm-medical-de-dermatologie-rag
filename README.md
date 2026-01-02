🩺 Dermatology RAG System (FAISS + E5 + Medical LLM)

Un système RAG (Retrieval-Augmented Generation) spécialisé en dermatologie, basé sur des articles scientifiques PubMed Central (PMC) en accès libre.

Le pipeline :

📥 Collecte d’articles dermatologiques (PMC)

✂️ Chunking structuré avec métadonnées fiables

🧠 Embeddings avec intfloat/e5-large-v2

🔎 Recherche sémantique avec FAISS

🤖 Génération de réponses avec un LLM médical

📌 Objectif

Permettre de poser une question médicale en dermatologie et obtenir une réponse fiable, basée sur :

des articles scientifiques récents

des PMCID traçables

un contexte cité

🏗️ Architecture du projet
rag_project/
├── data/
│   ├── derm_chunks.jsonl        # Chunks texte + métadonnées
│   ├── derm_embeddings.npy      # Embeddings float32
│   ├── derm_metadata.json       # Métadonnées alignées FAISS
│   └── derm_faiss.index         # Index FAISS
│
├── scripts/
│   ├── recollect_pmc_derm_strict.py  # Collecte PMC stricte
│   ├── embed_derm_gpu.py             # Embedding GPU
│   ├── build_faiss.py                # Construction index FAISS
│   ├── search_faiss.py               # Recherche sémantique
│   └── rag_llm.py                    # FAISS → LLM → réponse
│
├── requirements.txt
├── README.md
└── .venv/

🧬 Données
Source

PubMed Central (PMC) – Open Access

Articles dermatologiques (2024–2026)

Chunking

Taille : 400–500 tokens

Overlap : 100 tokens

Chaque chunk contient :

{
  "id": "pmc:PMC12743402#chunk3",
  "pmcid": "PMC12743402",
  "title": "...",
  "journal": "...",
  "year": "2025",
  "chunk_index": 3,
  "text": "..."
}


✅ 100 % des chunks ont un PMCID valide

🧠 Modèle d’embedding
Modèle utilisé
intfloat/e5-large-v2

Pourquoi ?

Très performant en retrieval scientifique

Supporte :

query: ...

passage: ...

Meilleur que BioBERT / PubMedBERT pour RAG

GPU

Fonctionne sur GTX 1650 Max-Q (4 GB VRAM)

Batch size recommandé : 8–16

🔎 Recherche vectorielle (FAISS)

Index : IndexFlatIP

Similarité : cosine similarity

Embeddings normalisés

Mapping exact :

FAISS index i → metadata[i] → pmcid

🤖 LLM médical (génération finale)
Recommandation (local, compatible GTX 1650)

👉 Qwen2.5-7B-Instruct (quantisé 4-bit)
ou
👉 Meditron-7B (si VRAM OK)

Alternative (API)

GPT-4 / GPT-4o (meilleure qualité)

Claude / Gemini Medical

🔗 Pipeline RAG final
Question utilisateur
        ↓
Embedding (E5)
        ↓
FAISS (Top-k chunks)
        ↓
Construction du prompt
        ↓
LLM médical
        ↓
Réponse + citations PMC

▶️ Installation
1. Environnement virtuel
python -m venv .venv
.venv\Scripts\activate

2. Dépendances
pip install -r requirements.txt

▶️ Exécution complète
1. Collecte des données
python scripts/recollect_pmc_derm_strict.py

2. Embeddings (GPU)
python scripts/embed_derm_gpu.py

3. Index FAISS
python scripts/build_faiss.py

4. Recherche
python scripts/search_faiss.py

5. RAG final (FAISS → LLM)
python scripts/rag_llm.py

🧪 Exemple de question

Question :

C’est quoi la dermatologie ?

Réponse :

La dermatologie est la spécialité médicale qui étudie la peau, les cheveux, les ongles et les maladies associées, incluant les affections inflammatoires, infectieuses, auto-immunes et tumorales…
(Sources : PMC12697334, PMC12723561)

⚠️ Limitations

Le système ne remplace pas un avis médical

Dépend de la qualité des articles PMC

LLM local = compromis qualité / VRAM

🚀 Améliorations possibles

Re-ranking (Cross-Encoder)

Filtrage dermatologie strict

UI Web (Streamlit)

Fine-tuning LoRA dermatologie

Citations automatiques par phrase

✅ État du projet

✔ Collecte des données
✔ Embeddings GPU
✔ Index FAISS
✔ Recherche fiable
✔ Métadonnées propres
✔ PMCID corrects
✔ Prêt pour usage RAG médical


data : 

🎯 Projet fonctionnel et solide
