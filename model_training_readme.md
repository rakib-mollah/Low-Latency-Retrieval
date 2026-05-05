# Model Training Pipeline (`model_training.ipynb`)

This Jupyter Notebook contains the complete data engineering and two-stage machine learning pipeline used to train the underlying embedding model for the **Local Bangla RAG** chatbot. It is designed to be executed on a high-performance GPU environment (specifically utilizing an A40 or similar high-VRAM GPU).

---

## 🏗️ Pipeline Overview

The notebook is divided into four main functional blocks:

### 1. Synthetic Conversational Data Generation
To teach the model how humans actually ask for products in Bangla, the notebook programmatically generates a massive dataset of synthetic queries.
*   **Input:** `expanded_products3_with_root.csv`
*   **Output:** `queries_3M_balanced.csv` (contains up to 3 million generated sentences).
*   **Logic:** It uses predefined templates to generate 4 types of conversational queries:
    *   **Type A:** Simple product availability queries (e.g., "আপনাদের কাছে কি ল্যাপটপ স্টকে আছে?").
    *   **Type B:** Context-dependent price inquiries (e.g., `<memory>ল্যাপটপ</memory> <query>এটার দাম কত?</query>`).
    *   **Type C:** "Changed Mind" / Double Product queries (e.g., "ল্যাপটপ কি স্টকে আছে আপনাদের? না থাক দরকার নেই, স্মার্টফোন হবে?").
    *   **Type D:** Explicit price queries with the product name.
*   **XML Tags:** The script introduces explicit memory and query markers (`<memory>...</memory>` and `<query>...</query>`) into the training text.

### 2. Unsupervised Pretraining Dataset Creation
Before teaching the model *how* to match products, it must first understand the vocabulary, typos, and structure of the specific e-commerce domain.
*   **Input:** `expanded_products3_with_root.csv`, `products_enriched_with_root.csv`, and `queries_3M_balanced.csv`.
*   **Output:** `step1_gist_mixed_pretraining.csv` (1 Million pairs).
*   **Logic:** It extracts raw product names, common typos, and conversational snippets, shuffling them into a balanced dataset (75% queries, 25% products). Both the "anchor" and "positive" columns contain the exact same text, perfectly setting up an unsupervised SimCSE training run.

### 3. Step 1: Unsupervised Domain Adaptation (SimCSE)
This phase forces the raw `csebuetnlp/banglabert_generator` model to learn the fundamental structure of your Bangla e-commerce data.
*   **Technique:** SimCSE (Simple Contrastive Learning of Sentence Embeddings).
*   **Loss Function:** `CachedMultipleNegativesRankingLoss`. Because there are no hard labels, the model learns by comparing a sentence against a massive batch of other random sentences (acting as negatives).
*   **Custom Tokenization:** The script actively injects the custom XML tags (`<memory>`, `</memory>`, `<query>`, `</query>`) into the model's tokenizer so they aren't destroyed during processing.
*   **Output:** `domain_adapted_banglabert.zip`

### 4. Step 2: Supervised Fine-Tuning (Taxonomy Clustering)
This is the final phase where the model learns exactly which conversational query maps to which product `root` (category).
*   **Technique:** Supervised Contrastive Learning using GIST (Guided Instruction-based Sentence Training).
*   **Loss Function:** `CachedGISTEmbedLoss`.
*   **The "Guide" Model:** The script utilizes a massive, pre-trained embedding model (`Qwen/Qwen3-Embedding-0.6B`) as a "guide". The guide watches the training batches and mathematically prevents the Bangla model from accidentally penalizing two queries that mean the exact same thing (False Negatives/Collisions).
*   **Data Split:** Trains on 180,000 pairs, validates on 20,000.
*   **Output:** `final_tuned_bangla_model.zip`. This is the final model that is eventually exported to ONNX for CPU inference in `app.py`.

---

## 🚀 Execution Notes for Cloud GPU

1. **VRAM Optimization:** The script uses macro-batching (batch sizes of 1024 to 2048). This is intentional and requires a GPU with significant VRAM (like an A40 48GB). It allows the loss functions to learn from massive pools of negative examples simultaneously.
2. **Memory Leaks:** Between Step 1 and Step 2, a dedicated garbage collection cell (`gc.collect()` and `torch.cuda.empty_cache()`) is executed. **Do not skip this cell**, or Step 2 will immediately crash due to Out of Memory (OOM) errors.
3. **Monkey Patching:** In Step 2, the script applies a custom `safe_preprocess` monkey-patch to the Qwen guide model. This prevents a crash caused by the HuggingFace `Trainer` passing string metadata that PyTorch tensors cannot process.
