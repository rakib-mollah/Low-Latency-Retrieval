# Local Bangla RAG System Architecture

This document provides a comprehensive overview of how the local Bangla product inquiry chatbot functions, detailing the roles of individual files and the complete lifecycle of a user query.

## 📁 Directory Structure & File Roles

Here is how the different files in your `chatbot3` directory work together:

### 1. The Core Application
*   **`app.py`**: The heart of the system. This file handles the Chainlit web interface, manages conversation memory, maintains the FAISS vector database, and orchestrates the ONNX model to process user queries.
*   **`chainlit.md`**: A configuration file used by Chainlit to define the welcome screen/readme of the web interface.

### 2. Machine Learning Models & Optimization
*   **`fine_tuned_bangla_model/`**: The raw, PyTorch-based Hugging Face model you trained to understand Bangla sentence semantics.
*   **`export_onnx.py`**: A specialized script that converts the heavy PyTorch model into an ultra-fast, CPU-optimized format using the `optimum` library.
*   **`fix_vocab.py`**: A helper script you created to fix a missing `vocab.txt` issue that was preventing the ONNX export from working.
*   **`onnx_bangla_model/`**: The final, optimized output of `export_onnx.py`. This is what `app.py` actually loads to perform lightning-fast text encoding on your CPU without needing an internet connection.

### 3. Data & Knowledge Base
*   **`products_enriched_with_root.csv`**: Your 5,000-item knowledge base. Crucially, it contains the `root` column (the base category of the item) which the bot uses for semantic matching.
*   **`onnx_embeddings_root.npy`**: The "Vector Cache". Converting 5,000 words into dense mathematical vectors takes time. When `app.py` runs, it calculates these vectors once and saves them here. On future startups, it loads this file instantly.

### 4. Analytics
*   **`query_log.json`**: An analytical log that automatically records every user query, the bot's response, the top 10 matched products, the processing speed (latency), and user feedback (thumbs up/down).

---

## 🔄 The Lifecycle of a Query: From Input to Final Outcome

When a user types a message into the chatbot, the following sequence of events occurs entirely locally on your CPU in a matter of milliseconds:

### Phase 1: Intake & Context Rewriting
1.  **User Input:** The user types something like *"আমি একটি ল্যাপটপ চাই"* in the web UI.
2.  **Memory Check:** `app.py` checks its short-term memory (`self.context["last_item_name"]`). 
    *   If the user previously asked about a "ল্যাপটপ" and their new query is *"এটার দাম কত?"* (How much is this?), the system rewrites the query as: `<memory>ল্যাপটপ</memory> <query>এটার দাম কত?</query>`.
    *   If it's a fresh query, it simply wraps it: `<query>আমি একটি ল্যাপটপ চাই</query>`.

### Phase 2: Semantic Encoding
1.  **Tokenization:** The text is sent to the `AutoTokenizer` (loaded from `onnx_bangla_model`), which chops the Bangla sentence into numerical tokens (IDs) that the AI understands.
2.  **ONNX Execution:** These tokens are fed into the optimized ONNX engine. The model mathematically analyzes the structure and semantic meaning of the Bangla text.
3.  **Mean Pooling:** The output is a massive grid of numbers. The `mean_pooling` function compresses this grid into a single, highly dense 1D array (a vector embedding). This vector represents the pure mathematical "meaning" of the user's sentence.

### Phase 3: FAISS Similarity Search
1.  **Vector Comparison:** This newly generated query vector is handed over to **FAISS** (Facebook AI Similarity Search).
2.  **Distance Calculation:** FAISS instantly compares the user's query vector against the 5,000 pre-calculated `root` vectors loaded from `onnx_embeddings_root.npy`. 
3.  **Top K Retrieval:** It calculates the "Inner Product" (cosine similarity) to find vectors pointing in the exact same semantic direction and returns the Top 10 closest matches.

### Phase 4: Formatting the Outcome
1.  **Threshold Check:** `app.py` looks at the #1 best match. If the similarity score is too low (below `0.20`), the bot decides the query was completely unrelated and returns a fallback message ("দুঃখিত, আমি বুঝতে পারছি না...").
2.  **Data Retrieval:** If it's a good match, the bot grabs the `index` of that vector and looks up the corresponding row in `products_enriched_with_root.csv`. 
3.  **Context Update:** It retrieves the full `product_name`, `description`, and `price`. It saves the `product_name` to its short-term memory for the *next* conversation turn.
4.  **Final Delivery:** The bot formats a polite Bangla response, appends a latency badge (e.g., `⚡ 45.2 ms`), sends the final outcome to the user interface, and logs the entire transaction in `query_log.json`.
