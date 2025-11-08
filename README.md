# ⚖️ Legal Nexus: CrPC, IPC, & Indian Constitution RAG Assistant

This is my first RAG app.

**Legal Nexus** is a Retrieval-Augmented Generation (RAG) application that allows users to query the complete text of the Indian Penal Code (IPC), Code of Criminal Procedure (CrPC), and the Indian Constitution (IC). It is powered by LlamaIndex for intelligent retrieval and the ultra-fast Groq API for near-instantaneous, legally-informed answers.

The application is designed for efficient, cost-effective deployment, utilizing a local embedding model to minimize API costs and optimize retrieval speed.

---

## 🚀 Key Features

* **Unified Search:** Query across multiple legal statutes (CrPC, IPC, Constitution) simultaneously.
* **Groq Speed:** Uses the **Llama 3 8B or 70B model via Groq API** for lightning-fast answer generation.
* **Cost-Efficient RAG:** Uses a **local BGE-Small model** for vector embeddings, eliminating external embedding API costs (like OpenAI or Cohere) during runtime.
* **Dynamic Data Loading:** Automatically discovers and indexes any `.csv` files placed in the root directory.
* **Source Transparency:** Clearly displays the exact sections and articles from the source code used to generate the answer.

---

## 🛠️ Technology Stack

| Component | Tool / Model | Purpose |
| :--- | :--- | :--- |
| **Frontend** | `Streamlit` | Interactive Web Interface |
| **RAG Framework** | `LlamaIndex` | Data indexing, retrieval, and orchestration |
| **LLM (Generation)** | `Groq API` (`llama-3.1-8b-262k`) | Generates the final, concise answer |
| **Embedding Model** | `BAAI/bge-small-en-v1.5` | Converts legal text into vectors for search |
| **Data Storage** | `CSV` files, `storage/` directory | Stores original data and the persisted vector index |

---

## ⚙️ Local Setup and Installation

### 1. Prerequisites

* Python (3.10+ recommended)
* A **Groq API Key** (Get one from [Groq Console](https://console.groq.com/keys))

### 2. Project Setup

```bash
# Clone or create your project directory
mkdir legal-nexus
cd legal-nexus

# Create a virtual environment and activate it (Highly Recommended!)
python -m venv venv
.\venv\Scripts\activate  # Windows PowerShell
# source venv/bin/activate # Linux/macOS

# Install dependencies from requirements.txt
pip install -r requirements.txt