# ☕ Coffee Brewer Assistant
*A domain-specialized RAG chatbot for coffee brewing, origins, processing, varieties & gear.*

## 🚀 Overview
Coffee Brewer Assistant is a **coffee-focused AI chatbot** built with:

- **Streamlit UI**
- **LangChain + OpenAI (gpt-4o-mini)**
- **FAISS vector search**
- **JSONL knowledge base**
- **Domain-specific tool calling**
- **Spelling correction for coffee terms**
- **Automatic KB reload**
- **Token usage tracking**
- **Multilingual output**

The assistant answers **coffee-only** topics:
- Brewing (V60, Kalita, Aeropress, batch brew)
- Grinder & gear
- Origins & varieties
- Processing methods
- SCA basics
- Coffee defects
- Extraction theory

---

## ✨ Features

### 🔍 RAG Knowledge Base
- Reads `.jsonl` files from `DATA/`
- Embeds with `text-embedding-3-small`
- FAISS similarity search (`k=6`)
- Auto-reload when files change

### 🔧 Smart Tool Calling
Tools only run when appropriate:
- `suggest_recipe`
- `adjust_recipe`
- `grinder_help`

### ✍️ Coffee Spelling Correction
Recognizes misspellings like *Yirga* → **Yirgacheffe**

### 🌍 Multilingual Output
Sidebar chooses output language:
- **English, Latvian, Lithuanian, Estonian, German, Spanish, French**

User input language does NOT matter.

### 💾 Chat Export
- JSON
- CSV
- TXT

### 💸 Token Tracking
Counts prompt + completion tokens and USD cost.

---

## 📦 Installation

### 1. Create virtual environment
```bash
python -m venv .venv
source .venv/bin/activate   # macOS/Linux
.venv\Scripts\activate    # Windows
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

---

## 📄 requirements.txt
```
streamlit==1.51.0
langchain-openai==1.1.0
langchain-community==0.4.1
langchain-core==1.1.0
faiss-cpu==1.13.0
openai==2.8.1
python-dotenv==1.0.1
```

---

## ▶️ Running the App

```bash
streamlit run app.py
```

Place your `.jsonl` files in:

```
DATA/
   origins.jsonl
   sca_scoring.jsonl
   defects.jsonl
   processing.jsonl
   ...
```

---

## 🧠 Architecture Diagram

```
User Input
   │
   ▼
Language Override (sidebar)
   │
   ▼
Spelling Correction
   │
   ▼
FAISS Retriever (k=6)
   │
   ▼
Prompt Builder:
   - system prompt
   - safety
   - mode
   - profile
   - RAG context
   - language policy
   │
   ▼
GPT-4o-mini
   │
   ├── normal answer
   └── tool call (only if recipe/grinder related)
   │
   ▼
Final Output + Sources + Token cost
```

---

## 🤝 Contributions

Future extensions:
- Advanced indexing (RAPTOR)
- Water chemistry dataset
- Burr comparison dataset
- Advanced analytics dashboard

---

## 📬 Support
If something acts weird, create an issue or ask for debugging help.

Enjoy brewing world‑class coffee! ☕🔥
