# Coffee Brewer Assistant

This project is a Streamlit-based coffee assistant that uses a local JSONL knowledge base and OpenAI models.

Vector store
- Note: this project no longer uses FAISS. It now uses a persistent Chroma vector database (directory: `chroma_db/`) for storing embeddings and nearest-neighbour search.
- Embeddings: OpenAI `text-embedding-3-small`.
- Persistent DB directory: `chroma_db/`.

Rebuilding the vectorstore
- To rebuild from scratch, remove or rename the `chroma_db/` directory and restart the app; the app will re-index `DATA/` and recreate the Chroma DB.
- You can also trigger a rebuild from the app using the "Reload DATA/ folder now" button in the sidebar.

---

## 🌟 Features

### 🔎 Retrieval‑Augmented Generation (RAG)
- Loads a curated knowledge base from the `DATA/` folder (`.jsonl` files)
- Embeds documents with **OpenAI text-embedding-3-small**
- Stores vectors using **FAISS**
- Retrieves the top matching chunks for every query

### 🧠 Domain Specialization — Coffee Only
The assistant exclusively answers **coffee‑related questions**:
- Brewing methods (V60, Kalita, Chemex, Aeropress, etc.)
- Grinder & gear questions
- Origins, varieties, terroir, altitude, climate
- Processing (washed, natural, honey, anaerobic...)
- Cupping, sensory analysis, SCA-style language
- Extraction theory, troubleshooting
- Green & roasted coffee defects

If the user asks something unrelated, the assistant gently redirects them back to coffee topics.

### 🧰 Built-in Tools (Function Calling)
Three domain-relevant tools support structured answers:
- `suggest_recipe` — baseline brew suggestions
- `adjust_recipe` — taste‑driven brew modifications
- `grinder_help` — troubleshooting grinder issues

These return structured outputs included directly in the final assistant response.

### 🔠 Multi‑Language Output
You can choose the response language:
- English  
- Latviešu  
- Lietuvių  
- Eesti  
- Deutsch  
- Español  
- Français  


### 🔧 Automatic Knowledge Base Reloading
- Detects changes in `DATA/` folder
- Rebuilds the FAISS vectorstore automatically
- Manual reload button included in the sidebar

### 💬 Conversation Interface (Streamlit)
- Clean chat layout
- Coffee-related onboarding guide
- Shows retrieved sources for each answer
- Real-time token usage & cost tracking

### 📤 Export Conversations
Export your chat as:
- **JSON**
- **CSV**
- **TXT**

### 🛡️ Safety & Hallucination Reduction
- Strict domain guard (coffee-only)  
- Spell-checking with fuzzy matching for common coffee terms  
- RAG-first behavior:  
  - Uses your knowledge base  
  - Avoids making up facts not in context  
  - Admits uncertainty when needed  

---

## 📁 Project Structure

```
project/
│
├── DATA/                        
├── app.py                     
├── requirements.txt           
├── README.md          
└── .venv/         
```

---

## 🚀 Getting Started

### 1. Clone the repository from github
```bash
git clone https://github.com/Kristaps-E/keglit-AE.2.5.git
cd coffee-brewer-assistant
```

### 2. Create and activate a virtual environment
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Add your knowledge base  
Place `.jsonl` files inside:

```
DATA/
```

### 5. Run the app
```bash
streamlit run app.py
```

---

## 🧠 How the System Makes Decisions (Architecture)

```
┌──────────────────────────┐
│     User Input           │
└───────────┬──────────────┘
            │
            ▼
┌──────────────────────────┐
│  Spell Checker (coffee)  │
│  Fuzzy matching (typos)  │
└───────────┬──────────────┘
            │
            ▼
┌──────────────────────────┐
│   Coffee-only Filter     │
│ (blocks unrelated Qs)    │
└───────────┬──────────────┘
            │
            ▼
┌──────────────────────────┐
│  Retrieve Relevant Docs   │
│ (FAISS vectorstore)       │
└───────────┬──────────────┘
            │
            ▼
┌──────────────────────────┐
│   Build Chat Context      │
│ - system prompt           │
│ - user language           │
│ - user profile            │
│ - mode (brew/gear/etc.)   │
│ - RAG snippets            │
└───────────┬──────────────┘
            │
            ▼
┌──────────────────────────┐
│     LLM Decision         │
│  (answer or tool call)   │
└───────────┬──────────────┘
            │
       ┌────┴───────┐
       │            │
       ▼            ▼
┌────────────┐  ┌──────────────────┐
│  Answer     │  │   Tool Function  │
│  Generation │  │  suggest/adjust  │
└──────┬─────┘  └─────────┬────────┘
       │                   │
       ▼                   ▼
   ┌───────────────────────────────┐
   │   Final Response Assembly     │
   │ + tool outputs                │
   │ + RAG sources                 │
   └───────────────────────────────┘
```

---

## 🔧 Requirements

```
streamlit==1.51.0
langchain-openai==1.1.0
langchain-community==0.4.1
langchain-core==1.1.0
faiss-cpu==1.13.0
openai==2.8.1
```

## Future Improvemnts

- Add memory limits for chat - only 20 messages are shown/saved
- Add more languages and improve their output
- Add more data + some books, coffee science articles, my own notes, and some tought process schemas
- Add Chat personality choices - barista, SCA cupper, trainer etc.
- Review the promts with different LLM and imporve them for even less haluc.
- Add a Brew History Log + Analytics Dashboard
- Turn it in a real life product which can be used not only at home, but in coffee shops, roasteries etc.
- Add MCP (Model Context Protocol) Tools to read more data
- Integrate the app with external APIs, making it able to connect to different databases, tools, etc. to solve different tasks
- Add more tools to it as well combine it with different agents

## 📜 License
MIT License
Copyright (c) 2025 Kristaps Eglītis


Enjoy exploring the world of coffee with your personal RAG-powered assistant! ☕✨
