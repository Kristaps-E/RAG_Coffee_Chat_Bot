# Coffee Brewer Assistant

This project is a Streamlit-based coffee assistant that uses a local JSONL knowledge base and OpenAI models.

## 🌟 Features

### 🔎 Retrieval‑Augmented Generation (RAG)
- Loads a curated knowledge base from the `DATA/` folder (`.jsonl` files)
- Embeds documents with **OpenAI text-embedding-3-small**
- Stores vectors using **CHROMA_DB**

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
│ (Chroma_db vectorstore)       │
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
openai==2.8.1
langchain==0.1.17
langchain-core==1.1.0
langchain-openai==1.1.0
langchain-community==0.4.1
chromadb>=0.3.27
pyarrow==15.0.2
pandas==2.2.2
numpy==1.26.4
tiktoken==0.7.0

```

## Future Improvemnts

- Shows retrieved sources for each answer and accuracy for the answer
- Add memory limits for chat – only 20 messages are shown/saved
- Add more languages and improve their output
- Add more data + some books, coffee science articles, my own notes, and some thought-process schemas
- Add Chat personality choices – barista, SCA cupper, trainer, etc.
- Review the prompts with different LLMs and improve them for even less hallucination
- Add a Brew History Log + Analytics Dashboard
- Turn it into a real-life product usable not only at home, but also in coffee shops and roasteries
- Add MCP (Model Context Protocol) Tools to read more data
- Integrate the app with external APIs, enabling it to connect to different databases and tools to solve additional tasks
- Add more tools and combine it with agent systems
- Add RAG evaluation metrics – implement quantitative measures such as retrieval accuracy, similarity scores, response relevance, and elapsed time to continuously improve system grounding
- Add source attribution – provide the sources/URLs of retrieved data and display them in the UI alongside the model’s answers

## 📜 License
MIT License
Copyright (c) 2025 Kristaps Eglītis


Enjoy exploring the world of coffee with your personal RAG-powered assistant! ☕✨
