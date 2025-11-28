# Coffee Brewer Assistant ☕  
A domain‑specialized Retrieval‑Augmented Generation (RAG) chatbot designed for coffee lovers, professionals, and enthusiasts.  
This assistant helps you explore origins, varieties, processing methods, recipes, troubleshooting, grinder advice, and sensory topics — all powered by your own knowledge base.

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

⚠️ The assistant *always responds in the chosen language*, regardless of the input language.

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
├── DATA/                        # Your JSONL knowledge base files
├── app.py                       # Main Streamlit application
├── requirements.txt             # Python dependencies
├── README.md                    # This file
└── .venv/                       # (optional) virtual environment
```

---

## 🚀 Getting Started

### 1. Clone the repository from GitHub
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

---

## 🧪 Troubleshooting

### “More than 10k changes” when pushing to Git
You likely committed:
- your **virtual environment**, or
- Streamlit temporary files, or
- large data files.

Fix:
1. Create a `.gitignore`:
```
.venv/
__pycache__/
*/__pycache__/
DATA/*.pdf
DATA/*.tmp
```

2. Reset and re-add clean files:
```bash
git rm -rf --cached .
git add .
```

---

## 📜 License
Add your preferred license here (MIT recommended).

---

## 🙌 Contributions
If you'd like to expand the knowledge base or add features, feel free to open an issue or PR.

---

Enjoy exploring the world of coffee with your personal RAG-powered assistant! ☕✨
