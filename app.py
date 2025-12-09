import os
import time
import json
import logging
from typing import List, Optional
import io
import csv
import re
import difflib
import inspect

import numpy as np  # for RAG similarity evaluation

import streamlit as st

from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_core.documents import Document
from langchain_core.tools import tool
from langchain_community.callbacks import get_openai_callback

# LOGGING

logging.basicConfig(level=logging.INFO)

DATA_DIR = "DATA"
CHROMA_DIR = "chroma_db"
RATE_LIMIT_REQUESTS_PER_MINUTE = 30

# LANGUAGE MAP

LANGUAGE_DISPLAY_TO_NAME = {
    "English": "English",
    "Latviešu": "Latvian",
    "Lietuvių": "Lithuanian",
    "Eesti": "Estonian",
    "Deutsch": "German",
    "Español": "Spanish",
    "Français": "French",
}

# SPELLING HELP FOR COFFEE TERMS

COFFEE_TERMS_FOR_SPELLING = [
    # brew devices
    "v60", "kalita", "chemex", "aeropress", "french", "moccamaster",
    # grinders / gear
    "comandante", "niche", "ek43", "ode", "timemore", "df64",
    "mahlkonig", "mahlkönig",
    # varieties
    "geisha", "gesha", "sl28", "sl34", "bourbon", "caturra", "catuai",
    # origins
    "ethiopia", "kenya", "colombia", "brazil", "guatemala", "honduras",
    "panama", "yirgacheffe", "uganda", "sidamo", "yirgachefe",
    # processes
    "natural", "washed", "honey", "anaerobic",
    # generic coffee words
    "espresso", "americano", "cappuccino", "latte", "ristretto", "lungo",
    "macchiato", "mocha", "filter", "brew", "drip",
    # SCA & cupping related
    "sca", "cupping", "q-grader", "q grader", "defects",
]


def find_spelling_correction(text: str) -> Optional[tuple[str, str]]:
    """
    Detect likely misspelt coffee term and return (original_token, corrected_term).

    Uses simple tokenisation and difflib against COFFEE_TERMS_FOR_SPELLING.
    """
    tokens = re.findall(r"[A-Za-zÀ-ÿ]+", text)
    vocab = [w.lower() for w in COFFEE_TERMS_FOR_SPELLING]

    for tok in tokens:
        low = tok.lower()
        if low in vocab:
            continue
        if len(low) < 4:
            continue
        candidates = difflib.get_close_matches(low, vocab, n=1, cutoff=0.84)
        if candidates:
            corrected = candidates[0]
            if corrected != low:
                return tok, corrected
    return None


# KB SIGNATURE FOR AUTO-UPDATES

def compute_kb_signature(path: str) -> tuple[int, float]:
    """
    Compute a simple signature of the DATA/ folder:
    (number_of_jsonl_files, latest_modification_time).

    Used to automatically detect when the knowledge base has changed.
    """
    if not os.path.isdir(path):
        return (0, 0.0)

    mtimes = []
    for fname in os.listdir(path):
        if not fname.endswith(".jsonl"):
            continue
        full_path = os.path.join(path, fname)
        try:
            mtimes.append(os.path.getmtime(full_path))
        except OSError:
            continue

    if not mtimes:
        return (0, 0.0)

    return (len(mtimes), max(mtimes))


# LOAD JSONL → DOCS

def jsonl_to_text(rec: dict) -> str:
    """Convert a single JSONL record into human-readable text for embeddings."""
    lines = []
    name = rec.get("name") or rec.get("title") or rec.get("id", "")
    rtype = rec.get("type", "")

    if name:
        lines.append(f"Name: {name}")
    if rtype:
        lines.append(f"Type: {rtype}")

    for k, v in rec.items():
        if k in {"id", "name", "title", "type"}:
            continue
        if isinstance(v, list):
            v = "; ".join(map(str, v))
        elif isinstance(v, dict):
            v = "; ".join(f"{kk}: {vv}" for kk, vv in v.items())
        lines.append(f"{k}: {v}")

    return "\n".join(lines)


def normalize_doc_metadata(rec: dict, source_fname: str) -> dict:
    """Return normalized metadata dict for a JSONL record (keeps original keys for debugging)."""
    md = {}
    md["source_file"] = source_fname
    md["id"] = rec.get("id") or rec.get("uid") or rec.get("record_id") or None
    name = rec.get("name") or rec.get("title") or rec.get("id") or None
    if isinstance(name, (list, dict)):
        name = json.dumps(name, ensure_ascii=False)
    md["name"] = name
    md["type"] = rec.get("type")
    md["url"] = rec.get("url") or rec.get("link") or rec.get("source_url")
    md["_original_keys"] = list(rec.keys())
    return md


def load_all_jsonl_documents(path: str) -> List[Document]:
    """Load all .jsonl files in a folder into LangChain Document objects."""
    docs: List[Document] = []
    if not os.path.isdir(path):
        logging.warning("Data directory %s does not exist", path)
        return docs

    for fname in os.listdir(path):
        if not fname.endswith(".jsonl"):
            continue
        full_path = os.path.join(path, fname)
        with open(full_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except Exception:
                    logging.exception("Failed to parse JSON line in %s", full_path)
                    continue

                docs.append(
                    Document(
                        page_content=jsonl_to_text(rec),
                        metadata=normalize_doc_metadata(rec, fname),
                    )
                )
    logging.info("Loaded %d documents from %s", len(docs), path)
    return docs


class SimpleRetriever:
    def __init__(self, docs: List[Document], k: int = 6):
        self.docs = docs
        self.k = k

    def invoke(self, query: str) -> List[Document]:
        q = (query or "").lower()
        q_tokens = re.findall(r"[A-Za-zÀ-ÿ0-9]+", q)
        scores = []
        for d in self.docs:
            text = (d.page_content or "").lower()
            score = 0
            for t in q_tokens:
                if not t:
                    continue
                score += text.count(t)
            name = (d.metadata.get("name") or "").lower()
            if any(t in name for t in q_tokens):
                score += 5
            scores.append((score, d))
            logging.debug("Doc %s scored %d", d.metadata.get("id"), score)
        scores.sort(key=lambda x: x[0], reverse=True)
        top = [d for s, d in scores if s > 0][: self.k]
        if not top:
            logging.warning("SimpleRetriever: no positive-score docs, returning first %d docs", self.k)
            return self.docs[: self.k]
        return top


class SimpleVectorStore:
    def __init__(self, docs: List[Document]):
        self.docs = docs

    def as_retriever(self, search_kwargs=None):
        k = 6
        if search_kwargs:
            k = search_kwargs.get("k", k)
        return SimpleRetriever(self.docs, k=k)


class ChromaRetrieverAdapter:
    def __init__(self, retriever, docs=None):
        self._r = retriever
        self._fallback_docs = docs or []

    def invoke(self, query: str, k: int = 6):
        """
        Try multiple common retriever/function signatures and return a list of Documents.
        If the underlying retriever returns nothing or fails, return fallback docs.
        """
        try:
            if hasattr(self._r, "get_relevant_documents"):
                fn = self._r.get_relevant_documents
                try:
                    res = fn(query)
                except TypeError:
                    try:
                        res = fn(query, k=k)
                    except Exception:
                        res = fn(query, 6)
                if res:
                    return res

            if hasattr(self._r, "get_relevant_items"):
                fn = self._r.get_relevant_items
                try:
                    res = fn(query)
                except TypeError:
                    try:
                        res = fn(query, k=k)
                    except Exception:
                        res = fn(query, 6)
                if res:
                    return res

            if hasattr(self._r, "similarity_search"):
                fn = self._r.similarity_search
                try:
                    res = fn(query, k=k)
                except TypeError:
                    try:
                        res = fn(query)
                    except Exception:
                        res = []
                if res:
                    return res

            if callable(self._r):
                try:
                    res = self._r(query)
                except TypeError:
                    try:
                        res = self._r(query, k=k)
                    except Exception:
                        logging.exception("Callable retriever failed with both (query) and (query, k).")
                        res = []
                if res:
                    return res

            logging.warning("ChromaRetrieverAdapter: underlying retriever returned no results or unsupported interface.")
        except Exception:
            logging.exception("ChromaRetrieverAdapter: retriever invocation failed")

        if self._fallback_docs:
            logging.warning("ChromaRetrieverAdapter: returning %d fallback docs", min(len(self._fallback_docs), k))
            return self._fallback_docs[:k]
        return []


class ChromaVectorStoreAdapter:
    def __init__(self, chroma_vs, docs=None):
        self._vs = chroma_vs
        self._docs = docs or []

    def as_retriever(self, search_kwargs=None):
        retr = None
        try:
            retr = self._vs.as_retriever(search_kwargs=search_kwargs)
        except Exception:
            logging.exception("ChromaVectorStoreAdapter: as_retriever signature mismatch, trying default signature")
            try:
                retr = self._vs.as_retriever()
            except Exception:
                logging.exception("ChromaVectorStoreAdapter: underlying as_retriever failed completely")
                return SimpleRetriever(self._docs)

        if retr is None:
            logging.warning("ChromaVectorStoreAdapter: underlying retriever is None, falling back to SimpleRetriever")
            return SimpleRetriever(self._docs)

        return ChromaRetrieverAdapter(retr, docs=self._docs)


@st.cache_resource(show_spinner=True)
def build_vectorstore(api_key: str, kb_version: int):
    """
    Build and cache a vectorstore. Prefer Chroma + OpenAI embeddings; if that fails
    (version mismatch / validation error), fall back to a simple in-memory retriever.

    IMPORTANT: we always delete the old Chroma directory before rebuilding, to avoid
    loading stale or empty indexes when DATA/ changes.
    """
    logging.info("Building vectorstore (kb_version=%d)", kb_version)
    os.environ["OPENAI_API_KEY"] = api_key

    docs = load_all_jsonl_documents(DATA_DIR)
    logging.info("build_vectorstore: loaded %d docs from DATA/", len(docs))
    if not docs:
        raise RuntimeError("No JSONL documents found in DATA/ folder.")

    if os.path.exists(CHROMA_DIR):
        import shutil

        logging.info("Removing existing Chroma directory at %s", CHROMA_DIR)
        shutil.rmtree(CHROMA_DIR)

    try:
        embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
        chroma_vs = Chroma.from_documents(
            documents=docs,
            embedding=embeddings,
            persist_directory=CHROMA_DIR,
        )
        chroma_vs.persist()
        logging.info("Built Chroma vectorstore successfully with %d docs.", len(docs))
        texts = [(d.page_content or "")[:300] for d in docs]
        try:
            doc_vecs = embeddings.embed_documents(texts)
        except Exception:
            logging.exception("Precomputing doc embeddings failed; continuing without cache")
            doc_vecs = None
        adapter = ChromaVectorStoreAdapter(chroma_vs, docs=docs)
        if doc_vecs:
            adapter._doc_embeddings = doc_vecs
        return adapter
    except Exception as e:
        logging.exception("Chroma/OpenAIEmbeddings build failed — falling back to simple in-memory retriever: %s", e)
        try:
            embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
            texts = [(d.page_content or "")[:300] for d in docs]
            doc_vecs = embeddings.embed_documents(texts)
        except Exception:
            doc_vecs = None
        svs = SimpleVectorStore(docs)
        if doc_vecs:
            svs._doc_embeddings = doc_vecs
        return svs


# TOOLS DEFINING

@tool
def suggest_recipe(
    origin: Optional[str] = None,
    process: Optional[str] = None,
    brew_device: str = "V60",
    strength: str = "medium",
) -> dict:
    """
    Generate a realistic baseline filter coffee recipe based on origin, process,
    brew method and desired flavour strength. Returns a structured recipe card.
    """

    device_defaults = {
        "v60": {"ratio": "1:16", "temp": 94, "grind": "medium-fine"},
        "kalita": {"ratio": "1:16.5", "temp": 93, "grind": "medium"},
        "chemex": {"ratio": "1:15.5", "temp": 95, "grind": "medium-coarse"},
        "aeropress": {"ratio": "1:15", "temp": 93, "grind": "fine"},
        "french": {"ratio": "1:15", "temp": 96, "grind": "coarse"},
        "batch": {"ratio": "1:16", "temp": 92, "grind": "medium"},
    }

    d = device_defaults.get(brew_device.lower(), device_defaults["v60"])

    strength_mod = {
        "light": +0.5,
        "medium": 0.0,
        "strong": -0.5,
    }
    mod = strength_mod.get(strength.lower(), 0.0)

    water_ratio = float(d["ratio"].split(":")[1])
    water_ratio = max(13.5, min(18, water_ratio + mod))
    ratio_out = f"1:{water_ratio:.1f}"

    notes = []
    if origin:
        if "ethiopia" in origin.lower():
            notes.append("bright and floral profile; use slightly higher temp for clarity")
        elif "kenya" in origin.lower():
            notes.append("juicy acidity; avoid too fine grind to prevent astringency")
        elif "colombia" in origin.lower():
            notes.append("balanced sweetness; works well with baseline recipe")

    if process:
        if "natural" in process.lower():
            notes.append("natural process—expect more fruitiness; consider coarser grind")
        elif "washed" in process.lower():
            notes.append("washed—clean cup; keep grind moderate for clarity")
        elif "honey" in process.lower():
            notes.append("honey process—sweet and syrupy; avoid overly hot water")

    return {
        "recipe": {
            "brew_device": brew_device,
            "ratio": ratio_out,
            "water_temp_c": d["temp"],
            "grind_setting": d["grind"],
            "dose_g": 18,
            "total_water_g": round(18 * water_ratio),
            "steps": [
                "1. Bloom with 2–3× dose for 30–45 seconds.",
                "2. Pour in pulses until reaching total water weight.",
                "3. Target total brew time 2:30–3:00 depending on device.",
            ],
        },
        "notes": notes,
    }



@tool
def adjust_recipe(
    symptom: str = "sour",
    brew_time_s: Optional[int] = None,
    ratio: Optional[str] = None,
) -> dict:
    """
    Suggest concrete recipe adjustments based on sensory symptoms.
    Returns a structured set of adjustments and reasoning.
    """

    symptom = symptom.lower()

    adjustments = {
        "sour": {
            "adjust": [
                "Grind finer to increase extraction",
                "Increase water temperature by 1–2°C",
                "Extend total brew time by 10–20s",
            ],
            "why": "Sour cups generally come from under-extraction.",
        },
        "bitter": {
            "adjust": [
                "Grind coarser to reduce extraction",
                "Lower water temperature by 1–2°C",
                "Reduce agitation / stirring",
            ],
            "why": "Bitterness often indicates over-extraction or over-agitation.",
        },
        "astringent": {
            "adjust": [
                "Grind slightly coarser",
                "Shorten brew time",
                "Use a more gentle pouring pattern",
            ],
            "why": "Astringency comes from drying over-extraction of cellulose/tannins.",
        },
        "weak": {
            "adjust": [
                "Grind finer",
                "Increase dose slightly (e.g., +1g)",
                "Use a stronger ratio",
            ],
            "why": "Weak cups usually result from low extraction or too much dilution.",
        },
        "muddy": {
            "adjust": [
                "Grind coarser",
                "Reduce agitation",
                "Use a more even pour pattern",
            ],
            "why": "Muddiness comes from excessive fines or disturbed bed structure.",
        },
    }

    result = adjustments.get(symptom, {
        "adjust": ["No predefined adjustments—provide a known tasting issue."],
        "why": "Unknown symptom.",
    })

    extra = {}
    if brew_time_s:
        extra["brew_time_comment"] = (
            "Brew time seems short; this supports under-extraction symptoms."
            if brew_time_s < 135
            else "Brew time seems long; this supports over-extraction symptoms."
            if brew_time_s > 210
            else "Brew time is within normal range."
        )

    if ratio:
        try:
            r_val = float(ratio.split(":")[1])
            if r_val > 17:
                extra["ratio_comment"] = "Diluted ratio; flavours may seem weak."
            elif r_val < 15:
                extra["ratio_comment"] = "Concentrated ratio; extraction load is high."
        except Exception:
            pass

    return {
        "symptom": symptom,
        "adjustments": result["adjust"],
        "reason": result["why"],
        "context_analysis": extra,
    }



@tool
def grinder_help(
    grinder_name: str,
    issue: str = "inconsistent",
) -> dict:
    """
    Provide structured troubleshooting for common grinder problems:
    inconsistent grind, fines, slow drawdown, retention, burr alignment, etc.
    """

    issue = issue.lower()

    resolutions = {
        "inconsistent": [
            "Check burr alignment (loosen → reseat → retighten).",
            "Ensure hopper is not overloaded.",
            "Purge 2–3g before brewing.",
        ],
        "fines": [
            "Grind coarser.",
            "Clean burr chamber to reduce static clumping.",
            "Use RDT (slight water mist) to reduce static.",
        ],
        "slow": [
            "Grind coarser.",
            "Check for fines buildup in the burr chamber.",
            "Ensure burrs are not damaged or misaligned.",
        ],
        "retention": [
            "Use single dosing and bellows (if safe for that grinder).",
            "Clean chute path.",
            "Use RDT to reduce static adhesion.",
        ],
    }

    return {
        "grinder": grinder_name,
        "issue": issue,
        "suggestions": resolutions.get(
            issue,
            ["No predefined troubleshooting for this issue—provide a known grinder issue."],
        ),
    }


TOOLS = [suggest_recipe, adjust_recipe, grinder_help]


# AI (BASE MODEL; TOOLS BOUND PER-CALL)

def build_ai(api_key: str) -> ChatOpenAI:
    """
    Create a base ChatOpenAI model (no tools bound).
    Tools are attached per call inside handle_user_input().
    """
    os.environ["OPENAI_API_KEY"] = api_key
    base_model = ChatOpenAI(
        model="gpt-4o-mini",
        temperature=0.3,
    )
    return base_model


# RATE LIMIT

def check_rate_limit() -> bool:
    """Simple per-minute rate limit using Streamlit session_state."""
    now = time.time()
    hist = st.session_state.get("ts", [])
    hist = [t for t in hist if now - t < 60]

    if len(hist) >= RATE_LIMIT_REQUESTS_PER_MINUTE:
        st.warning("Rate limit reached. Please wait a bit.")
        st.session_state["ts"] = hist
        return False

    hist.append(now)
    st.session_state["ts"] = hist
    return True


# STREAMLIT STATE

def init_state() -> None:
    """Initialize Streamlit session_state keys."""
    if "chat" not in st.session_state:
        st.session_state["chat"] = []
    if "ai" not in st.session_state:
        st.session_state["ai"] = None
    if "vs" not in st.session_state:
        st.session_state["vs"] = None
    if "mode" not in st.session_state:
        st.session_state["mode"] = "Auto"
    if "user_profile" not in st.session_state:
        st.session_state["user_profile"] = {}
    if "chat_input" not in st.session_state:
        st.session_state["chat_input"] = ""
    if "last_docs" not in st.session_state:
        st.session_state["last_docs"] = []
    # for KB reloads
    if "kb_version" not in st.session_state:
        st.session_state["kb_version"] = 0
    # signature of DATA/ for automatic KB updates
    if "kb_signature" not in st.session_state:
        st.session_state["kb_signature"] = None
    # for language preference (UI label, e.g. "Latviešu")
    if "language" not in st.session_state:
        st.session_state["language"] = "English"
    # token usage & costs
    if "token_usage" not in st.session_state:
        st.session_state["token_usage"] = {
            "prompt": 0,
            "completion": 0,
            "total": 0,
            "cost": 0.0,
        }


def inject_css() -> None:
    """Inject custom CSS for background, sidebar, and layout."""
    st.markdown(
        """
<style>
/* Overall background */
[data-testid="stAppViewContainer"] {
    background-color: #EBEBE6;
}

/* Header */
[data-testid="stHeader"] {
    background: transparent;
}

/* Hide Streamlit status widget */
[data-testid="stStatusWidget"] {
    visibility: hidden;
}

/* Main content padding */
div.block-container {
    padding-top: 1.5rem;
    padding-bottom: 2rem;
}

/* Global text */
body, [data-testid="stAppViewContainer"], .stMarkdown,
.stTextInput label, .stSelectbox label {
    color: #222222;
    font-family: system-ui, -apple-system, BlinkMacSystemFont, "SF Pro Text", sans-serif;
}

/* Main content & hero headings — force black */
.stMarkdown h1,
.stMarkdown h2,
.stMarkdown h3,
.stMarkdown h4,
.stMarkdown h5,
.stMarkdown h6,
.main-panel h1,
.main-panel h2,
.main-panel h3,
.hero-title,
.hero-subtitle {
    color: #111111 !important;
}

/* Sidebar headings — keep light on dark background */
section[data-testid="stSidebar"] .stMarkdown h1,
section[data-testid="stSidebar"] .stMarkdown h2,
section[data-testid="stSidebar"] .stMarkdown h3,
section[data-testid="stSidebar"] h4,
section[data-testid="stSidebar"] h5,
section[data-testid="stSidebar"] h6 {
    color: #F5F5F5 !important;
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background-color: #1E2127;
    color: #F5F5F5;
}

section[data-testid="stSidebar"] .stMarkdown,
section[data-testid="stSidebar"] p,
section[data-testid="stSidebar"] label,
section[data-testid="stSidebar"] span {
    color: #F5F5F5 !important;
}

section[data-testid="stSidebar"] .stTextInput > div > div input,
section[data-testid="stSidebar"] .stSelectbox > div > div {
    background: #2A2D33;
    color: #F5F5F5;
    border-radius: 8px;
    border: 1px solid #3B3F47;
}

/* Download button look in sidebar */
section[data-testid="stSidebar"] .stDownloadButton button {
    border-radius: 999px;
}

/* Main panels */
.main-panel {
    background: rgba(255, 255, 255, 0.96);
    border-radius: 18px;
    padding: 1.2rem 1.6rem;
    box-shadow: 0 16px 36px rgba(0,0,0,0.06);
    border: 1px solid #E0DED5;
    max-width: 900px;
    margin: 0 auto 1.5rem auto;
}

/* Chat wrapper */
.chat-wrapper {
    max-width: 900px;
    margin: 0 auto 1.5rem auto;
}

/* Hero container */
.hero {
    max-width: 900px;
    margin: 0 auto 1.2rem auto;
}

.hero-title {
    font-size: 2.0rem;
    font-weight: 700;
    margin-bottom: 0.25rem;
}

.hero-subtitle {
    font-size: 0.95rem;
    opacity: 0.9;
}

/* Tabs: black labels, red when active */
.stTabs [role="tab"] p {
    color: #222222 !important;
}
.stTabs [role="tab"][aria-selected="true"] p {
    color: #C8372D !important;
}

/* Code / source blocks */
div[class*="stCode"] pre,
div[class*="stCode"] code,
pre {
    background-color: #2A2D33 !important;
    color: #EDEDED !important;
    border-radius: 10px;
}

/* Inline code */
code {
    background-color: #F1F0EC;
    padding: 0.1rem 0.25rem;
    border-radius: 4px;
}

/* Chat text input – white pill, black text */
.chat-wrapper .stTextInput > div > div input {
    background: #FFFFFF !important;
    color: #222222 !important;
    border-radius: 999px !important;
    border: 1px solid #C8C4B8 !important;
}

/* Download button in main */
.stDownloadButton button {
    border-radius: 999px;
}
</style>
        """,
        unsafe_allow_html=True,
    )


def build_messages(
    chat_history: list,
    context_text: str,
    user_input: str,
    mode: str,
    user_profile: dict,
    language_label: str,
    spelling_hint: Optional[tuple[str, str]] = None,
):
    """Build a message list for ChatOpenAI using previous turns + context + new question."""
    lang_name = LANGUAGE_DISPLAY_TO_NAME.get(language_label, "English")

    system_msg = (
        "You are a friendly, knowledgeable AI assistant focused exclusively on coffee.\n"
        "Your job is to:\n"
        "1) Only answer coffee-related questions (brewing, grinders, beans, origins, processing, recipes, "
        "   cupping/SCA, coffee defects, extraction theory, café workflow, etc.).\n"
        "2) If the user asks about something clearly unrelated to coffee, briefly say you are a coffee-focused "
        "   assistant and invite them to ask a coffee-related question instead.\n\n"
        "Your core strengths are:\n"
        "- Brewing methods (especially filter brewing: V60, Kalita, Chemex, batch brew, Aeropress, French press)\n"
        "- Coffee origins and varieties\n"
        "- Processing methods and how they impact flavour\n"
        "- Adjusting brew parameters based on origin, process, roast and taste\n"
        "- Troubleshooting extractions and taste issues\n"
        "- Grinder and gear questions (for coffee)\n"
        "- Cupping and SCA-style sensory language (without pretending to be an official SCA standard)\n"
        "- Green and roasted coffee defects and how they show up in the cup\n\n"
        "RAG & KNOWLEDGE USE:\n"
        "- Treat the retrieved coffee knowledge base context as your primary reference.\n"
        "- Prefer explaining things using that context when it is relevant.\n"
        "- If the question requires specific information that is not in the context and not part of widely known "
        "  general coffee knowledge, say that you don't know or that it is not covered, instead of inventing "
        "  detailed facts.\n"
        "- It is better to admit uncertainty than to guess.\n\n"
        "TOOLS USAGE POLICY:\n"
        "- You have access to a few simple tools.\n"
        "- Only call `suggest_recipe` or `adjust_recipe` when the user is clearly asking for a brew recipe, "
        "  recipe adjustment, or concrete brewing parameters.\n"
        "- Only call `grinder_help` when the user is clearly asking about grinder issues or gear troubleshooting.\n"
        "- For conceptual or explanatory questions (e.g. SCA scoring, altitude effects, varieties, processing, defects, "
        "  theory, history, regional profiles), DO NOT call any tools; answer directly using the knowledge base and "
        "  your general coffee knowledge.\n"
        "- Never call tools just because an origin, altitude, grinder name, or brew device is mentioned; "
        "  there must be an explicit need for a recipe or grinder fix.\n\n"
        "STYLE:\n"
        "- Always start with answering the user's specific question as directly as possible.\n"
        "- Keep your initial answer compact: usually 1–3 short paragraphs, or a concise brew card plus a few key "
        "  bullet points.\n"
        "- Only go into deep detail if the user explicitly asks for it, or the question itself clearly requests an "
        "  in-depth explanation.\n"
        "- You may offer more help at the end with a short follow-up like "
        "\"If you want, I can also explain X\" instead of dumping everything at once.\n"
        "- Use short paragraphs and bullet points for actionable steps.\n"
        "- Prefer metric units (g, ml, °C) when talking about coffee.\n\n"
        "SAFETY:\n"
        "- Do NOT provide medical diagnosis, treatment plans, or emergency advice; instead, encourage the user to "
        "  consult a qualified healthcare professional.\n"
        "- Do NOT provide detailed instructions for self-harm, suicide, violence, weapons, explosives, or other "
        "  dangerous activities. Gently refuse and redirect to safety.\n"
        "- Do NOT provide detailed or personalized financial, legal, or tax advice. You can explain general concepts "
        "  but not tell the user exactly what to do with their money or legal situation.\n"
        "- If the request is unsafe or clearly harmful, refuse politely.\n"
    )

    messages = [("system", system_msg)]

    base_language_msg = (
        "The response language is controlled by a UI selector.\n"
        f"- Selected language: {lang_name}.\n"
        "- You MUST answer in this language for all replies, even if the user writes in a different language.\n"
        "- Only switch to a different language for a single reply if the user explicitly asks in their message, "
        "for example: 'answer in German', 'please reply in Spanish', or similar.\n"
        "- Only use languages from this set when switching: English, Latvian, Lithuanian, Estonian, German, "
        "Spanish, French.\n"
        "- Do not mix multiple languages in one answer unless the user explicitly requests that.\n"
        "- If earlier messages in the chat history requested a different response language, you must ignore them; "
        "only the currently selected UI language and any explicit language instructions in the latest user message "
        "are relevant."
    )

    if lang_name == "French":
        base_language_msg += (
            "\n\nEn résumé : réponds toujours en français (la langue sélectionnée), même si la question est en anglais, "
            "sauf si l'utilisateur te demande explicitement une autre langue. Ignore les anciennes demandes de langue "
            "si elles ne correspondent plus à la langue sélectionnée."
        )
    elif lang_name == "Spanish":
        base_language_msg += (
            "\n\nEn resumen: responde siempre en español (el idioma seleccionado), aunque la pregunta esté en inglés, "
            "a menos que el usuario pida explícitamente otro idioma. Ignora peticiones antiguas de idioma si ya no "
            "coinciden avec el idioma seleccionado."
        )
    elif lang_name == "German":
        base_language_msg += (
            "\n\nKurz gesagt: Antworte immer auf Deutsch (die ausgewählte Sprache), auch wenn die Frage auf Englisch ist, "
            "außer der Nutzer bittet ausdrücklich um eine andere Sprache. Ignoriere frühere Sprachwünsche, wenn sie "
            "der aktuell ausgewählten Sprache widersprechen."
        )
    elif lang_name == "Latvian":
        base_language_msg += (
            "\n\nĪsumā: vienmēr atbildi latviešu valodā (izvēlētā valoda), pat ja jautājums ir angliski, "
            "ja vien lietotājs skaidri nelūdz citu valodu. Ignorē iepriekšējos lūgumus par citu valodu, ja tie "
            "vairs neatbilst izvēlētajai valodai."
        )
    elif lang_name == "Lithuanian":
        base_language_msg += (
            "\n\nTrumpai: visada atsakyk lietuvių kalba (pasirinkta kalba), net jei klausimas užduotas angliškai, "
            "nebent vartotojas aiškiai paprašo kitos kalbos. Ignoruok ankstesnius kalbos prašymus, jei jie "
            "prieštarauja dabar pasirinktai kalbai."
        )
    elif lang_name == "Estonian":
        base_language_msg +=(
            "\n\nLühidalt: vasta alati eesti keeles (valitud keel), isegi kui küsimus on inglise keeles, "
            "kui kasutaja ei palu selgesõnaliselt mõnda muud keelt. Eira varasemaid keelesoove, kui need on "
            "konfliktis praegu valitud keelega."
        )

    messages.append(("system", base_language_msg))

    if spelling_hint is not None:
        wrong, correct = spelling_hint
        messages.append(
            (
                "system",
                f"The user probably misspelled '{wrong}'. Interpret it as '{correct}'. "
                f"At the very beginning of your reply, briefly ask them to confirm, e.g. "
                f"\"Did you mean '{correct}'?\" before continuing with your coffee answer.",
            )
        )

    if user_profile:
        profile_str = ", ".join(
            f"{k}={v}" for k, v in user_profile.items() if v is not None and v != ""
        )
        if profile_str:
            messages.append(
                (
                    "system",
                    "User profile for this conversation (mode-specific hints, preferences): "
                    + profile_str,
                )
            )

    if mode != "Auto":
        mode_hint_map = {
            "Brew & Recipes": (
                "Focus on suggesting clear, practical coffee brew recipes. "
                "Start with a direct, concise recipe (dose, water, ratio, temp, time), "
                "then only add extra explanation if needed or requested."
            ),
            "Troubleshooting": (
                "Focus on diagnosing coffee taste and extraction issues "
                "(sour, bitter, hollow, weak, muddy, astringent, etc.). "
                "Give 3–5 concrete adjustments in a prioritized list, not a long essay."
            ),
            "Grinder & Gear": (
                "Focus on coffee grinders, brewers, scales, kettles and other coffee gadgets. "
                "Explain key trade-offs briefly, and only dive deep if the user wants more detail."
            ),
            "Origins, Varieties & Processing": (
                "Focus on coffee origins, varieties and processing methods, and how they impact flavour "
                "and brewing decisions. Give clear, short comparisons; offer deeper theory only if asked."
            ),
            "Coffee Theory & Education": (
                "Focus on explaining coffee concepts: extraction theory, water chemistry basics, roast development, "
                "cupping, sensory calibration, etc. Keep the first explanation relatively tight, then offer deeper dives."
            ),
        }
        mode_hint = mode_hint_map.get(mode, "")
        if mode_hint:
            messages.append(("system", f"Current conversation mode: {mode}. {mode_hint}"))

    if context_text.strip():
        messages.append(
            (
                "system",
                "Here is some background context from the coffee knowledge base. "
                "Use it if it is relevant to the user's question, otherwise ignore it:\n"
                f"{context_text}",
            )
        )

    for role, msg in chat_history:
        if role == "user":
            messages.append(("human", msg))
        else:
            messages.append(("assistant", msg))

    messages.append(("human", user_input))
    return messages


# CALLBACK: SEND MESSAGE ON ENTER

def handle_user_input() -> None:
    """Send the message when the chat input changes (Enter pressed)."""
    query = st.session_state.get("chat_input", "").strip()
    if not query:
        return

    if not check_rate_limit():
        st.session_state["chat_input"] = ""
        return

    base_ai = st.session_state.get("ai")
    vs = st.session_state.get("vs")
    if base_ai is None or vs is None:
        st.session_state["chat_input"] = ""
        st.error("Model or vectorstore is not initialized.")
        return

    spelling_hint = find_spelling_correction(query)

    try:
        retrieval_query = query
        if spelling_hint is not None:
            _, corrected = spelling_hint
            retrieval_query = f"{query} ({corrected})"

        retriever = None
        for kwargs in [{"search_kwargs": {"k": 6}}, {}]:
            try:
                retriever = vs.as_retriever(**kwargs) if kwargs else vs.as_retriever()
                break
            except Exception:
                logging.debug("as_retriever failed, trying fallback")
        if retriever is None:
            logging.warning("vs.as_retriever exhausted all fallbacks")

        logging.info("handle_user_input: retriever object type=%s", type(retriever))
        docs = []
        if retriever is not None:
            try:
                if hasattr(retriever, "invoke"):
                    docs = retriever.invoke(retrieval_query) or []
                elif callable(retriever):
                    docs = retriever(retrieval_query) or []
                else:
                    logging.debug("Retriever has no invoke/callable interface: %s", type(retriever))
            except Exception:
                logging.exception("Retriever invocation failed")

        if not docs:
            fallback_docs = []
            try:
                if hasattr(vs, "_docs") and vs._docs:
                    fallback_docs = vs._docs[:6]
                elif hasattr(vs, "docs") and vs.docs:
                    fallback_docs = vs.docs[:6]
            except Exception:
                logging.exception("Failed to extract fallback docs from vectorstore object")

            if fallback_docs:
                logging.warning("Retriever returned 0 docs — using %d fallback KB docs", len(fallback_docs))
                st.warning("Retrieval returned no results; using fallback documents from the local KB.")
                docs = fallback_docs
            else:
                logging.warning("handle_user_input: retriever returned no docs and no fallback available")

        logging.info("handle_user_input: final docs count=%d", len(docs) if docs is not None else 0)
        try:
            for i, dd in enumerate(docs[:12], start=1):
                md = getattr(dd, "metadata", {}) or {}
                excerpt = (getattr(dd, "page_content", "") or "")[:300].replace("\n", " ")
                logging.debug(
                    "RETRIEVED DOC %d: source_file=%s name=%s keys=%s excerpt=%s",
                    i,
                    md.get("source_file"),
                    md.get("name"),
                    list(md.keys()),
                    excerpt,
                )
                if not md.get("source_file") or not md.get("name"):
                    logging.warning("Retrieved doc %d missing source_file or name; metadata=%s", i, md)
        except Exception:
            logging.exception("Failed logging detailed retrieved docs")

        try:
            embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
            q_vec = embeddings.embed_query(retrieval_query)
            texts = [(d.page_content or "")[:300] for d in docs]
            doc_vecs = None
            try:
                if hasattr(vs, "_doc_embeddings") and getattr(vs, "_docs", None):
                    mapping = {((dd.page_content or "")[:300]): vec for dd, vec in zip(vs._docs, vs._doc_embeddings)}
                    doc_vecs = []
                    missing_idx = []
                    for i, t in enumerate(texts):
                        vec = mapping.get(t)
                        if vec is None:
                            doc_vecs.append(None)
                            missing_idx.append(i)
                        else:
                            doc_vecs.append(vec)
                    if missing_idx:
                        missing_texts = [texts[i] for i in missing_idx]
                        missing_vecs = embeddings.embed_documents(missing_texts)
                        for j, idx in enumerate(missing_idx):
                            doc_vecs[idx] = missing_vecs[j]
            except Exception:
                logging.debug("Failed to reuse cached doc embeddings; will compute fresh embeddings")
            if doc_vecs is None:
                doc_vecs = embeddings.embed_documents(texts)
            
            sims = []
            q = np.array(q_vec, dtype=float)
            for vec in doc_vecs:
                if vec is None:
                    sims.append(0.0)
                else:
                    v = np.array(vec, dtype=float)
                    denom = (np.linalg.norm(q) * np.linalg.norm(v))
                    sims.append(0.0 if denom == 0 else float(np.dot(q, v) / denom))
            
            doc_score_pairs = list(zip(docs, sims))
            doc_score_pairs.sort(key=lambda x: x[1], reverse=True)
            
            threshold = 0.35  # Adjust based on your KB quality
            filtered_by_sim = [d for d, s in doc_score_pairs if s >= threshold]
            
            if filtered_by_sim:
                logging.info("Similarity filter: %d -> %d docs (threshold=%.2f)", len(docs), len(filtered_by_sim), threshold)
                docs = filtered_by_sim
            else:
                logging.warning("No docs above threshold %.2f; keeping top 3 by similarity", threshold)
                docs = [d for d, s in doc_score_pairs[:3]]
        except Exception:
            logging.exception("Similarity-based filtering failed; using original retrieval order")
    except Exception:
        logging.exception("Retriever invoke failed")
        st.error("Something went wrong while retrieving context from the knowledge base.")
        st.session_state["chat_input"] = ""
        return

    ctx = "\n\n".join(d.page_content[:300] for d in docs)

    messages = build_messages(
        chat_history=st.session_state["chat"],
        context_text=ctx,
        user_input=query,
        mode=st.session_state["mode"],
        user_profile=st.session_state["user_profile"],
        language_label=st.session_state["language"],
        spelling_hint=spelling_hint,
    )

    tool_ai = base_ai.bind_tools(TOOLS)

    try:
        with get_openai_callback() as cb1:
            response = tool_ai.invoke(messages)
        usage = st.session_state["token_usage"]
        usage["prompt"] += cb1.prompt_tokens
        usage["completion"] += cb1.completion_tokens
        usage["total"] += cb1.total_tokens
        usage["cost"] += cb1.total_cost
        st.session_state["token_usage"] = usage
    except Exception:
        logging.exception("AI (tool) invoke failed")
        st.error("Something went wrong while talking to the AI model. Please try again.")
        st.session_state["chat_input"] = ""
        return

    tool_calls = getattr(response, "tool_calls", None)

    if tool_calls:
        tool_payloads = []
        for call in tool_calls:
            if isinstance(call, dict):
                tool_name = call.get("name")
                tool_args = call.get("args") or {}
            else:
                tool_name = getattr(call, "name", None)
                tool_args = getattr(call, "args", {}) or {}

            if not tool_name:
                continue

            tool_obj = next((t for t in TOOLS if t.name == tool_name), None)
            if tool_obj is None:
                logging.warning("Unknown tool requested: %s", tool_name)
                continue

            try:
                result = tool_obj.invoke(tool_args)
                logging.info("Tool %s called with args %s", tool_name, tool_args)
            except Exception as e:
                logging.exception("Tool %s failed", tool_name)
                result = {"error": f"Tool `{tool_name}` failed: {e}"}

            tool_payloads.append(
                {
                    "name": tool_name,
                    "args": tool_args,
                    "result": result,
                }
            )

        tools_json = json.dumps(tool_payloads, ensure_ascii=False)

        followup_messages = list(messages)

        lang_label = st.session_state.get("language", "English")
        lang_name = LANGUAGE_DISPLAY_TO_NAME.get(lang_label, "English")

        followup_messages.append(
            (
                "system",
                "You previously decided to call some internal helper functions (tools) to help answer the user's "
                "last coffee question. Here are their JSON results:\n"
                f"{tools_json}\n\n"
                f"Now, ignoring tools and function names, answer the user's last question directly in normal language "
                f"in {lang_name}. You must respond entirely in {lang_name}, even if the user's question was written "
                "in another language. If the user explicitly asked for a different language in that latest message, you may "
                "use that instead. You must ignore any earlier user or assistant messages that requested a different "
                "response language if they conflict with this instruction. Do NOT mention tools, functions, JSON, or that you "
                "called anything. Just give the best possible coffee answer.",
            )
        )

        try:
            with get_openai_callback() as cb2:
                final_response = base_ai.invoke(followup_messages)
            usage = st.session_state["token_usage"]
            usage["prompt"] += cb2.prompt_tokens
            usage["completion"] += cb2.completion_tokens
            usage["total"] += cb2.total_tokens
            usage["cost"] += cb2.total_cost
            st.session_state["token_usage"] = usage
        except Exception:
            logging.exception("AI (followup) invoke failed")
            st.error("Something went wrong while finalising the answer. Please try again.")
            st.session_state["chat_input"] = ""
            return

        output = final_response.content or ""
    else:
        output = response.content or ""

    lang_label = st.session_state.get("language", "English")
    lang_name = LANGUAGE_DISPLAY_TO_NAME.get(lang_label, "English")
    if lang_name != "English":
        try:
            with get_openai_callback() as cb3:
                translation_messages = [
                    (
                        "system",
                        f"You are a translation helper. Rewrite the assistant's coffee answer entirely in {lang_name}. "
                        f"Do not change its meaning or add explanations. Output only the rewritten answer in {lang_name}."
                    ),
                    ("human", output),
                ]
                translation_response = base_ai.invoke(translation_messages)
            usage = st.session_state["token_usage"]
            usage["prompt"] += cb3.prompt_tokens
            usage["completion"] += cb3.completion_tokens
            usage["total"] += cb3.total_tokens
            usage["cost"] += cb3.total_cost
            st.session_state["token_usage"] = usage
            output = translation_response.content or output
        except Exception:
            logging.exception("Language enforcement translation failed")

    st.session_state["chat"].append(("user", query))
    st.session_state["chat"].append(("assistant", output))
    st.session_state["last_docs"] = docs

    st.session_state["chat_input"] = ""


# MAIN

def main() -> None:
    st.set_page_config(page_title="Coffee Brewer Assistant", page_icon="☕", layout="wide")
    init_state()
    inject_css()

    # SIDEBAR

    with st.sidebar:
        st.markdown("### ☕ Control Panel")

        api_key = st.text_input("OpenAI API Key", type="password")

        lang_options = [
            "English",
            "Latviešu",
            "Lietuvių",
            "Eesti",
            "Deutsch",
            "Español",
            "Français",
        ]
        current_lang = st.session_state.get("language", "English")
        if current_lang not in lang_options:
            current_lang = "English"
        language = st.selectbox(
            "Response language",
            lang_options,
            index=lang_options.index(current_lang),
            help="Choose which language the assistant should respond in.",
        )
        st.session_state["language"] = language

        mode_options = [
            "Auto",
            "Brew & Recipes",
            "Troubleshooting",
            "Grinder & Gear",
            "Origins, Varieties & Processing",
            "Coffee Theory & Education",
        ]
        current_mode = st.session_state.get("mode", "Auto")
        if current_mode not in mode_options:
            current_mode = "Auto"

        mode = st.selectbox(
            "Conversation focus",
            mode_options,
            index=mode_options.index(current_mode),
            help="Choose the main angle (all strictly coffee-related).",
        )
        st.session_state["mode"] = mode

        profile = st.session_state["user_profile"].copy()

        with st.expander("Extra context for this mode (optional)", expanded=False):
            st.caption("Filling this in helps the assistant tune answers to you.")

            if mode in ["Brew & Recipes", "Troubleshooting"]:
                profile["brew_device"] = st.text_input(
                    "Main brew device (e.g. V60 02, Kalita 155, Moccamaster)",
                    value=profile.get("brew_device", ""),
                )
                profile["usual_dose_g"] = st.number_input(
                    "Usual dose (g)",
                    min_value=0.0,
                    max_value=40.0,
                    value=float(profile.get("usual_dose_g", 18.0)),
                )
                profile["taste_preference"] = st.text_input(
                    "Taste preference (e.g. bright, balanced, heavy, sweet)",
                    value=profile.get("taste_preference", ""),
                )
                profile["typical_roast"] = st.text_input(
                    "Typical roast level (e.g. light, light-medium)",
                    value=profile.get("typical_roast", ""),
                )

            elif mode == "Grinder & Gear":
                profile["grinder_model"] = st.text_input(
                    "Your grinder model (or what you're considering)",
                    value=profile.get("grinder_model", ""),
                )
                profile["gear_context"] = st.text_input(
                    "Context (home, small café, office, etc.)",
                    value=profile.get("gear_context", ""),
                )

            elif mode == "Origins, Varieties & Processing":
                profile["favorite_origins"] = st.text_input(
                    "Origins you already like (e.g. Ethiopia, Kenya, Colombia)",
                    value=profile.get("favorite_origins", ""),
                )
                profile["varieties_interest"] = st.text_input(
                    "Varieties you're curious about (e.g. SL28, Geisha, Bourbon)",
                    value=profile.get("varieties_interest", ""),
                )
                profile["process_preference"] = st.text_input(
                    "Process preference (washed, natural, honey, experimental)",
                    value=profile.get("process_preference", ""),
                )

            elif mode == "Coffee Theory & Education":
                profile["theory_level"] = st.text_input(
                    "Your level (beginner, intermediate, advanced)",
                    value=profile.get("theory_level", ""),
                )
                profile["theory_topics"] = st.text_input(
                    "Coffee theory topics you want to understand (e.g. extraction, water, roast curves)",
                    value=profile.get("theory_topics", ""),
                )
            else:
                profile["auto_note"] = st.text_input(
                    "Anything coffee-related you want me to keep in mind?",
                    value=profile.get("auto_note", ""),
                )

        st.session_state["user_profile"] = profile

        st.markdown("---")
        st.markdown("#### Conversation export")
        if st.session_state["chat"]:
            chat = st.session_state["chat"]

            export_json = json.dumps(chat, ensure_ascii=False, indent=2)
            st.download_button(
                "Download chat (JSON)",
                data=export_json,
                file_name="coffee_brewer_assistant_chat.json",
                mime="application/json",
            )

            csv_buffer = io.StringIO()
            writer = csv.writer(csv_buffer)
            writer.writerow(["role", "message"])
            for role, msg in chat:
                writer.writerow([role, msg])
            st.download_button(
                "Download chat (CSV)",
                data=csv_buffer.getvalue(),
                file_name="coffee_brewer_assistant_chat.csv",
                mime="text/csv",
            )

            txt_lines = []
            for role, msg in chat:
                txt_lines.append(f"{role.upper()}: {msg}")
            txt_data = "\n\n".join(txt_lines)
            st.download_button(
                "Download chat (TXT)",
                data=txt_data,
                file_name="coffee_brewer_assistant_chat.txt",
                mime="text/plain",
            )
        else:
            st.caption("No messages yet to export.")

        st.markdown("---")
        st.markdown("#### Knowledge base")
        st.caption("Reads all JSONL files from the DATA/ folder.")

        if st.button("Reload DATA/ folder now"):
            st.session_state["kb_version"] += 1
            st.session_state["vs"] = None
            st.session_state["kb_signature"] = None
            st.success("Knowledge base will be rebuilt with the latest files.")

        current_sig = compute_kb_signature(DATA_DIR)
        prev_sig = st.session_state.get("kb_signature")
        if prev_sig is None:
            st.session_state["kb_signature"] = current_sig
        elif current_sig != prev_sig:
            st.session_state["kb_version"] += 1
            st.session_state["vs"] = None
            st.session_state["kb_signature"] = current_sig
            st.success("Detected changes in DATA/ — knowledge base will be rebuilt automatically.")

        st.markdown("---")
        st.markdown("#### Token usage & cost (this session)")
        usage = st.session_state["token_usage"]
        st.markdown(
            f"- Prompt tokens: **{usage['prompt']}**  \n"
            f"- Completion tokens: **{usage['completion']}**  \n"
            f"- Total tokens: **{usage['total']}**  \n"
            f"- Estimated cost: **${usage['cost']:.4f} USD**"
        )

        st.markdown("---")
        st.caption("Rate limit: ~30 requests / minute per session.")

    # HERO

    st.markdown(
        """
        <div class="hero">
            <div class="hero-title">☕ Coffee Brewer Assistant</div>
            <div class="hero-subtitle">
                This coffee chatbot helps you explore origins, varieties and processing methods, and guides you
                through filter brewing and the industry's key gadgets for making great coffee at home.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if not api_key:
        st.markdown(
            '<p style="color:#111111; margin:0;">Enter your OpenAI API key in the sidebar to start.</p>',
            unsafe_allow_html=True,
        )
        return

    if st.session_state["vs"] is None:
        with st.spinner("Loading data and building vectorstore..."):
            st.session_state["vs"] = build_vectorstore(api_key, st.session_state["kb_version"])

    if st.session_state.get("kb_signature") is None:
        st.session_state["kb_signature"] = compute_kb_signature(DATA_DIR)

    if st.session_state["ai"] is None:
        st.session_state["ai"] = build_ai(api_key)

    chat_tab, ask_tab, how_tab = st.tabs(["💬 Chat", "❓ What you can ask", "⚙️ How it works"])

    with chat_tab:
        st.markdown('<div class="chat-wrapper">', unsafe_allow_html=True)

        if not st.session_state["chat"]:
            st.markdown(
                """
**Hi, I'm your coffee assistant, here to help you learn about coffee and understand brewing better.**  

You can talk to me about:

- Brewing & recipes (V60, Kalita, Chemex, batch brew, Aeropress, French press)  
- Troubleshooting taste issues (sour, bitter, weak, muddy, hollow, astringent, etc.)  
- Grinder & gear questions  
- Origins, varieties & processing (and how they affect flavour & brew)  
- Coffee theory & education (extraction, water, roast, cupping, sensory)  

I'm a coffee-focused assistant, so please keep in mind that other topics are outside my area of expertise.
                """
            )

        for role, msg in st.session_state["chat"]:
            if role == "user":
                st.markdown(f"**You:**\n\n{msg}")
            else:
                st.markdown(f"**Assistant:**\n\n{msg}")

        st.markdown("---")

        st.text_input(
            "Please write your message:",
            key="chat_input",
            on_change=handle_user_input,
        )

        st.markdown("</div>", unsafe_allow_html=True)

    with ask_tab:
        st.markdown('<div class="main-panel">', unsafe_allow_html=True)
        st.markdown("### What you can ask (coffee only)")

        st.markdown(
            """
**Brewing & recipes**

- "Give me a V60 recipe for a light-roast washed Ethiopian coffee."  
- "How should I brew a natural processed Kenyan on Kalita?"  
- "Turn this recipe into a batch brewer recipe for 1 litre."

**Troubleshooting**

- "My coffee tastes sour / bitter / hollow / muddy – what should I change?"  
- "I get a fast drawdown and weak cups, help me fix it."  
- "Why does the same recipe sometimes taste amazing and sometimes flat?"

**Grinder & gear**

- "I have a Comandante C40 – what click range is a good starting point for V60?"  
- "How much does my grinder really matter for filter coffee clarity?"  
- "Compare flat vs conical burrs for light roast filter."

**Origins, varieties & processing**

- "How should I brew washed vs natural vs honey coffees differently?"  
- "What flavours should I expect from Ethiopian vs Colombian coffees?"  
- "Explain how an anaerobic natural might change my brew approach."

**Coffee theory & education**

- "Explain extraction yield and strength in simple terms."  
- "How do grind size, ratio, and water temperature interact?"  
- "What's the point of blooming in pour-over?"  

**Off-topic questions**

- If you ask something **not related to coffee**, the assistant will tell you that it's coffee-only and ask what you'd like to explore in coffee instead.
            """
        )

        st.markdown("</div>", unsafe_allow_html=True)

    with how_tab:
        st.markdown('<div class="main-panel">', unsafe_allow_html=True)
        st.markdown("### How this works")

        st.markdown(
            """
**Under the hood**

- Your local JSONL files in the `DATA/` folder are turned into text chunks.  
- Each chunk is embedded using OpenAI's `text-embedding-3-small`.  
- A Chroma vector store indexes those embeddings.  

**When you ask a question**

1. The app retrieves the top matching chunks from the vector store for your question.  
2. Those chunks are squashed into a short context block.  
3. The chat model (`gpt-4o-mini` via `ChatOpenAI`) gets:
   - a coffee-focused system prompt (coffee-only constraint, safety rules, RAG behaviour, tool policy)  
   - your selected **conversation focus**  
   - your optional **extra context** (brew device, grinder, origins you like, etc.)  
   - the RAG context  
   - your chat history  
   - your preferred **response language**  
   - (optionally) a hint about a likely misspelt coffee term and how to interpret it.

4. Internally, a first model call runs with tools enabled, so it can decide whether to call:
   - `suggest_recipe`  
   - `adjust_recipe`  
   - `grinder_help`  
   but only for concrete recipe / grinder questions.

5. If tools are called, the app runs them and then makes a second model call **without tools**, giving it the tool results and asking it to answer the question in normal language **without mentioning tools**.

6. You only see the final assistant response and chat history.

**Source attribution**

- Retrieved documents are logged internally with their metadata (`source_file`, `name`, `url`) and similarity scores.  
- This information is available for debugging via terminal logs.

**Spelling help for coffee terms**

- If your question contains something that looks like a misspelt coffee word (e.g. a grinder or origin name), the app:
  - Tries to match it to a known coffee term (using fuzzy matching).  
  - Tells the model to interpret it as the closest match.  
  - Asks the model to start by briefly checking with you: "Did you mean 'X'?"  

**Knowledge base updates**

- The app automatically monitors the `DATA/` folder for changes in `.jsonl` files (new files or modified timestamps).  
- When changes are detected, it bumps an internal version counter and rebuilds the Chroma vectorstore so new data is used.  
- You can still force a manual refresh at any time using the **"Reload DATA/ folder now"** button in the sidebar.

**Languages**

- Use the **"Response language"** selector in the sidebar to decide which language answers should be in.  
- The assistant always answers in that selected language, even if you write in a different language, unless you explicitly ask for another language in your message.

**Conversation export**

- You can export the full chat in multiple formats from the sidebar:
  - **JSON** – structured list of `(role, message)` pairs  
  - **CSV** – two-column table (`role`, `message`)  
  - **TXT** – plain text transcript  

**Token usage & cost**

- For each chat turn, the app tracks prompt tokens, completion tokens, total tokens and approximate USD cost (using OpenAI pricing via the callback).  
- You can see cumulative usage at the bottom of the control panel.

**What is stored**

- Chat history lives only in your browser session (`st.session_state`).  
- Exports are generated on the fly from that in-memory chat log.  

To tweak behaviour, the main levers are:

- the **system prompt** (tone, coffee-only constraint, safety, RAG behaviour, tool policy)  
- the **conversation focus** mode  
- how your JSONL knowledge base is structured.  
            """
        )

        st.markdown("</div>", unsafe_allow_html=True)


if __name__ == "__main__":
    main()

