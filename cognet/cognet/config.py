"""Configuration: API key handling, model selection, password gate, paths (SECTION 2)."""
import os
import re
import streamlit as st
from langchain_openai import ChatOpenAI


# SECTION 2: API KEY & MODEL CONFIG
API_KEY_FILE = ".api_key"
CACHE_DIR = "./cache/"
os.makedirs(CACHE_DIR, exist_ok=True)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # project root
LOGO_PATH = os.path.join(BASE_DIR, "assets", "CognetAdvisor.png")
if not os.path.exists(LOGO_PATH):
    LOGO_PATH = None

DEFAULT_MODEL = "gpt-6-luna"
FALLBACK_MODEL = "gpt-3.5-turbo"
MODEL_NAME = os.environ.get("OPENAI_MODEL", DEFAULT_MODEL)


def load_api_key():
    try:
        if "OPENAI_API_KEY" in st.secrets:
            return st.secrets["OPENAI_API_KEY"]
    except Exception:
        pass
    key = os.environ.get("OPENAI_API_KEY")
    if key:
        return key
    if os.path.exists(API_KEY_FILE):
        with open(API_KEY_FILE, "r") as f:
            return f.read().strip()
    return None


def save_api_key(key: str):
    with open(API_KEY_FILE, "w") as f:
        f.write(key.strip())


def clear_api_key():
    if os.path.exists(API_KEY_FILE):
        os.remove(API_KEY_FILE)
    if "OPENAI_API_KEY" in os.environ:
        del os.environ["OPENAI_API_KEY"]


def get_model_name():
    try:
        if "OPENAI_MODEL" in st.secrets:
            return st.secrets["OPENAI_MODEL"]
    except Exception:
        pass
    return MODEL_NAME


def build_llm():
    primary = get_model_name()
    try:
        is_reasoning_model = primary.startswith("gpt-6") or primary.startswith("o1") or primary.startswith("o3")
        if is_reasoning_model:
            client = ChatOpenAI(model=primary) 
        else:
            client = ChatOpenAI(model=primary, temperature=0.2)
        client.invoke("ping")
        return client, primary
    except Exception as e:
        try:
            st.warning(
                f"⚠ Model `{primary}` unavailable ({str(e)[:120]}). "
                f"Falling back to `{FALLBACK_MODEL}`. "
                f"Upgrade your API tier or upgrade `openai` / `langchain-openai` "
                f"to enable `{primary}`."
            )
        except Exception:
            pass
        return ChatOpenAI(model=FALLBACK_MODEL, temperature=0.2), FALLBACK_MODEL


def check_password() -> bool:
    try:
        stored = st.secrets["APP_PASSWORD"] if "APP_PASSWORD" in st.secrets else None
    except Exception:
        stored = None
    if not stored:
        stored = os.environ.get("APP_PASSWORD", None)
    if not stored:
        return True

    def enter():
        if st.session_state.get("password", "") == stored:
            st.session_state["password_correct"] = True
            if "password" in st.session_state:
                del st.session_state["password"]
        else:
            st.session_state["password_correct"] = False

    if "password_correct" not in st.session_state:
        st.text_input("🔒 Enter Access Password", type="password",
                      on_change=enter, key="password")
        return False
    elif not st.session_state["password_correct"]:
        st.text_input("🔒 Enter Access Password", type="password",
                      on_change=enter, key="password")
        st.error("😕 Password incorrect")
        return False
    return True


# ---- paths & feature switches added in the restructured project
def _pick_data_path():
    """data/CogNet_Advisory_Data.csv or the flat layout. If both exist, prefer the one that has an is_real column,
    so uploading the tagged file to either place works."""
    cands = [os.path.join(BASE_DIR, "data", "CogNet_Advisory_Data.csv"), os.path.join(BASE_DIR, "CogNet_Advisory_Data.csv")]
    cands = [c for c in cands if os.path.exists(c)] or cands[:1]
    for c in cands:
        try:
            head = open(c, encoding="utf-8", errors="ignore").readline().lower()
            if re.search(r"is[_ ]?real", head):
                return c
        except Exception:
            pass
    return cands[0]


DATA_PATH = _pick_data_path()
ENABLE_GRAPH = os.environ.get("COGNET_GRAPH", "1") == "1"      # build the course knowledge graph (extra LLM calls)
GRAPH_MAX_CHUNKS = int(os.environ.get("COGNET_GRAPH_CHUNKS", "10"))
