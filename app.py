import streamlit as st
import requests
import base64
import os

# Load Gemini API key from Streamlit Secrets
try:
    if "GEMINI_API_KEY" in st.secrets:
        os.environ["GEMINI_API_KEY"] = str(
            st.secrets["GEMINI_API_KEY"]
        ).strip()
except Exception:
    pass

from knowledge_base import clinical_protocols
from mannmitra import GEMINI_MODEL, analyze, generate_reply

# ==========================================
# 1. API KEYS (both optional, read from environment variables)
# ==========================================
DEEPGRAM_API_KEY = os.getenv("DEEPGRAM_API_KEY")

# ==========================================
# 2. UI STYLING
# ==========================================
st.set_page_config(page_title="MindCare - AI Mental Health Companion", page_icon="🌿", layout="wide")

st.markdown("""
<style>
    .stApp {
        background: url("https://images.unsplash.com/photo-1518173946687-a4c88928d999?q=80&w=2070&auto=format&fit=crop") no-repeat center center fixed;
        background-size: cover;
    }
    section[data-testid="stSidebar"] {
        background-color: rgba(255, 255, 255, 0.4) !important;
        backdrop-filter: blur(20px) !important;
        border-right: 1px solid rgba(255, 255, 255, 0.3);
    }
    h1 {
        color: #2c3e50;
        text-shadow: 0px 2px 4px rgba(255,255,255, 0.8);
        background-color: rgba(255,255,255,0.4);
        padding: 10px 20px;
        border-radius: 15px;
        backdrop-filter: blur(5px);
        display: inline-block;
    }
    .stChatMessage {
        background-color: rgba(255, 255, 255, 0.75);
        backdrop-filter: blur(15px);
        border-radius: 20px;
        padding: 15px;
        box-shadow: 0 4px 15px rgba(0,0,0,0.05);
        border: 1px solid rgba(255, 255, 255, 0.4);
        margin-bottom: 15px;
    }
    div[data-testid="stChatMessage"]:nth-child(odd) {
        background: rgba(220, 255, 220, 0.75);
        border-right: 5px solid #4CAF50;
    }
    .stTextInput > div > div > input {
        background-color: rgba(255, 255, 255, 0.8);
        backdrop-filter: blur(10px);
        border-radius: 30px;
        border: 1px solid rgba(255,255,255,0.5);
    }
    .glass-card {
        background: rgba(255, 255, 255, 0.6);
        backdrop-filter: blur(10px);
        border-radius: 12px;
        padding: 15px;
        margin-bottom: 10px;
        border: 1px solid rgba(255, 255, 255, 0.3);
    }
    .glass-card h4 { margin: 0; font-size: 14px; color: #555; }
    .glass-card p { margin: 5px 0 0 0; font-weight: bold; color: #222; font-size: 16px; }
</style>
""", unsafe_allow_html=True)

# ==========================================
# 3. VOICE
# ==========================================
def generate_audio_deepgram(text):
    if not DEEPGRAM_API_KEY: return None
    url = "https://api.deepgram.com/v1/speak?model=aura-asteria-en"
    headers = {"Authorization": f"Token {DEEPGRAM_API_KEY}", "Content-Type": "application/json"}
    try:
        response = requests.post(url, headers=headers, json={"text": text})
        if not response.ok: return None
        with open("reply.mp3", "wb") as f: f.write(response.content)
        return "reply.mp3"
    except: return None

def autoplay_audio(file_path):
    if not file_path: return
    with open(file_path, "rb") as f: data = f.read()
    b64 = base64.b64encode(data).decode()
    st.markdown(f'<audio autoplay="true" src="data:audio/mp3;base64,{b64}">', unsafe_allow_html=True)

# ==========================================
# 4. MAIN LAYOUT
# ==========================================
brain_name = GEMINI_MODEL if os.getenv("GEMINI_API_KEY") else "Offline replies (no Gemini key)"

with st.sidebar:
    st.image("https://cdn-icons-png.flaticon.com/512/4712/4712038.png", width=80)
    st.title("MindCare")

    st.markdown(f"""
    <div class="glass-card" style="border-left: 5px solid #4CAF50;">
        <h4>🧠 Brain</h4>
        <p>{brain_name}</p>
    </div>
    <div class="glass-card" style="border-left: 5px solid #9C27B0;">
        <h4>📚 RAG System</h4>
        <p>Active (CBT Protocols)</p>
    </div>
    <div class="glass-card" style="border-left: 5px solid #FFC107;">
        <h4>🛡️ Classifier</h4>
        <p>Logistic Regression</p>
    </div>
    """, unsafe_allow_html=True)

    # LIVE DEBUGGING (Shows the teacher the RAG is working)
    st.markdown("---")
    st.markdown("### 🔍 Live RAG Context")
    if "last_rag_context" in st.session_state:
        with st.expander("See Injected Protocol"):
            st.info(st.session_state.last_rag_context)

st.title(" MindCare - AI Mental Health Companion")
st.markdown("#### *How are you feeling right now?*")

if "messages" not in st.session_state: st.session_state.messages = []

for m in st.session_state.messages:
    with st.chat_message(m["role"]): st.markdown(m["content"])

if prompt := st.chat_input("Type here..."):
    st.chat_message("user").markdown(prompt)
    st.session_state.messages.append({"role": "user", "content": prompt})

    analysis = analyze(prompt)

    # Save context for debug sidebar
    st.session_state.last_rag_context = clinical_protocols.get(analysis.label, "General Support")

    with st.spinner("Retrieving Protocol & Generating Response..."):
        reply_text, source = generate_reply(prompt, analysis)
        audio_file = generate_audio_deepgram(reply_text)

    with st.chat_message("assistant"):
        st.markdown(reply_text)
        st.caption(f"🛡️ Detected theme (not a diagnosis): {analysis.label} | ⚠️ Risk: {analysis.risk} | 💬 Reply: {source}")
        autoplay_audio(audio_file)

    st.session_state.messages.append({"role": "assistant", "content": reply_text})
