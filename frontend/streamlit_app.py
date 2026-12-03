"""
streamlit_app.py

The chat interface for Jarvis Jr. It talks to the FastAPI backend over HTTP,
so the backend must be running. This file contains no AI logic.

Run it from the project root, in a second terminal:
    python -m pip install -r frontend/requirements.txt
    streamlit run frontend/streamlit_app.py

Streamlit calls the backend from its own server, so the backend needs no CORS
setup for this frontend.
"""

import json
import os
import time
from typing import Iterator, List

import httpx
import streamlit as st

# ---------------------------------------------------------------------------
# EDIT THESE
# ---------------------------------------------------------------------------
OWNER_NAME = "Rizvy"
API_URL = os.getenv("JARVIS_API_URL", "http://localhost:8000").rstrip("/")

MAX_CHARS = 500   # keep equal to MAX_MESSAGE_CHARS in the backend .env
MAX_HISTORY = 6   # how many earlier messages are sent along with each question

GREETING = (
    f"Hi, I’m **Jarvis Jr.**, {OWNER_NAME}’s personal AI assistant. 👋 "
    f"I know a lot about {OWNER_NAME} that you might be curious to learn: "
    "his projects, skills, education and interests. What would you like to know?"
)

SUGGESTIONS = [
    f"What projects has {OWNER_NAME} built?",
    "What are his main skills?",
    "Tell me about his education",
    "What does he do for fun?",
]

BOT_AVATAR = "🤖"
USER_AVATAR = "👤"

# ---------------------------------------------------------------------------
# Look and feel
# ---------------------------------------------------------------------------
st.set_page_config(page_title="Jarvis Jr.", page_icon="🤖", layout="centered")

STYLE = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Orbitron:wght@700;800&display=swap');

#MainMenu, footer, header { visibility: hidden; }

.stApp {
    background:
        radial-gradient(900px 500px at 12% -10%, rgba(0, 229, 255, 0.16), transparent 60%),
        radial-gradient(800px 500px at 92% 0%, rgba(147, 51, 234, 0.18), transparent 60%),
        #0B0F1A;
}
.block-container { max-width: 760px; padding-top: 2.2rem; padding-bottom: 6rem; }

/* Header */
.hero { text-align: center; margin-bottom: 1.6rem; }
.orb {
    width: 64px; height: 64px; margin: 0 auto 14px; border-radius: 50%;
    background: radial-gradient(circle at 35% 30%, #9af6ff, #00b8d4 45%, #5b21b6 100%);
    box-shadow: 0 0 25px rgba(0, 229, 255, 0.6), 0 0 60px rgba(147, 51, 234, 0.4);
    animation: pulse 3s ease-in-out infinite;
}
@keyframes pulse {
    0%, 100% { transform: scale(1);    box-shadow: 0 0 25px rgba(0,229,255,.6), 0 0 60px rgba(147,51,234,.4); }
    50%      { transform: scale(1.07); box-shadow: 0 0 35px rgba(0,229,255,.8), 0 0 80px rgba(147,51,234,.55); }
}
.title {
    font-family: 'Orbitron', 'Segoe UI', sans-serif; font-weight: 800;
    font-size: 2.7rem; letter-spacing: 0.06em; margin: 0; line-height: 1.15;
    background: linear-gradient(90deg, #00e5ff, #a78bfa, #00e5ff); background-size: 200% auto;
    -webkit-background-clip: text; background-clip: text; -webkit-text-fill-color: transparent;
    animation: shine 6s linear infinite;
}
@keyframes shine { to { background-position: 200% center; } }
.subtitle { color: #9fb0c3; margin: 0.35rem 0 0; font-size: 1.02rem; }
.status { margin-top: 0.7rem; color: #7ee787; font-size: 0.82rem; letter-spacing: 0.05em; }
.dot {
    display: inline-block; width: 8px; height: 8px; margin-right: 6px; border-radius: 50%;
    background: #22c55e; box-shadow: 0 0 8px #22c55e;
}
.note { color: #6b7a8d; font-size: 0.78rem; margin-top: 0.5rem; }

/* Chat bubbles */
[data-testid="stChatMessage"] {
    background: rgba(255, 255, 255, 0.04);
    border: 1px solid rgba(0, 229, 255, 0.14);
    border-radius: 16px; padding: 0.9rem 1rem;
    backdrop-filter: blur(8px);
    animation: fadein 0.35s ease;
}
@keyframes fadein { from { opacity: 0; transform: translateY(6px); } to { opacity: 1; transform: none; } }

/* Input box */
[data-testid="stChatInput"] { border-radius: 14px; }
[data-testid="stChatInput"]:focus-within { box-shadow: 0 0 0 1px #00e5ff, 0 0 18px rgba(0, 229, 255, 0.3); }

/* Suggestion buttons */
.stButton > button {
    width: 100%; color: #d7f9ff; border-radius: 999px; padding: 0.5rem 1rem;
    background: rgba(0, 229, 255, 0.06); border: 1px solid rgba(0, 229, 255, 0.35);
    transition: all 0.2s ease;
}
.stButton > button:hover {
    border-color: #00e5ff; color: #ffffff; transform: translateY(-1px);
    box-shadow: 0 0 14px rgba(0, 229, 255, 0.35);
}
</style>
"""

HERO = f"""
<div class="hero">
    <div class="orb"></div>
    <h1 class="title">Jarvis Jr.</h1>
    <p class="subtitle">{OWNER_NAME}’s personal AI assistant</p>
    <div class="status"><span class="dot"></span>ONLINE</div>
    <p class="note">Answers come from {OWNER_NAME}’s own knowledge base. Jarvis Jr. can make mistakes.</p>
</div>
"""

st.markdown(STYLE, unsafe_allow_html=True)
st.markdown(HERO, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Talking to the backend
# ---------------------------------------------------------------------------
def typewriter(text: str, delay: float = 0.03) -> Iterator[str]:
    """Yield the text word by word, for the typing effect of the greeting."""
    for word in text.split(" "):
        yield word + " "
        time.sleep(delay)


def stream_reply(question: str, history: List[dict], status: dict) -> Iterator[str]:
    """
    Send the question to POST /chat and yield the answer piece by piece.
    The backend streams events: "token" (text), "done" and "error".
    If anything fails, status["ok"] becomes False and a friendly message is shown.
    """
    payload = {"message": question, "history": history}
    try:
        with httpx.stream(
            "POST",
            f"{API_URL}/chat",
            json=payload,
            timeout=httpx.Timeout(60.0, connect=10.0),
        ) as response:
            if response.status_code != 200:
                status["ok"] = False
                yield "⚠️ Something went wrong on my side. Please try again."
                return

            event = None
            for line in response.iter_lines():
                if line.startswith("event:"):
                    event = line[len("event:"):].strip()
                elif line.startswith("data:"):
                    data = json.loads(line[len("data:"):].strip())
                    if event == "token":
                        yield data["text"]
                    elif event == "error":
                        status["ok"] = False
                        yield "\n\n⚠️ " + data["message"]
                        return
                    elif event == "done":
                        return
    except (httpx.HTTPError, ValueError):
        status["ok"] = False
        yield "⚠️ I can’t reach my brain right now. Please try again in a moment."


# ---------------------------------------------------------------------------
# The page
# ---------------------------------------------------------------------------
if "messages" not in st.session_state:
    st.session_state.messages = []   # the conversation (the greeting is not included)
if "greeted" not in st.session_state:
    st.session_state.greeted = False

prompt = st.chat_input("Ask me anything about " + OWNER_NAME + "…", max_chars=MAX_CHARS)

# Jarvis greets every new visitor with a typing effect, then shows it normally
with st.chat_message("assistant", avatar=BOT_AVATAR):
    if not st.session_state.greeted:
        st.write_stream(typewriter(GREETING))
        st.session_state.greeted = True
    else:
        st.markdown(GREETING)

for message in st.session_state.messages:
    avatar = BOT_AVATAR if message["role"] == "assistant" else USER_AVATAR
    with st.chat_message(message["role"], avatar=avatar):
        st.markdown(message["content"])

# Clickable example questions, shown only until the first message
suggestion_box = st.empty()
if not st.session_state.messages:
    with suggestion_box.container():
        columns = st.columns(2)
        for index, suggestion in enumerate(SUGGESTIONS):
            if columns[index % 2].button(suggestion, key=f"suggestion_{index}"):
                prompt = suggestion
if prompt:
    suggestion_box.empty()

if prompt:
    history = st.session_state.messages[-MAX_HISTORY:]  # earlier messages only
    st.session_state.messages.append({"role": "user", "content": prompt})

    with st.chat_message("user", avatar=USER_AVATAR):
        st.markdown(prompt)

    with st.chat_message("assistant", avatar=BOT_AVATAR):
        status = {"ok": True}
        reply = st.write_stream(stream_reply(prompt, history, status))

    if status["ok"]:  # error messages are shown but not kept in the conversation
        st.session_state.messages.append({"role": "assistant", "content": reply})