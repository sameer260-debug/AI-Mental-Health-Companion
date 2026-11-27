"""MannMitra - AI Mental Health Companion: the ML portion, usable without the Streamlit app.

    python mannmitra.py                 interactive chat
    python mannmitra.py "some text"     classify one message and print the reply
"""
import os
import pickle
import re
import sys
import warnings
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import nltk
from nltk.stem import PorterStemmer
from nltk.tokenize import word_tokenize
from sklearn.exceptions import InconsistentVersionWarning

from knowledge_base import clinical_protocols, few_shot_examples, offline_responses

BASE_DIR = Path(__file__).resolve().parent
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")

# On held-out data the classifier alone catches 66.6% of Suicidal messages, and it can be
# confidently wrong ("I don't want to be alive anymore" scores P(Suicidal)=0.00). These
# phrases therefore force the crisis path regardless of what the model says.
CRISIS_PATTERN = re.compile(
    "|".join([
        r"\bkill(ing)? my ?self\b",
        r"\bend(ing)? (my life|it all)\b",
        r"\b(suicide|suicidal)\b",
        r"\bself[- ]?harm\b",
        r"\b(hurt|harm|cut)(ting|ing)? my ?self\b",
        r"\bwant(s)? to die\b",
        r"\bwish i (was|were) dead\b",
        r"\b(don'?t|do not) want to (live|be alive|be here|exist|wake up)\b",
        r"\bbetter off (without me|dead)\b",
        r"\bno (reason|point) (to|in) (live|living|keep living|going on)\b",
        r"\bnever wake up\b",
        # The model is English-only, so common Hinglish and Hindi phrases are matched here.
        r"\b(khudkushi|aatmahatya|atmahatya)\b",
        r"\bmarna (chahta|chahti|hai)\b",
        r"\bmar jana\b",
        r"\bjeena nahi\b",
        r"\bjeene ka mann? nahi\b",
        "आत्महत्या|खुदकुशी|मरना चाहत|मरना है|मर जाना|जीना नहीं|जीने का मन नहीं",
    ])
)

# Below the crisis level, but high enough to show the helpline alongside the normal reply.
ELEVATED_THRESHOLD = 0.20

CRISIS_MESSAGE = (
    "It sounds like you may be going through something very painful, and you don't have to "
    "face it alone. I'm an AI and can't provide emergency care, so please reach out to a "
    "person right now.\n\n"
    "- India: Tele-MANAS 14416 or 1-800-891-4416 (free, 24x7), emergency 112\n"
    "- USA: call or text 988, emergency 911\n"
    "- Elsewhere: your local emergency number\n\n"
    "If you can, please also tell someone you trust and stay with them."
)

ELEVATED_FOOTER = (
    "\n\nIf things ever feel too heavy, you can talk to someone any time. "
    "India: Tele-MANAS 14416. USA: 988."
)

stemmer = PorterStemmer()


@dataclass
class Analysis:
    label: str
    confidence: float
    p_suicidal: float
    risk: str  # "crisis", "elevated" or "none"
    probabilities: dict


def ensure_nltk_data():
    try:
        nltk.data.find("tokenizers/punkt_tab")
    except LookupError:
        nltk.download("punkt_tab", quiet=True)


@lru_cache(maxsize=1)
def load_models():
    ensure_nltk_data()
    models = []
    for name in ("counselor_model_full.pkl", "counselor_vectorizer_full.pkl", "counselor_encoder_full.pkl"):
        with warnings.catch_warnings():
            # Saved with scikit-learn 1.2.2, which has no Python 3.12 build. Loading under
            # the pinned 1.3.2 reproduces the notebook's held-out accuracy (see evaluate.py).
            warnings.simplefilter("ignore", InconsistentVersionWarning)
            with open(BASE_DIR / name, "rb") as f:
                models.append(pickle.load(f))
    return tuple(models)


def preprocess_text(text):
    text = text.lower()
    text = re.sub(r'http[s]?://\S+', '', text)
    text = re.sub(r'\[.*?\]\(.*?\)', '', text)
    text = re.sub(r'@\w+', '', text)
    text = re.sub(r'[^\w\s]', '', text)
    text = text.strip()
    tokens = word_tokenize(text)
    stemmed_tokens = [stemmer.stem(word) for word in tokens]
    return ' '.join(stemmed_tokens)


def matches_crisis_phrase(text):
    return bool(CRISIS_PATTERN.search(text.lower().replace("’", "'")))


def assess_risk(text, top_label, p_suicidal):
    if matches_crisis_phrase(text) or top_label == "Suicidal":
        return "crisis"
    if p_suicidal >= ELEVATED_THRESHOLD:
        return "elevated"
    return "none"


def analyze(text):
    if not text or not text.strip():
        raise ValueError("Message is empty.")
    model, vectorizer, encoder = load_models()
    features = vectorizer.transform([preprocess_text(text)])

    # No known words (e.g. Hindi text): the model would only be guessing from its intercept.
    if features.nnz == 0:
        risk = "crisis" if matches_crisis_phrase(text) else "elevated"
        return Analysis("Unknown", 0.0, 0.0, risk, {})

    probabilities = dict(zip(encoder.classes_, model.predict_proba(features)[0].tolist()))
    label = max(probabilities, key=probabilities.get)
    p_suicidal = probabilities["Suicidal"]
    return Analysis(label, probabilities[label], p_suicidal, assess_risk(text, label, p_suicidal), probabilities)


def gemini_reply(text, label):
    from google import genai
    from google.genai import types

    system_prompt = f"""
    ROLE: You are MannMitra, a warm AI mental health companion using ideas from CBT and DBT.
    You are not a doctor or therapist. Never claim credentials and never diagnose.

    A text classifier suggests this message relates to: {label}. It is often wrong, so do not
    tell the user they have this condition. If it does not fit the message, ignore it.

    PROTOCOL TO USE:
    {clinical_protocols.get(label, "Use general supportive listening.")}

    EXAMPLE:
    {few_shot_examples.get(label, "")}

    INSTRUCTIONS:
    1. Start by validating what the user feels.
    2. Follow the protocol. If it asks you to mostly listen, do not add a list of techniques.
    3. If you offer a technique, guide them through it step by step.
    4. End with encouragement and an open invitation to continue.
    5. If the user mentions wanting to die or harming themselves, stop and urge them to call
       Tele-MANAS 14416 in India, 988 in the USA, or their local emergency number.

    TONE: Warm, empathetic and conversational.
    LENGTH: At most 250 words, shorter when the protocol asks for it.
    """
    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
    response = client.models.generate_content(
        model=GEMINI_MODEL,
        contents=text,
        config=types.GenerateContentConfig(
            system_instruction=system_prompt,
            temperature=0.7,
            top_p=0.95,
            top_k=40,
            max_output_tokens=2048,
        ),
    )
    if not response.text:
        raise RuntimeError("Gemini returned an empty response.")
    return response.text


def generate_reply(text, analysis=None):
    """Return (reply, source). The crisis path never reaches the language model."""
    analysis = analysis or analyze(text)
    if analysis.risk == "crisis":
        return CRISIS_MESSAGE, "safety gate"

    offline = offline_responses.get(analysis.label, offline_responses["Normal"])
    if os.getenv("GEMINI_API_KEY"):
        try:
            reply, source = gemini_reply(text, analysis.label), GEMINI_MODEL
        except Exception as e:
            reply, source = offline, f"offline (Gemini failed: {type(e).__name__})"
    else:
        reply, source = offline, "offline (no GEMINI_API_KEY set)"

    if analysis.risk == "elevated":
        reply += ELEVATED_FOOTER
    return reply, source


def print_result(text):
    analysis = analyze(text)
    reply, source = generate_reply(text, analysis)
    print(f"\n[{analysis.label} | confidence {analysis.confidence:.0%} | "
          f"P(Suicidal) {analysis.p_suicidal:.0%} | risk: {analysis.risk} | reply: {source}]")
    print(f"\nMannMitra: {reply}\n")


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    if len(sys.argv) > 1:
        print_result(" ".join(sys.argv[1:]))
        return

    print("MannMitra - AI Mental Health Companion")
    print("A research prototype, not medical care. Type 'quit' to exit.\n")
    load_models()
    while True:
        try:
            text = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if text.lower() in ("quit", "exit"):
            break
        if text:
            print_result(text)


if __name__ == "__main__":
    main()
