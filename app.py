import gradio as gr
import pandas as pd
import numpy as np
import nltk
import re
import random
import warnings
import os

warnings.filterwarnings('ignore')

from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Download NLTK data
nltk.download('punkt', quiet=True)
nltk.download('punkt_tab', quiet=True)
nltk.download('stopwords', quiet=True)
nltk.download('wordnet', quiet=True)

# ── SBERT (optional) ──────────────────────────────────────────────────────────
try:
    from sentence_transformers import SentenceTransformer, util
    SBERT_MODEL = SentenceTransformer('paraphrase-multilingual-MiniLM-L12-v2')
    USE_SBERT = True
    print("✅ SBERT loaded!")
except Exception as e:
    USE_SBERT = False
    print(f"⚠️  SBERT not available ({e}). Using TF-IDF only.")

# ── Load Dataset ──────────────────────────────────────────────────────────────
CSV_PATH = "Mental_Health_FAQ.csv"
if not os.path.exists(CSV_PATH):
    raise FileNotFoundError(
        f"Dataset '{CSV_PATH}' not found. "
        "Make sure Mental_Health_FAQ.csv is in the same folder as app.py."
    )

df = pd.read_csv(CSV_PATH)
df = df.rename(columns={'Questions': 'question', 'Answers': 'answer'})
df = df.drop_duplicates(subset='answer', keep='first').reset_index(drop=True)
print(f"📊 Dataset setelah deduplikasi: {len(df)} FAQ")

# ── Category Assignment ───────────────────────────────────────────────────────
def assign_category(question):
    q = question.lower()
    if any(w in q for w in ['treatment', 'therapy', 'therapist', 'treat']):
        return 'Treatment'
    elif any(w in q for w in ['medication', 'medicine', 'drug', 'prescription', 'pill']):
        return 'Medication'
    elif any(w in q for w in ['professional', 'psychiatrist', 'psychologist', 'counselor', 'find']):
        return 'Finding Help'
    elif any(w in q for w in ['symptom', 'sign', 'warning', 'feeling', 'feel']):
        return 'Symptoms'
    elif any(w in q for w in ['cause', 'why', 'reason', 'lead to']):
        return 'Causes'
    elif any(w in q for w in ['recover', 'recovery', 'cure', 'better', 'improve']):
        return 'Recovery'
    elif any(w in q for w in ['support', 'group', 'community', 'help', 'resource']):
        return 'Support Resources'
    elif any(w in q for w in ['insurance', 'cost', 'pay', 'afford', 'coverage']):
        return 'Insurance & Cost'
    elif any(w in q for w in ['child', 'kid', 'teen', 'adolescent', 'parent']):
        return 'Child & Teen'
    else:
        return 'General'

df['category'] = df['question'].apply(assign_category)

# ── Text Preprocessing ────────────────────────────────────────────────────────
lemmatizer = WordNetLemmatizer()
english_stopwords = set(stopwords.words('english'))
custom_stopwords = {
    'know', 'need', 'want', 'like', 'make', 'take', 'also', 'get',
    'go', 'use', 'see', 'say', 'may', 'would', 'could', 'should',
    'one', 'two', 'many', 'much', 'even', 'still', 'back', 'way',
    'think', 'look', 'come', 'give', 'work', 'call', 'try', 'ask'
}
all_stopwords = english_stopwords | custom_stopwords

def preprocess_text(text):
    text = text.lower()
    text = re.sub(r"[^a-zA-Z\s]", ' ', text)
    tokens = word_tokenize(text)
    tokens = [t for t in tokens if t not in all_stopwords and len(t) > 2]
    tokens = [lemmatizer.lemmatize(t) for t in tokens]
    return ' '.join(tokens)

df['processed_question'] = df['question'].apply(preprocess_text)


# ── Chatbot Engine ────────────────────────────────────────────────────────────
class MentalHealthChatbotEngine:
    def __init__(self, dataframe, top_k=3):
        self.df = dataframe
        self.top_k = top_k
        self.conversation_history = []
        self.threshold = 0.52 if USE_SBERT else 0.20
        self._build_index()
        self._define_rules()

    def _build_index(self):
        if USE_SBERT:
            self.sbert_embeddings = SBERT_MODEL.encode(
                self.df['question'].tolist(),
                convert_to_tensor=True
            )
        self.vectorizer = TfidfVectorizer(
            ngram_range=(1, 2),
            max_features=5000,
            sublinear_tf=True
        )
        self.tfidf_matrix = self.vectorizer.fit_transform(
            self.df['processed_question']
        )

    def _define_rules(self):
        self.rules = {
            'crisis': {
                'patterns': [
                    r'(suicid|kill myself|end my life|self.harm|hurt myself|want to die)',
                    r'(mental crisis|emergency|in crisis|breakdown|cant go on)'
                ],
                'responses': [
                    "🆘 I'm concerned about your safety. Please reach out immediately:\n"
                    "• 🇮🇩 Indonesia: 119 ext 8 (Into The Light)\n"
                    "• 🌍 International: findahelpline.com\n"
                    "• Text a trusted person right now.\n\n"
                    "You are not alone. Help is available."
                ]
            },
            'greeting': {
                'patterns': [
                    r'\b(hello|hi|hey|halo|hai|good morning|good afternoon|good evening)\b'
                ],
                'responses': [
                    "👋 Hello! I'm your Mental Health FAQ Assistant.\n\n"
                    "I can answer questions about:\n"
                    "• Mental illness symptoms & causes\n"
                    "• Finding professional help\n"
                    "• Treatment & therapy options\n"
                    "• Medication information\n\n"
                    "What would you like to know?"
                ]
            },
            'thanks': {
                'patterns': [
                    r'\b(thank|thanks|thank you|thx|appreciate)\b'
                ],
                'responses': [
                    "😊 You're welcome! Remember, seeking help is a sign of strength.\n"
                    "If you have more questions, feel free to ask!"
                ]
            }
        }

    def _check_rules(self, text):
        for intent, data in self.rules.items():
            for pattern in data['patterns']:
                if re.search(pattern, text.lower()):
                    return random.choice(data['responses'])
        return None

    def _search_sbert(self, query):
        query_embedding = SBERT_MODEL.encode(query, convert_to_tensor=True)
        scores = util.cos_sim(query_embedding, self.sbert_embeddings)[0]
        scores = scores.cpu().numpy()
        top_indices = np.argsort(scores)[::-1][:self.top_k]
        return [(idx, scores[idx]) for idx in top_indices]

    def _search_tfidf(self, query):
        processed = preprocess_text(query)
        query_vec = self.vectorizer.transform([processed])
        scores = cosine_similarity(query_vec, self.tfidf_matrix)[0]
        top_indices = np.argsort(scores)[::-1][:self.top_k]
        return [(idx, scores[idx]) for idx in top_indices]

    def get_response(self, user_input):
        if not user_input.strip():
            return "Please type your question about mental health."

        rule_response = self._check_rules(user_input)
        if rule_response:
            self.conversation_history.append(user_input)
            return rule_response

        if USE_SBERT:
            results = self._search_sbert(user_input)
            method = "SBERT"
        else:
            results = self._search_tfidf(user_input)
            method = "TF-IDF"

        if not results or results[0][1] < self.threshold:
            return (
                "🤔 I couldn't find a relevant answer to your question.\n\n"
                "Try asking about:\n"
                "• Symptoms of mental illness\n"
                "• Finding a therapist or professional\n"
                "• Treatment and medication options\n"
                "• Recovery and support resources\n\n"
                "⚠️ For emergencies: call 119 ext 8 (Indonesia)"
            )

        boosted = []
        for idx, score in results:
            text = self.df.iloc[idx]['question'].lower()
            bonus = sum(1 for word in user_input.lower().split() if word in text)
            boosted.append((idx, score + 0.05 * bonus))

        best_idx = sorted(boosted, key=lambda x: x[1], reverse=True)[0][0]
        row = self.df.iloc[best_idx]

        self.conversation_history.append(user_input)
        if len(self.conversation_history) > 5:
            self.conversation_history = self.conversation_history[-5:]

        return (
            f"[Topic: {row['category']} | {method}]\n\n"
            f"{row['answer']}\n\n"
            f"─────────────────\n"
            f"💙 This is general information only. For personalized advice, "
            f"please consult a mental health professional."
        )


# ── Instantiate Bot ───────────────────────────────────────────────────────────
bot = MentalHealthChatbotEngine(df)


# ── Gradio Handler Functions ──────────────────────────────────────────────────
def respond(message, history):
    if history is None:
        history = []
    if not message.strip():
        return "", history

    bot_reply = bot.get_response(message)

    history = history + [
        {"role": "user",      "content": message},
        {"role": "assistant", "content": bot_reply},
    ]
    return "", history


def respond_chip(chip_message, history):
    if history is None:
        history = []
    bot_reply = bot.get_response(chip_message)
    history = history + [
        {"role": "user",      "content": chip_message},
        {"role": "assistant", "content": bot_reply},
    ]
    return "", history


def clear_chat():
    bot.conversation_history = []
    return []


# ── Gradio UI ─────────────────────────────────────────────────────────────────
custom_css = """
.gradio-container {
    font-family: 'Segoe UI', sans-serif;
    background: #f0f7ff;
}
"""

with gr.Blocks(css=custom_css, title="Mental Health FAQ Bot") as demo:

    gr.Markdown("""
    # 🧠 Mental Health FAQ Assistant
    **Context-Aware Semantic Search Engine** | Powered by NLP
    """)

    gr.Markdown("""
    > ⚠️ **Disclaimer:** For educational purposes only. Not a substitute for professional mental health care.
    > If you're in crisis: **Indonesia 119 ext 8** | International: findahelpline.com
    """)

    # ✅ FIX: remove `type="messages"`
    chatbot = gr.Chatbot(
        label="Chat History",
        height=420,
    )

    msg = gr.Textbox(
        placeholder="Ask anything about mental health...",
        label="Your Question",
        lines=1,
    )

    with gr.Row():
        send  = gr.Button("Send 📤", variant="primary")
        clear = gr.Button("Clear Chat 🗑️")

    gr.Markdown("**Quick Topics:**")
    with gr.Row():
        chip1 = gr.Button("😔 What is depression?")
        chip2 = gr.Button("🔍 Find a therapist")
        chip3 = gr.Button("💊 Medication info")
        chip4 = gr.Button("🤝 Support groups")
        chip5 = gr.Button("⚠️ Warning signs")

    # ── Event wiring ──────────────────────────────────────────────────────────
    send.click(fn=respond, inputs=[msg, chatbot], outputs=[msg, chatbot])
    msg.submit(fn=respond, inputs=[msg, chatbot], outputs=[msg, chatbot])
    clear.click(fn=clear_chat, inputs=None, outputs=chatbot, queue=False)

    chip1.click(fn=lambda h: respond_chip("What is depression?", h),              inputs=[chatbot], outputs=[msg, chatbot])
    chip2.click(fn=lambda h: respond_chip("How can I find a therapist?", h),      inputs=[chatbot], outputs=[msg, chatbot])
    chip3.click(fn=lambda h: respond_chip("What should I know about medication?", h), inputs=[chatbot], outputs=[msg, chatbot])
    chip4.click(fn=lambda h: respond_chip("Where can I find a support group?", h),inputs=[chatbot], outputs=[msg, chatbot])
    chip5.click(fn=lambda h: respond_chip("What are warning signs of mental illness?", h), inputs=[chatbot], outputs=[msg, chatbot])

demo.queue()
demo.launch()