# 🧠 Mental Health FAQ Chatbot

An interactive chatbot that answers common questions about mental health, including symptoms, causes, treatment, medication, and finding professional help. It uses **Natural Language Processing (NLP)** to understand a user's question and return the most relevant answer from a curated FAQ dataset.

[![Live Demo](https://img.shields.io/badge/Live%20Demo-Hugging%20Face-yellow?logo=huggingface)](https://huggingface.co/spaces/winiieswee/Mental-Health-FAQ-Chatbot)
![Python](https://img.shields.io/badge/Python-3.x-3776AB?logo=python&logoColor=white)
![Gradio](https://img.shields.io/badge/UI-Gradio-orange)
![NLP](https://img.shields.io/badge/NLP-SBERT%20%7C%20TF--IDF-blue)

---

## 🖼️ Preview

🤗 **[Try the chatbot live on Hugging Face Spaces](https://huggingface.co/spaces/winiieswee/Mental-Health-FAQ-Chatbot)**

![Chatbot preview 1](Screenshot%202026-04-01%20215752.png)

![Chatbot preview 2](Screenshot%202026-04-01%20215737.png)

> The Space may take a minute to start if it has been idle.

---

## 📋 Table of Contents

- [About The Project](#-about-the-project)
- [Features](#-features)
- [How It Works](#-how-it-works)
- [Dataset](#-dataset)
- [Tech Stack](#-tech-stack)
- [Project Structure](#-project-structure)
- [How To Run Locally](#-how-to-run-locally)
- [Disclaimer](#%EF%B8%8F-disclaimer)

---

## 📖 About The Project

Many people have basic questions about mental health but don't know where to start looking for answers. This chatbot gives quick, easy-to-understand answers to frequently asked questions, and always reminds users to seek professional help for personal advice.

Instead of matching exact keywords, the chatbot uses **semantic search** to understand the meaning of a question, so it can still find the right answer even when the question is worded differently from the dataset.

## ✨ Features

- **Semantic search with SBERT:** understands the meaning of a question, not just the exact words
- **TF-IDF fallback:** automatically switches to TF-IDF + cosine similarity if SBERT is not available
- **Crisis detection:** recognizes crisis-related messages and immediately shows emergency helpline information
- **Greeting & thank-you handling:** rule-based responses for natural conversation
- **Top-3 retrieval with keyword boosting:** picks the best answer from the three most similar questions
- **Confidence threshold:** returns a helpful fallback message when no relevant answer is found
- **Automatic topic labeling:** every answer is tagged with a category (Symptoms, Treatment, Medication, and more)
- **Quick topic buttons:** one-click questions such as *"What is depression?"* and *"Find a therapist"*
- **Built-in disclaimer:** every answer reminds users that it is general information only

## ⚙️ How It Works

```text
User question
     │
     ▼
1. Rule check ──► crisis / greeting / thanks? ──► predefined response
     │ (no match)
     ▼
2. Semantic search
   • SBERT (paraphrase-multilingual-MiniLM-L12-v2) + cosine similarity
   • or TF-IDF (unigram + bigram) + cosine similarity as fallback
     │
     ▼
3. Top-3 candidates + keyword boosting
     │
     ▼
4. Score below threshold? ──► fallback message with topic suggestions
     │ (above threshold)
     ▼
5. Answer + topic label + disclaimer
```

### NLP Preprocessing (for TF-IDF)

1. **Normalization:** lowercase text and remove punctuation and numbers
2. **Tokenization:** split text into words with NLTK
3. **Stopword removal:** remove common English words plus custom domain-specific stopwords
4. **Lemmatization:** convert words to their base form with WordNet (e.g. *treatments* → *treatment*)

Example:

```text
Input  : "How can I find a therapist for my child?"
Output : "find therapist child"
```

## 📊 Dataset

The chatbot uses a **Mental Health FAQ dataset** (`Mental_Health_FAQ.csv`) with **98 question-answer pairs** covering mental illness definitions and causes, finding professional help, treatment options, medication, and support resources.

Each question is automatically assigned to one of 10 categories:

![Dataset analysis](dataset-analysis.png)

## 🛠️ Tech Stack

| Purpose | Tools |
|---|---|
| Language | Python |
| NLP preprocessing | NLTK (tokenization, stopwords, WordNet lemmatizer) |
| Semantic search | Sentence-Transformers (SBERT) |
| Keyword search | scikit-learn (TF-IDF, cosine similarity) |
| Data handling | pandas, NumPy |
| User interface | Gradio |
| Development | Jupyter Notebook |
| Deployment | Hugging Face Spaces |

## 📁 Project Structure

```text
ChatBot-Mental-Health-FAQ/
├── app.py                             # Gradio app (used for deployment)
├── mental_health_chatbot_NLP.ipynb    # Step-by-step development notebook
├── Mental_Health_FAQ.csv              # FAQ dataset
├── requirements.txt                   # Python dependencies
├── preview.png                        # Chatbot preview screenshot
├── dataset-analysis.png               # Dataset analysis chart
└── README.md
```

## 🚀 How To Run Locally

1. Clone the repository:
   ```bash
   git clone https://github.com/WinnyJazz/ChatBot-Mental-Health-FAQ.git
   cd ChatBot-Mental-Health-FAQ
   ```
2. Install the dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Run the app:
   ```bash
   python app.py
   ```
4. Open the local URL shown in the terminal (usually `http://127.0.0.1:7860`).

> Make sure `Mental_Health_FAQ.csv` is in the same folder as `app.py`. The first run downloads the SBERT model and NLTK data, so it may take a little longer.

## ⚠️ Disclaimer

This chatbot is built **for educational purposes only** and is **not a substitute for professional mental health care**. If you or someone you know is in crisis, please contact a local emergency service or helpline right away:

- 🇮🇩 Indonesia: **119 ext 8**
- 🌍 International: [findahelpline.com](https://findahelpline.com)

## 👤 Author

**Jessica Winola**
Informatics Engineering, Universitas Tarumanagara
[GitHub](https://github.com/WinnyJazz) · [Portfolio](https://jessica-winola-portfolio.vercel.app/)
