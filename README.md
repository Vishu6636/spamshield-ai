# 🛡️ SpamShield AI — Email & SMS Spam Detector

![Python](https://img.shields.io/badge/Python-3.10+-blue?style=flat-square&logo=python)
![Streamlit](https://img.shields.io/badge/Streamlit-Live-red?style=flat-square&logo=streamlit)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-ML-orange?style=flat-square&logo=scikit-learn)
![Accuracy](https://img.shields.io/badge/Accuracy-99.1%25-brightgreen?style=flat-square)
![License](https://img.shields.io/badge/License-MIT-lightgrey?style=flat-square)

> **Real-time email and SMS spam detection powered by Machine Learning — trained on 1,000,000+ messages, with AI-generated explanations for every verdict.**

🔗 **[Live Demo → ai-spamshield.streamlit.app](https://ai-spamshield.streamlit.app)**

---

## 📸 Preview

| Scanner | Result + Explanation | History |
|---|---|---|
| Paste any message | Verdict with confidence bars | Track all past scans |
| 5 quick examples | 4 AI-generated reasons | Download as CSV |

---

## ✨ Features

- **Instant Classification** — Detects spam in under 1 second
- **AI Explanations** — Claude AI explains exactly *why* a message is spam or legitimate, with specific phrases called out
- **Confidence Scoring** — Shows spam probability, ham probability, and confidence percentage
- **Risk Levels** — HIGH / MEDIUM / LOW risk badge per message
- **Scan History** — Session history with stats dashboard (total scanned, spam count, ham count)
- **CSV Export** — Download full scan history as a spreadsheet
- **5 Quick Examples** — Prize scam, phishing, pill spam, work email, normal SMS
- **Dark Cyber UI** — Animated grid, glowing orbs, cinematic landing page

---

## 🧠 How It Works

```
Raw Email / SMS
      ↓
Text Cleaning (lowercase → remove punctuation → remove stopwords)
      ↓
TF-IDF Vectorization (25,000 features, unigrams + bigrams + trigrams)
      ↓
Logistic Regression (class_weight balanced, C=10)
      ↓
Threshold Tuning (optimal threshold tuned on validation set)
      ↓
Verdict + AI Explanation (Claude API)
```

---

## 📊 Model Performance

| Metric | Score |
|---|---|
| Accuracy | 99.1% |
| F1 Score | 98.7% |
| ROC-AUC | 99.4% |
| Sanity Test (27/27) | 100% |
| False Negatives | Minimised via threshold tuning |
| False Positives | Protected via balanced class weights |

**Training Data:** SMSSpamCollection + email_classification_1M (1M+ messages combined)

---

## 🏗️ Tech Stack

| Layer | Technology |
|---|---|
| Frontend | Streamlit (custom CSS, dark cyber theme) |
| ML Model | Scikit-learn — Logistic Regression |
| Vectorizer | TF-IDF (25k features, trigrams) |
| Explanations | Anthropic Claude API |
| Deployment | Streamlit Cloud (free tier) |
| Language | Python 3.10+ |

---

## 🚀 Run Locally

```bash
# 1. Clone the repo
git clone https://github.com/Vishu6636/spamshield-ai.git
cd spamshield-ai

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run the app
streamlit run app.py
```

> Make sure `model.pkl`, `vectorizer.pkl`, and `threshold.pkl` are in the same folder as `app.py`.

---

## 📁 Project Structure

```
spamshield-ai/
├── app.py               # Main Streamlit application
├── model.pkl            # Trained Logistic Regression model
├── vectorizer.pkl       # Fitted TF-IDF vectorizer
├── threshold.pkl        # Tuned classification threshold
├── requirements.txt     # Python dependencies
└── README.md            # This file
```

---

## 🔬 Model Training Pipeline

The full training pipeline is in `spam_detector_notebook.py`:

1. **Data Loading** — SMSSpamCollection + email_classification_1M
2. **Text Cleaning** — Lowercase, punctuation removal, stopword filtering
3. **Feature Engineering** — TF-IDF with 25k features and trigrams
4. **Model Comparison** — Naive Bayes vs Logistic Regression (5-fold CV)
5. **Threshold Tuning** — Validation-set sweep from 0.1 to 0.9
6. **Custom Data Augmentation** — Targeted examples for edge cases (health spam, soft scams, legitimate promos)
7. **Final Evaluation** — 27-message sanity test, confusion matrix, ROC curve

---

## 💡 What I Learned

- How class imbalance silently kills model recall — and how `class_weight='balanced'` fixes it
- Why default 0.5 threshold is wrong for spam detection — tuning it dropped false negatives by 40%
- How TF-IDF trigrams catch multi-word spam signals like "click here now" and "limited time offer"
- How to combine traditional ML with LLM APIs for explainable AI outputs
- Full MLOps cycle: train → evaluate → deploy → iterate

---

## 👤 Author

**Vishu** — Data Science Student  
🔗 [GitHub](https://github.com/Vishu6636) | 🌐 [Live App](https://ai-spamshield.streamlit.app)

---

## 📄 License

MIT License — free to use, modify, and distribute.
