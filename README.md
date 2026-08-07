# 📩 Spam Message Classifier

A Natural Language Processing (NLP) web application that classifies SMS messages as spam or ham (not spam) using machine learning. Built end-to-end from text preprocessing to cloud deployment.

🔗 **[Live Demo](https://spam-classifier-admwtwn8nnndmmrpmysfan.streamlit.app/)** ← replace with your URL

---

## 📌 Project Overview

This project walks through a complete NLP pipeline — from raw text data to a deployed, interactive web app. It uses the SMS Spam Collection dataset (5,572 real SMS messages) and compares Logistic Regression vs Naive Bayes to find the best text classifier.

---

## 🔍 Key Findings

- **Dataset is heavily imbalanced** — 87% ham, 13% spam → accuracy alone is misleading
- **Spam messages are ~2x longer** than ham messages (138 vs 71 characters average)
- **Naive Bayes outperformed Logistic Regression** — perfect precision (1.0) with higher recall
- **TF-IDF with 3000 features** effectively captures spam signal words
- **Phone numbers** (0800, 0870 etc.) are strong spam indicators — model picks them up automatically
- **Phishing emails** deliberately avoid spam keywords — hardest category for keyword-based models

---

## 📊 Model Comparison

| Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| Logistic Regression | 0.9668 | 0.9912 | 0.7584 | 0.8593 |
| **Naive Bayes** | **0.9785** | **1.0000** | **0.8389** | **0.9124** |

### Confusion Matrix Results

| Mistake Type | Logistic Regression | Naive Bayes |
|---|---|---|
| Legit email → Spam folder | 1 | 0 |
| Spam → Inbox | 36 | 24 |

**Naive Bayes wins on both counts** — zero false positives, fewer missed spam.

---

## 🛠️ Tech Stack

| Layer | Tool |
|---|---|
| Language | Python 3.x |
| Data Processing | Pandas, NumPy |
| Text Processing | NLTK, scikit-learn TfidfVectorizer |
| Machine Learning | Scikit-learn |
| Visualization | Matplotlib, Seaborn |
| Web App | Streamlit |
| Deployment | Streamlit Cloud |
| Version Control | Git + GitHub |

---

## 🗂️ Project Structure

```
spam-classifier/
│
├── app.py                  # Streamlit web application
├── eda.ipynb               # Exploratory Data Analysis notebook
├── requirements.txt        # Project dependencies
├── .gitignore
└── README.md
```

---

## ⚙️ NLP Pipeline

```
1. EDA          → Understand class imbalance, message length patterns
2. Cleaning     → Lowercase, remove punctuation, remove stopwords
3. Vectorizing  → TF-IDF (words → numbers, top 3000 features)
4. Modeling     → Train and compare Logistic Regression vs Naive Bayes
5. Evaluation   → Confusion matrix, Precision, Recall, F1
6. Deployment   → Streamlit app with confidence scores
```

---

## 🚀 Run Locally

```bash
# Clone the repo
git clone https://github.com/YOUR_USERNAME/spam-classifier.git
cd spam-classifier

# Create virtual environment
python -m venv venv
venv\Scripts\activate       # Windows
source venv/bin/activate    # Mac/Linux

# Install dependencies
pip install -r requirements.txt

# Run the app
streamlit run app.py
```

---

## 📈 App Features

- Text area for typing or pasting any message
- Real-time spam/ham prediction with confidence score
- Color coded result — 🚨 red for spam, ✅ green for ham
- Ham vs Spam probability metrics displayed side by side
- Model trained and cached on startup using `@st.cache_resource`

---

## 🧪 Real World Testing Results

| Message Type | Spam Confidence | Result |
|---|---|---|
| Obvious spam (FREE prize, phone numbers) | 99% | ✅ Correctly caught |
| Normal chat messages | 1-2% | ✅ Correctly cleared |
| Phishing (fake account suspension) | 22% | ❌ Slipped through |
| Fake delivery notification | 47% | ⚠️ Uncertain |
| Marketing email | 50% | ⚠️ On the fence |

---

## 💡 What I Learned

- Complete NLP pipeline from raw text to deployed classifier
- Why accuracy is misleading on imbalanced datasets
- Difference between Precision and Recall — and why Precision matters more for spam
- How TF-IDF works — rare distinctive words get higher scores than common words
- Why Naive Bayes works surprisingly well on text despite its simplistic assumption
- Real-world limitations — phishing emails deliberately avoid spam keywords
- Why production spam filters use many signals beyond just word patterns

---

## 🔮 Future Improvements

- [ ] Add stemming/lemmatization to improve text normalization
- [ ] Try transformer-based models (BERT) for better phishing detection
- [ ] Add sender reputation and URL analysis as features
- [ ] Collect user feedback ("mark as spam") to retrain periodically
- [ ] Add support for email classification (not just SMS)

---

## 👤 Author

**Arpan** — System Engineer at TCS
[LinkedIn](https://linkedin.com/in/your-profile) · [GitHub](https://github.com/YOUR_USERNAME)
