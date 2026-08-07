import streamlit as st
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.model_selection import train_test_split
import string
from nltk.corpus import stopwords
import nltk

nltk.download('stopwords', quiet=True)

# ── Train model on startup ──────────────────────────────
@st.cache_resource
def train_model():
    url = "https://raw.githubusercontent.com/justmarkham/pycon-2016-tutorial/master/data/sms.tsv"
    df  = pd.read_csv(url, sep='\t', header=None, names=['label', 'message'])

    stop_words = set(stopwords.words('english'))

    def clean_text(text):
        text  = text.lower()
        text  = text.translate(str.maketrans('', '', string.punctuation))
        words = [w for w in text.split() if w not in stop_words]
        return ' '.join(words)

    df['cleaned']       = df['message'].apply(clean_text)
    df['label_encoded'] = df['label'].map({'ham': 0, 'spam': 1})

    X_train, _, y_train, _ = train_test_split(
        df['cleaned'], df['label_encoded'],
        test_size=0.2, random_state=42
    )

    tfidf = TfidfVectorizer(max_features=3000)
    X_train_tfidf = tfidf.fit_transform(X_train)

    model = MultinomialNB()
    model.fit(X_train_tfidf, y_train)

    return model, tfidf, clean_text

model, tfidf, clean_text = train_model()

# ── UI ──────────────────────────────────────────────────
st.set_page_config(page_title="Spam Classifier", page_icon="📩")
st.title("📩 Spam Message Classifier")
st.write("Type or paste a message below to check if it's spam")

st.subheader("🧪 Model Evaluation")
st.caption("We tested multiple models on the dataset and compared their performance before choosing the one used in this app.")

model_comparison = pd.DataFrame({
    "Model": ["Logistic Regression", "Naive Bayes"],
    "Accuracy": [0.9668, 0.9785],
    "Precision": [0.9912, 1.0000],
    "Recall": [0.7584, 0.8389],
    "F1": [0.8593, 0.9124],
})

st.dataframe(model_comparison, use_container_width=True, hide_index=True)
st.info("We are currently using Naive Bayes for live predictions because it gave the best overall performance in our tests.")

message = st.text_area("Your Message", height=150,
                        placeholder="e.g. Congratulations! You've won a FREE iPhone...")

if st.button("🔍 Check Message"):
    if message.strip() == "":
        st.warning("Please enter a message first!")
    else:
        cleaned  = clean_text(message)
        vectored = tfidf.transform([cleaned])
        pred     = model.predict(vectored)[0]
        proba    = model.predict_proba(vectored)[0]

        if pred == 1:
            st.error(f"🚨 SPAM detected! ({proba[1]*100:.1f}% confidence)")
        else:
            st.success(f"✅ Looks safe! ({proba[0]*100:.1f}% confidence)")

        st.subheader("📊 Confidence Scores")
        col1, col2 = st.columns(2)
        col1.metric("Ham probability",  f"{proba[0]*100:.1f}%")
        col2.metric("Spam probability", f"{proba[1]*100:.1f}%")