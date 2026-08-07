# 📚 ML Notes — Project 2: Spam Message Classifier
**By Arpan | TCS System Engineer**

These notes cover every concept learned while building the Spam Classifier end-to-end.

---

## Table of Contents
1. [Classification vs Regression](#1-classification-vs-regression)
2. [Exploratory Data Analysis for Text](#2-exploratory-data-analysis-for-text)
3. [Class Imbalance](#3-class-imbalance)
4. [Text Preprocessing](#4-text-preprocessing)
5. [TF-IDF Vectorization](#5-tf-idf-vectorization)
6. [Classification Models](#6-classification-models)
7. [Evaluation Metrics for Classification](#7-evaluation-metrics-for-classification)
8. [Confusion Matrix](#8-confusion-matrix)
9. [Precision vs Recall Tradeoff](#9-precision-vs-recall-tradeoff)
10. [Real World Limitations](#10-real-world-limitations)
11. [Key Takeaways](#11-key-takeaways)

---

## 1. Classification vs Regression

### The Core Difference

| Aspect | Regression (Project 1) | Classification (Project 2) |
|---|---|---|
| Output | A number | A category |
| Example output | $142,000 | Spam / Not Spam |
| Algorithm | Linear Regression, Random Forest | Logistic Regression, Naive Bayes |
| Metrics | RMSE, R² | Precision, Recall, F1 |

### Types of Classification

**Binary Classification** (our project)
→ Two possible outputs: Spam or Ham (yes or no)

**Multi-class Classification**
→ More than two outputs: e.g. categorize emails as Work / Personal / Promotions / Spam

### How Classification Works
Instead of predicting an exact number, the model predicts a **probability** for each class:

```
Input: "FREE prize call now!!!"

Model output:
  Ham probability:  0.01  (1%)
  Spam probability: 0.99  (99%)

Final prediction: SPAM (highest probability wins)
```

The threshold is usually 0.5 — if spam probability > 0.5, classify as spam.

---

## 2. Exploratory Data Analysis for Text

### Dataset — SMS Spam Collection
- **5,572 SMS messages** labelled as spam or ham
- Real messages collected from various sources
- Two columns: `label` (spam/ham) and `message` (raw text)

### Key EDA Findings

**Class Distribution:**
```
Ham:  4,825 messages (86.6%)
Spam:   747 messages (13.4%)
```
→ Heavily imbalanced — important for choosing evaluation metrics

**Message Length Analysis:**
```python
df['length'] = df['message'].apply(len)
df.groupby('label')['length'].mean()

# Output:
# ham     71.5 characters
# spam   138.7 characters
```

Spam messages are **almost twice as long** as ham. Why? Spam tries to cram in offers, urgency, prizes, and instructions all at once. This makes message length a useful predictive feature.

### Reading a Histogram

```python
df[df['label'] == 'ham']['length'].hist(bins=50, alpha=0.6, label='Ham')
df[df['label'] == 'spam']['length'].hist(bins=50, alpha=0.6, label='Spam')
plt.legend()
plt.show()
```

**`bins=50`** — divides x-axis into 50 equal buckets. More bins = more detail.
```
bins=5  (rough)     bins=50  (detailed)
█                   █
█  █                ██ █
█  █  █             ████████
0  50 100           0      200
```

**`alpha=0.6`** — controls transparency (0=invisible, 1=solid). Allows overlapping histograms to both be visible.

**`label + plt.legend()`** — tags each histogram with a name and draws a legend box showing which color = which class.

---

## 3. Class Imbalance

### What is Class Imbalance?
When one class has significantly more samples than another.

```
Our dataset:
Ham:  4,825 (87%)  ████████████████████████████████████
Spam:   747 (13%)  █████
```

### Why it's a Problem

A dumb model that predicts "Ham" for **every single message** would score:
```
Accuracy = 87%  ← looks great!
Precision = 0%  ← never catches spam
Recall = 0%     ← useless
F1 = 0%         ← actually terrible
```

This is why **accuracy alone is a misleading metric** for imbalanced datasets. Always use Precision, Recall, and F1.

### How to Handle Imbalance (future techniques)
- **Oversampling** — duplicate minority class (SMOTE)
- **Undersampling** — reduce majority class
- **Class weights** — tell model to penalize minority class mistakes more
- **Better metrics** — use F1, Precision, Recall instead of accuracy

---

## 4. Text Preprocessing

### Why Preprocess Text?
Raw text is messy and inconsistent. The same word appears in many forms:
```
FREE, Free, free    → same word, different cases
win!, win, win?     → same word, different punctuation
"the", "a", "in"   → common words with no spam signal
```

Preprocessing standardizes text so the model can learn patterns effectively.

### The 3 Cleaning Steps

**Step 1 — Lowercase**
```python
text = text.lower()

# Before: "FREE entry Win a PRIZE"
# After:  "free entry win a prize"
```
Makes `FREE` and `free` the same word.

**Step 2 — Remove Punctuation**
```python
import string
text = text.translate(str.maketrans('', '', string.punctuation))

# Before: "free entry win a prize!!!"
# After:  "free entry win a prize"
```

`string.punctuation` = all punctuation characters: `!"#$%&'()*+,-./:;<=>?@[\]^_{|}~`

`str.maketrans('', '', string.punctuation)` creates a translation table that maps every punctuation character to "delete".

`.translate(table)` applies that table to the text — like bulk find-and-replace.

**Step 3 — Remove Stopwords**
```python
from nltk.corpus import stopwords

stop_words = set(stopwords.words('english'))
words = text.split()
words = [w for w in words if w not in stop_words]
text  = ' '.join(words)

# Removes: "i", "me", "the", "a", "an", "is", "to", "in" etc.
# Before: "free entry in a competition to win prize"
# After:  "free entry competition win prize"
```

**Why `set()` instead of list?**
```python
# Slow (list) — checks one by one, O(n)
word in ['i', 'me', 'the', 'a' ...]

# Fast (set) — instant lookup, O(1)
word in {'i', 'me', 'the', 'a' ...}
```

**List comprehension explained:**
```python
words = [w for w in words if w not in stop_words]

# Same as:
result = []
for w in words:
    if w not in stop_words:
        result.append(w)
words = result
```

**`' '.join(words)`** converts list back to string:
```python
["free", "entry", "win"] → "free entry win"
```

### Full Example
```
Original:  "FREE entry in 2 a wkly comp to win FA Cup final tkts 21st May 2005!!!"
Lowercase: "free entry in 2 a wkly comp to win fa cup final tkts 21st may 2005!!!"
No punct:  "free entry in 2 a wkly comp to win fa cup final tkts 21st may 2005"
No stops:  "free entry 2 wkly comp win fa cup final tkts 21st may 2005"
```

Key spam words preserved: `free`, `win`, `comp` ✅

---

## 5. TF-IDF Vectorization

### The Core Problem
Machine learning models only understand numbers. They can't read words. TF-IDF converts text into numbers.

### Approach 1 — Bag of Words (naive)
Count how many times each word appears:

```
Vocabulary: [free, entry, win, hello, meeting]

Spam msg:  [2,    1,     3,   0,     0    ]
Ham msg:   [0,    0,     0,   1,     1    ]
```

**Problem:** Common words that appear everywhere get unfairly high counts even if they're not meaningful.

### Approach 2 — TF-IDF (better)

**TF = Term Frequency**
How often a word appears in THIS specific message:
```
"free" appears 2 times in 10 word message
TF = 2/10 = 0.2
```

**IDF = Inverse Document Frequency**
How rare is this word across ALL messages:
```
"free" appears in 100 of 5000 messages → common → low IDF
"jackpot" appears in 5 of 5000 messages → rare → high IDF

IDF = log(total_messages / messages_containing_word)
```

**TF-IDF = TF × IDF**
```
Common word "the"      → high TF × low IDF  = low score  (not important)
Rare word "jackpot"    → high TF × high IDF = high score (very important)
```

Words that are **distinctive to a specific message** get the highest scores.

### Implementation

```python
from sklearn.feature_extraction.text import TfidfVectorizer

tfidf = TfidfVectorizer(max_features=3000)

# Fit on train (learn vocabulary + IDF scores)
# Transform train (convert to numbers)
X_train_tfidf = tfidf.fit_transform(X_train)

# Only transform test (apply same vocabulary)
X_test_tfidf = tfidf.transform(X_test)
```

**`max_features=3000`** — keeps only top 3000 most frequent words. Rare words (typos, names) add noise not signal.

**Output shape: `(4457, 3000)`**
```
4457 = number of training messages
3000 = number of words in vocabulary

Each row = one message as 3000 TF-IDF scores
Most values are 0.0 (message doesn't contain most words)
This is called a SPARSE MATRIX
```

**Why fit only on training data?**
Same rule as StandardScaler — test set represents future unseen data. If you fit on test data, you learn its vocabulary. In real life, new emails will contain words you've never seen. The model must work with only what it learned from training.

Unknown words in test/production → simply ignored (score = 0).

---

## 6. Classification Models

### Logistic Regression

**How it works:**
Despite the name, it's a **classification** algorithm. It calculates the probability that a message belongs to each class using the sigmoid function:

```
probability = 1 / (1 + e^(-z))
where z = w1×feature1 + w2×feature2 + ... + intercept
```

Output is always between 0 and 1 — perfect for probability.

```
z very negative → probability ≈ 0 (ham)
z very positive → probability ≈ 1 (spam)
z near zero    → probability ≈ 0.5 (uncertain)
```

**Why it works well on text:**
TF-IDF produces high-dimensional sparse data (3000 features, mostly zeros). Logistic Regression handles this efficiently.

**Result:** Accuracy 96.7%, F1 0.8593

---

### Naive Bayes (MultinomialNB)

**How it works:**
Based on **Bayes' Theorem** from probability theory. Calculates the probability of spam given the words in the message:

```
P(spam | words) = P(words | spam) × P(spam) / P(words)
```

In plain English:
> "Given that this message contains the word FREE — how likely is it to be spam, based on how often FREE appears in spam messages in my training data?"

**The "Naive" assumption:**
It assumes every word is **independent** of every other word. In reality, words are related ("win" and "prize" often appear together), but this simplification works surprisingly well for text.

**Why Multinomial?**
Multinomial Naive Bayes is specifically designed for **count data** (word frequencies) — perfect for TF-IDF vectors.

**Why it beats Logistic Regression here:**
- Designed specifically for text
- Works well even with small amounts of training data
- The independence assumption, while wrong, doesn't hurt much in practice

**Result:** Accuracy 97.9%, F1 0.9124, Perfect Precision 1.0

---

### Model Comparison

```
                 Model  Accuracy  Precision  Recall    F1
Logistic Regression      0.9668     0.9912  0.7584  0.8593
Naive Bayes              0.9785     1.0000  0.8389  0.9124
```

**Naive Bayes wins** on every metric. Most importantly:
- **Precision = 1.0** → zero legitimate emails sent to spam folder
- **Recall = 0.84** → catches 84% of all spam

---

## 7. Evaluation Metrics for Classification

### Why Not Just Use Accuracy?

With 87% ham and 13% spam, a model predicting "ham" for everything scores 87% accuracy while being completely useless. Accuracy hides this problem on imbalanced datasets.

### The 4 Possible Outcomes

```
                    Actual: Ham      Actual: Spam
Predicted: Ham  →  True Negative    False Negative
Predicted: Spam →  False Positive   True Positive
```

| Term | Meaning | Spam Example |
|---|---|---|
| True Positive (TP) | Predicted spam, was spam | Correctly caught spam ✅ |
| True Negative (TN) | Predicted ham, was ham | Correctly cleared ham ✅ |
| False Positive (FP) | Predicted spam, was ham | Legit email in spam folder ❌ |
| False Negative (FN) | Predicted ham, was spam | Spam reached inbox ❌ |

### Precision
**"When you say spam, how often are you right?"**

```
Precision = TP / (TP + FP)
```

Of all messages the model **labelled as spam** — what % were actually spam?

```
Naive Bayes Precision = 1.0
→ Every email it flagged as spam WAS spam
→ Zero legitimate emails sent to spam folder
```

High precision = model is conservative — only flags something when very sure.

### Recall
**"Of all actual spam, how much did you catch?"**

```
Recall = TP / (TP + FN)
```

Of all messages that **were actually spam** — what % did the model catch?

```
Naive Bayes Recall = 0.8389
→ Caught 84% of all spam
→ 16% of spam slipped through to inbox
```

High recall = model is aggressive — catches most spam, even at risk of some false alarms.

### F1 Score
**The balance between Precision and Recall**

```
F1 = 2 × (Precision × Recall) / (Precision + Recall)
```

Harmonic mean — penalizes extreme imbalance between Precision and Recall.

```
P=1.0, R=0.0  → F1 = 0.0   (useless — catches nothing)
P=1.0, R=0.84 → F1 = 0.91  (excellent)
P=0.5, R=0.5  → F1 = 0.5   (mediocre)
```

Use F1 when you want ONE number that fairly represents overall classification performance.

---

## 8. Confusion Matrix

### What is it?
A table showing exactly where the model made correct and incorrect predictions.

```python
from sklearn.metrics import confusion_matrix
import seaborn as sns

cm = confusion_matrix(y_test, y_pred)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=['Ham', 'Spam'],
            yticklabels=['Ham', 'Spam'])
```

### Reading Our Results

**Naive Bayes:**
```
                Predicted Ham    Predicted Spam
Actual Ham   →      966               0
Actual Spam  →       24             125
```

- **966** — Correctly identified ham ✅
- **0** — Zero ham emails sent to spam folder ✅ (Perfect Precision)
- **24** — Spam messages that reached inbox ❌
- **125** — Spam correctly caught ✅

**Logistic Regression:**
```
                Predicted Ham    Predicted Spam
Actual Ham   →      965               1
Actual Spam  →       36             113
```

- **1** — One legitimate email wrongly flagged ❌
- **36** — More spam slipped through than Naive Bayes ❌

**Naive Bayes is clearly better** — fewer mistakes in both directions.

---

## 9. Precision vs Recall Tradeoff

### The Fundamental Tension

You cannot maximize both Precision and Recall simultaneously:

**Be strict (high Precision, low Recall):**
```
Only flag something when 100% sure it's spam
→ Precision goes UP (never wrong when you flag)
→ Recall goes DOWN (miss spam you weren't sure about)
```

**Be loose (high Recall, low Precision):**
```
Flag everything that looks remotely suspicious
→ Recall goes UP (catch almost all spam)
→ Precision goes DOWN (legitimate emails get flagged)
```

### Which Matters More?

**For spam detection:**
- False Positive (ham → spam folder) = very annoying, could miss important emails
- False Negative (spam → inbox) = mildly annoying

→ **Precision matters more** for spam. Naive Bayes is the right choice.

**For cancer detection:**
- False Negative (cancer → missed) = potentially fatal
- False Positive (no cancer → unnecessary treatment) = costly but not fatal

→ **Recall matters more** for medical diagnosis.

### Confidence Score Interpretation

```
99% spam confidence  → Words strongly tied to spam in training data
80% spam confidence  → Some signal but not overwhelming
50% spam confidence  → Model genuinely uncertain — gray area
1%  spam confidence  → Clearly ham
```

---

## 10. Real World Limitations

### What Our Model Does Well
- Obvious spam with classic keywords (FREE, WIN, PRIZE, phone numbers)
- Normal conversational messages
- Messages containing known spam phone numbers (0800, 0870)

### What Our Model Struggles With

**Phishing emails (22% spam confidence):**
```
"Your account needs verification. Confirm details to avoid suspension."
```
Deliberately avoids spam keywords. Sounds like a legitimate service email.
Our keyword-based model has no way to detect this.

**Marketing emails (50% spam confidence):**
```
"Exclusive deal! 50% off this weekend only."
```
Genuinely ambiguous — legitimate marketing and spam use similar language.
Model sits on the fence at ~50%.

**Fake delivery notifications (47% spam confidence):**
```
"Your parcel could not be delivered. Reschedule at track-delivery.com"
```
Legitimate notifications and scam notifications use identical language.
Model can't distinguish without analyzing the URL.

### What Production Spam Filters Add

| Signal | What it catches |
|---|---|
| Word patterns (TF-IDF) | Obvious keyword spam |
| Sender reputation | Known spam domains/IPs |
| Link analysis | Suspicious/fake URLs |
| Sending behavior | Bulk sending patterns |
| User feedback | "Mark as spam" data |
| Deep learning (BERT) | Subtle phishing, context understanding |
| Header analysis | Spoofed sender addresses |

This is why Gmail catches phishing emails that our model misses at 22% confidence.

---

## 11. Key Takeaways

### Concepts to Remember Forever

**1. Classification predicts categories, Regression predicts numbers**
Same ML workflow, different algorithms and metrics.

**2. Accuracy is misleading on imbalanced datasets**
Always check Precision, Recall, F1 alongside accuracy. An 87% accurate spam filter that catches zero spam is useless.

**3. Precision = quality of positive predictions**
"When you say spam, how often are you right?"
High precision = few false alarms.

**4. Recall = coverage of actual positives**
"Of all actual spam, how much did you catch?"
High recall = few missed spam.

**5. F1 balances Precision and Recall**
Use when you need one number that fairly represents both.

**6. Which matters more depends on the problem**
Spam → Precision (don't lose important emails)
Cancer detection → Recall (don't miss a diagnosis)

**7. TF-IDF gives high scores to distinctive words**
Rare words that appear in few documents but frequently in this one get the highest scores. Common words like "the" score near zero.

**8. Always fit vectorizer only on training data**
Same rule as StandardScaler — never let future data influence your preprocessing.

**9. Naive Bayes works surprisingly well on text**
Despite its naive independence assumption, it outperforms Logistic Regression on many text classification tasks — especially with limited data.

**10. Keyword models have a ceiling**
TF-IDF based models can't understand context, intent, or meaning. Phishing emails deliberately exploit this. Production systems need multiple signals beyond just words.

---

## 📈 What's Next — Project 3

**Customer Segmentation** — your first **unsupervised learning** project:
- No labels — model finds patterns on its own
- K-Means Clustering
- Elbow method for choosing number of clusters
- PCA for visualizing high-dimensional clusters
- Business interpretation of customer segments

Key difference from Projects 1 and 2:
```
Supervised (P1, P2):    Data has labels → model learns to predict them
Unsupervised (P3):      No labels → model discovers hidden structure
```

---

*Notes compiled during hands-on project building — every concept here was learned by doing, not just reading.*
