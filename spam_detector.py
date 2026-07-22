import pandas as pd

# The file is tab-separated, with no header row
df = pd.read_csv("SMSSpamCollection", sep="\t", header=None, names=["label", "message"])

print(df.shape)        # how many rows, columns
print(df.head())       # first 5 rows
print(df["label"].value_counts())   # how many ham vs spam

import re
import string
from nltk.corpus import stopwords

STOPWORDS = set(stopwords.words("english"))

def clean_text(text):
    text = text.lower()                                    # lowercase
    text = re.sub(r"\d+", " ", text)                        # remove numbers
    text = text.translate(str.maketrans("", "", string.punctuation))  # remove punctuation
    tokens = text.split()                                   # simple tokenization
    tokens = [t for t in tokens if t not in STOPWORDS]       # remove stopwords
    return " ".join(tokens)

df["clean_message"] = df["message"].apply(clean_text)

print(df[["message", "clean_message"]].head())

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer

# Turn labels into 0/1 instead of "ham"/"spam"
df["label_num"] = df["label"].map({"ham": 0, "spam": 1})

X = df["clean_message"]
y = df["label_num"]

# Split into training data (80%) and testing data (20%)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Convert text into TF-IDF numeric vectors
tfidf = TfidfVectorizer(max_features=3000)
X_train_tfidf = tfidf.fit_transform(X_train)
X_test_tfidf = tfidf.transform(X_test)

print("Training data shape:", X_train_tfidf.shape)
print("Testing data shape:", X_test_tfidf.shape)

from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

# ---- Naive Bayes ----
nb_model = MultinomialNB()
nb_model.fit(X_train_tfidf, y_train)
nb_preds = nb_model.predict(X_test_tfidf)

print("=== Naive Bayes ===")
print("Accuracy :", accuracy_score(y_test, nb_preds))
print("Precision:", precision_score(y_test, nb_preds))
print("Recall   :", recall_score(y_test, nb_preds))
print("F1 Score :", f1_score(y_test, nb_preds))

# ---- Logistic Regression ----
lr_model = LogisticRegression(max_iter=1000, class_weight="balanced")
lr_model.fit(X_train_tfidf, y_train)
lr_preds = lr_model.predict(X_test_tfidf)

print("\n=== Logistic Regression ===")
print("Accuracy :", accuracy_score(y_test, lr_preds))
print("Precision:", precision_score(y_test, lr_preds))
print("Recall   :", recall_score(y_test, lr_preds))
print("F1 Score :", f1_score(y_test, lr_preds))

def predict_message(text, model=lr_model):
    cleaned = clean_text(text)
    vector = tfidf.transform([cleaned])
    prediction = model.predict(vector)[0]
    return "SPAM" if prediction == 1 else "HAM"

# Try it out
test_messages = [
    "Congratulations! You've won a $1000 gift card. Click here to claim now!",
    "Hey, are we still meeting for lunch tomorrow?",
    "URGENT: Your account has been suspended. Verify immediately.",
    "Can you send me the report before 5pm?",
]

for msg in test_messages:
    print(f"[{predict_message(msg)}] {msg}")

from sklearn.metrics import confusion_matrix
import matplotlib.pyplot as plt

cm = confusion_matrix(y_test, lr_preds)
print("Confusion Matrix:\n", cm)

fig, ax = plt.subplots(figsize=(5, 5))
ax.imshow(cm, cmap="Blues")

labels = ["ham", "spam"]
ax.set_xticks([0, 1])
ax.set_yticks([0, 1])
ax.set_xticklabels(labels)
ax.set_yticklabels(labels)
ax.set_xlabel("Predicted")
ax.set_ylabel("Actual")
ax.set_title("Confusion Matrix - Logistic Regression")

# write the numbers on top of each cell
for i in range(2):
    for j in range(2):
        ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=14)

plt.tight_layout()
plt.savefig("confusion_matrix.png", dpi=150)
plt.show()