import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
import pickle

print("Loading dataset...")
train_df = pd.read_parquet("train-00000-of-00001.parquet")
test_df  = pd.read_parquet("test-00000-of-00001.parquet")

X_train, y_train = train_df["text"].tolist(), train_df["label"].tolist()
X_test,  y_test  = test_df["text"].tolist(),  test_df["label"].tolist()

print("Vectorizing...")
vectorizer = TfidfVectorizer(max_features=50000, ngram_range=(1, 2), stop_words="english")
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec  = vectorizer.transform(X_test)

print("Training...")
model = LogisticRegression(max_iter=1000, C=1.0)
model.fit(X_train_vec, y_train)

preds = model.predict(X_test_vec)
print(f"\nAccuracy: {accuracy_score(y_test, preds):.4f}")
print(classification_report(y_test, preds, target_names=["Negative", "Positive"]))

with open("model.pkl", "wb") as f:
    pickle.dump(model, f)
with open("vectorizer.pkl", "wb") as f:
    pickle.dump(vectorizer, f)

print("\nSaved model.pkl and vectorizer.pkl")