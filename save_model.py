"""
One-time script: trains the AI detection model and saves it to disk.
Run this once before starting the web server.
"""

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import joblib
import os

# -----------------------
# 1. Load dataset
# -----------------------
print("Loading dataset...")
df = pd.read_csv("AI_Human.csv")
df = df[["text", "generated"]]
df = df.dropna()

X = df["text"]
y = df["generated"]

# -----------------------
# 2. Train/test split
# -----------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# -----------------------
# 3. Build model pipeline
# -----------------------
model = Pipeline([
    ("tfidf", TfidfVectorizer(
        stop_words="english",
        max_features=50000,
        ngram_range=(1, 2)
    )),
    ("svm", LinearSVC())
])

# -----------------------
# 4. Train model
# -----------------------
print("Training model...")
model.fit(X_train, y_train)

# -----------------------
# 5. Evaluate
# -----------------------
y_pred = model.predict(X_test)
print(f"\nAccuracy: {accuracy_score(y_test, y_pred):.4f}")
print("\nClassification Report:\n")
print(classification_report(y_test, y_pred))
print("\nConfusion Matrix:\n")
print(confusion_matrix(y_test, y_pred))

# -----------------------
# 6. Save model to disk
# -----------------------
output_path = "ai_detector_model.pkl"
joblib.dump(model, output_path)
print(f"\nModel saved to {os.path.abspath(output_path)}")
print(f"File size: {os.path.getsize(output_path) / (1024*1024):.1f} MB")
