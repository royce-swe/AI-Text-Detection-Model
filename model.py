import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import joblib

# -----------------------
# 1. Load dataset
# -----------------------
df = pd.read_csv("AI_Human.csv")

# Keep only needed columns (optional safety step)
df = df[["text", "generated"]]

# Drop missing values just in case
df = df.dropna()

X = df["text"]
y = df["generated"]

# -----------------------
# 2. Train/test split
# -----------------------
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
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
        ngram_range=(1, 2)  # words + word pairs
    )),
    ("svm", LinearSVC())
])

# -----------------------
# 4. Train model
# -----------------------
model.fit(X_train, y_train)

# -----------------------
# 5. Predict
# -----------------------
y_pred = model.predict(X_test)

# -----------------------
# 6. Evaluate
# -----------------------
print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n")
print(classification_report(y_test, y_pred))

print("\nConfusion Matrix:\n")
print(confusion_matrix(y_test, y_pred))

joblib.dump(model, "model.joblib")