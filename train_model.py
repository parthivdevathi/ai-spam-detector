
import pandas as pd
import pickle
import os

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# Project folder
folder = os.path.dirname(os.path.abspath(__file__))

# Load dataset
data = pd.read_csv(os.path.join(folder, "sms_dataset.csv"))

print("Dataset loaded:", len(data), "messages")

# Prepare data
X = data["message"].astype(str)
y = data["label"].str.strip().str.lower()

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Convert text into numerical features
vectorizer = TfidfVectorizer(
    stop_words="english",
    lowercase=True
)

X_train_vector = vectorizer.fit_transform(X_train)
X_test_vector = vectorizer.transform(X_test)

# Train AI model
model = MultinomialNB()
model.fit(X_train_vector, y_train)

# Evaluate model
predictions = model.predict(X_test_vector)

print("\nMODEL ACCURACY:",
      round(accuracy_score(y_test, predictions) * 100, 2), "%")

print("\nCLASSIFICATION REPORT:")
print(classification_report(y_test, predictions))

print("\nCONFUSION MATRIX:")
print(confusion_matrix(y_test, predictions))

# Save model and vectorizer
with open(os.path.join(folder, "spam_model.pkl"), "wb") as f:
    pickle.dump(model, f)

with open(os.path.join(folder, "vectorizer.pkl"), "wb") as f:
    pickle.dump(vectorizer, f)

print("\nNEXUS AI MODEL TRAINED SUCCESSFULLY!")
