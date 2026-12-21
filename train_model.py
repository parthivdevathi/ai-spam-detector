import pickle
from pathlib import Path

import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.svm import LinearSVC


PROJECT_DIR = Path(__file__).resolve().parent
RANDOM_STATE = 42
TEST_SIZE = 0.2


def load_dataset(path):
    data = pd.read_csv(path)
    required_columns = {"message", "label"}
    missing_columns = required_columns.difference(data.columns)
    if missing_columns:
        raise ValueError(f"Dataset is missing required columns: {', '.join(sorted(missing_columns))}")
    if data.empty:
        raise ValueError("Dataset is empty.")
    if data["message"].isna().any() or data["label"].isna().any():
        raise ValueError("Dataset contains empty messages or labels.")

    messages = data["message"].astype(str).str.strip()
    labels = data["label"].astype(str).str.strip().str.lower()
    if messages.eq("").any():
        raise ValueError("Dataset contains empty messages.")

    invalid_labels = sorted(set(labels).difference({"ham", "spam"}))
    if invalid_labels:
        raise ValueError(f"Dataset contains unsupported labels: {', '.join(invalid_labels)}")

    return messages, labels


def create_vectorizer():
    return TfidfVectorizer(
        stop_words="english",
        lowercase=True,
        ngram_range=(1, 2),
        min_df=2,
        sublinear_tf=True,
    )


def create_model():
    return CalibratedClassifierCV(
        estimator=LinearSVC(class_weight="balanced", random_state=RANDOM_STATE),
        cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE),
    )


def main():
    dataset_path = PROJECT_DIR / "sms_dataset.csv"
    messages, labels = load_dataset(dataset_path)
    print(f"Dataset loaded: {len(messages)} messages")

    # Keep repeated or case/whitespace-equivalent messages in a single split.
    groups = messages.str.casefold().str.split().str.join(" ")
    splitter = StratifiedGroupKFold(
        n_splits=round(1 / TEST_SIZE),
        shuffle=True,
        random_state=RANDOM_STATE,
    )
    train_indices, test_indices = next(splitter.split(messages, labels, groups))

    train_messages = messages.iloc[train_indices]
    test_messages = messages.iloc[test_indices]
    train_labels = labels.iloc[train_indices]
    test_labels = labels.iloc[test_indices]

    evaluation_vectorizer = create_vectorizer()
    train_vectors = evaluation_vectorizer.fit_transform(train_messages)
    test_vectors = evaluation_vectorizer.transform(test_messages)
    evaluation_model = create_model()
    evaluation_model.fit(train_vectors, train_labels)
    predictions = evaluation_model.predict(test_vectors)

    print(f"\nDuplicate-isolated holdout accuracy: {accuracy_score(test_labels, predictions) * 100:.2f}%")
    print("\nCLASSIFICATION REPORT:")
    print(classification_report(test_labels, predictions, labels=["ham", "spam"], zero_division=0))
    print("CONFUSION MATRIX (rows=true, columns=predicted; ham, spam):")
    print(confusion_matrix(test_labels, predictions, labels=["ham", "spam"]))

    # Train the deployed artifacts on all available labeled messages.
    vectorizer = create_vectorizer()
    all_vectors = vectorizer.fit_transform(messages)
    model = create_model()
    model.fit(all_vectors, labels)

    with (PROJECT_DIR / "spam_model.pkl").open("wb") as model_file:
        pickle.dump(model, model_file)
    with (PROJECT_DIR / "vectorizer.pkl").open("wb") as vectorizer_file:
        pickle.dump(vectorizer, vectorizer_file)

    print("\nNEXUS AI MODEL TRAINED SUCCESSFULLY!")


if __name__ == "__main__":
    main()
