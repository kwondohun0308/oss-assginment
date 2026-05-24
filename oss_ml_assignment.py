import argparse

from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def build_model(model_name):
    if model_name == "logreg":
        return make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=1000, random_state=42),
        )
    if model_name == "random_forest":
        return RandomForestClassifier(random_state=42)
    raise ValueError(f"Unsupported model: {model_name}")


def load_dataset(dataset_name):
    if dataset_name == "breast_cancer":
        return load_breast_cancer()
    raise ValueError(f"Unsupported dataset: {dataset_name}")


def main():
    parser = argparse.ArgumentParser(description="OSS machine learning assignment")
    parser.add_argument("--dataset", default="breast_cancer")
    parser.add_argument("--model", default="logreg", choices=["logreg", "random_forest"])
    args = parser.parse_args()

    data = load_dataset(args.dataset)
    X_train, X_test, y_train, y_test = train_test_split(
        data.data,
        data.target,
        test_size=0.2,
        random_state=42,
        stratify=data.target,
    )

    model = build_model(args.model)
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)
    accuracy = accuracy_score(y_test, predictions)

    print(f"Dataset: {args.dataset}")
    print(f"Model: {args.model}")
    print("Train/Test split: 80/20")
    print(f"Accuracy: {accuracy:.4f}")
    print("Confusion Matrix:")
    print(confusion_matrix(y_test, predictions))
    print("Classification Report:")
    print(classification_report(y_test, predictions, target_names=data.target_names))


if __name__ == "__main__":
    main()
