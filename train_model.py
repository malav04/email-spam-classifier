import json
import pickle
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report, confusion_matrix

from preprocess import clean_text


def main():
    print("1. Dataset load ho raha hai...")
    df = pd.read_csv("dataset.csv")
    df.dropna(inplace=True)
    df.drop_duplicates(subset=["message"], inplace=True)

    df["label_num"] = df["label"].str.strip().str.lower().map({"ham": 0, "spam": 1})
    df.dropna(subset=["label_num"], inplace=True)
    df["label_num"] = df["label_num"].astype(int)

    df["cleaned_message"] = df["message"].apply(clean_text)

    total = len(df)
    spam_count = int((df["label_num"] == 1).sum())
    ham_count = int((df["label_num"] == 0).sum())
    print(f"Total unique emails: {total} (Fake/Spam: {spam_count}, Real/Ham: {ham_count})")

    X_train_text, X_test_text, y_train, y_test = train_test_split(
        df["cleaned_message"],
        df["label_num"],
        test_size=0.2,
        random_state=42,
        stratify=df["label_num"],
    )

    # Bigrams + Sublinear TF for much higher accuracy
    vectorizer = TfidfVectorizer(
        max_features=5000,
        ngram_range=(1, 2),
        sublinear_tf=True
    )
    X_train = vectorizer.fit_transform(X_train_text)
    X_test = vectorizer.transform(X_test_text)

    print("\n2. Models train ho rahe hain...")
    models = {
        "Multinomial Naive Bayes": MultinomialNB(alpha=0.5),
        "Logistic Regression": LogisticRegression(max_iter=1000, C=2.0),
    }

    best_name = None
    best_model = None
    best_acc = -1.0
    best_preds = None
    comparison = {}

    for name, mdl in models.items():
        mdl.fit(X_train, y_train)
        preds = mdl.predict(X_test)
        acc = accuracy_score(y_test, preds)
        prec = precision_score(y_test, preds)
        rec = recall_score(y_test, preds)
        f1 = f1_score(y_test, preds)
        comparison[name] = {
            "accuracy": round(acc * 100, 2),
            "precision": round(prec * 100, 2),
            "recall": round(rec * 100, 2),
            "f1": round(f1 * 100, 2),
        }
        print(f"  - {name}: Accuracy={acc*100:.2f}% | Precision={prec*100:.2f}% | Recall={rec*100:.2f}% | F1={f1*100:.2f}%")
        if acc > best_acc:
            best_acc = acc
            best_name = name
            best_model = mdl
            best_preds = preds

    print(f"\nSelected Best Model: {best_name} ({best_acc*100:.2f}%)")
    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, best_preds))
    print("\nClassification Report:")
    print(classification_report(y_test, best_preds, target_names=["Real Gmail (Ham)", "Fake/Spam Gmail"]))

    with open("model.pkl", "wb") as f:
        pickle.dump(best_model, f)

    with open("vectorizer.pkl", "wb") as f:
        pickle.dump(vectorizer, f)

    metrics_data = {
        "best_model": best_name,
        "accuracy": round(best_acc * 100, 2),
        "total_emails": total,
        "spam_emails": spam_count,
        "ham_emails": ham_count,
        "comparison": comparison,
    }
    with open("metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics_data, f, indent=2)

    print("\nSaved: model.pkl, vectorizer.pkl, metrics.json")


if __name__ == "__main__":
    main()
