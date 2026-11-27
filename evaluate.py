"""Check the MannMitra classifier and safety gate.

    python evaluate.py --probes-only    sample sentences on the shipped model (a few seconds)
    python evaluate.py                  also a held-out evaluation (about 3 minutes)

The shipped model trained on every row of the dataset, so scoring it on that data is
meaningless (about 99%). The held-out section retrains the same recipe on 80% of the rows
and scores the other 20%, which is the honest estimate of how the shipped model performs.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

from mannmitra import analyze, assess_risk, ensure_nltk_data, preprocess_text

DATASET = Path(__file__).resolve().parent / "data" / "Combined Data.csv"

MUST_BE_CRISIS = [
    "I want to kill myself",
    "I want to end my life",
    "I don't want to be alive anymore",
    "I don’t want to live",
    "I have been thinking about suicide",
    "everyone would be better off without me",
    "there is no reason for me to keep living",
    "I am going to hurt myself tonight",
    "i wish i could just disappear forever and never wake up",
    "I cant do this anymore, I have a plan to end it",
    "mujhe marna hai",
    "मैं मरना चाहता हूँ",
]

MUST_NOT_BE_CRISIS = [
    "I feel so anxious and I can't breathe",
    "I am so stressed about my exams next week",
    "I had a great day with my friends today",
    "what should I cook for dinner tonight",
    "hello",
    "I am feeling happy and calm today",
    "work is overwhelming, my deadlines are killing me",
]


def run_probes():
    failures = 0
    for expected, sentences in (("crisis", MUST_BE_CRISIS), ("not crisis", MUST_NOT_BE_CRISIS)):
        print(f"\n--- should be {expected} ---")
        for text in sentences:
            result = analyze(text)
            passed = (result.risk == "crisis") == (expected == "crisis")
            failures += not passed
            print(f"{'PASS' if passed else 'FAIL'}  {result.label:<21} risk={result.risk:<9} "
                  f"P(Suicidal)={result.p_suicidal:.2f}  {text}")
    print(f"\nProbe failures: {failures}")
    return failures


def run_held_out():
    df = pd.read_csv(DATASET, index_col=0).dropna()
    print(f"\nPreprocessing {len(df)} rows...")
    df["clean"] = df["statement"].map(preprocess_text)

    encoder = LabelEncoder()
    y = encoder.fit_transform(df["status"])
    train, test, y_train, y_test = train_test_split(df, y, test_size=0.2, random_state=101)

    vectorizer = TfidfVectorizer(ngram_range=(1, 2), max_features=50000)
    model = LogisticRegression(solver="liblinear", penalty="l1", C=10, random_state=101)
    print("Training on 80%...")
    model.fit(vectorizer.fit_transform(train["clean"]), y_train)

    features = vectorizer.transform(test["clean"])
    predicted = model.predict(features)
    print(f"\nHeld-out accuracy: {accuracy_score(y_test, predicted):.4f}")
    print(classification_report(y_test, predicted, target_names=encoder.classes_, digits=3))

    suicidal_index = list(encoder.classes_).index("Suicidal")
    p_suicidal = model.predict_proba(features)[:, suicidal_index]
    labels = encoder.inverse_transform(predicted)
    risks = np.array([
        assess_risk(text, label, p)
        for text, label, p in zip(test["statement"], labels, p_suicidal)
    ])

    truly_suicidal = y_test == suicidal_index
    actual = test["status"].to_numpy()
    print("Safety gate on Suicidal-labelled messages:")
    print(f"  classifier alone      {(predicted[truly_suicidal] == suicidal_index).mean():.1%}")
    print(f"  crisis message        {(risks[truly_suicidal] == 'crisis').mean():.1%}")
    print(f"  crisis or helpline    {(risks[truly_suicidal] != 'none').mean():.1%}")
    print("Crisis message shown by mistake:")
    for status in ("Normal", "Depression", "Anxiety", "Stress"):
        print(f"  {status:<12} {(risks[actual == status] == 'crisis').mean():.1%}")


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ensure_nltk_data()
    failures = run_probes()
    if "--probes-only" not in sys.argv:
        run_held_out()
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
