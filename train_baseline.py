"""
Baseline de análise de sentimentos: TF-IDF + modelos lineares.

Lê data/processed/hotel_reviews_sentiment.csv, separa treino/validação/teste
(estratificado), limita o nº de exemplos por classe no treino (o dataset é
enorme e muito desequilibrado), escolhe o C na validação (macro-F1) e avalia
no teste.

O TF-IDF é ajustado UMA vez e reutilizado em todos os modelos, sem
processos paralelos, para caber na memória com milhões de reviews.

Uso:
    python train_baseline.py                          # 3 classes
    python train_baseline.py --binary                 # só neg vs pos
    python train_baseline.py --max-per-class 30000    # treino mais pequeno
    python train_baseline.py --quick                  # sem procurar o C

Saídas (em results/baseline[_binary]/ e models/):
    metrics.json, classification_report.txt, confusion_matrix.png,
    top_features.txt, errors_sample.csv, modelo .joblib
"""
import argparse
import json
import re
import time
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer, strip_accents_unicode
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score,
                             classification_report, confusion_matrix, f1_score)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

BASE_DIR = Path(__file__).resolve().parent
DATA_FILE = BASE_DIR / "data" / "processed" / "hotel_reviews_sentiment.csv"
RESULTS_DIR = BASE_DIR / "results"
MODELS_DIR = BASE_DIR / "models"
SEED = 42


# ---------------------------------------------------------------------------
# Pré-processamento
# ---------------------------------------------------------------------------
# Não removemos stopwords: palavras como "not", "no", "never" mudam o
# sentimento ("not clean"). Os bigramas do TF-IDF aproveitam-nas.
_URL = re.compile(r"https?://\S+|www\.\S+")
_NUM = re.compile(r"\d+([.,]\d+)?")
_REPEAT = re.compile(r"(.)\1{2,}")          # "sooooo" -> "soo"
_NT = re.compile(r"n't\b")                  # "didn't" -> "did not"


def preprocess(text: str) -> str:
    t = strip_accents_unicode(str(text).lower())
    t = _URL.sub(" ", t)
    t = _NT.sub(" not", t)
    t = _NUM.sub(" 0 ", t)
    t = _REPEAT.sub(r"\1\1", t)
    return t


# ---------------------------------------------------------------------------
# Dados
# ---------------------------------------------------------------------------
def load_data(binary: bool):
    if not DATA_FILE.exists():
        raise SystemExit(f"Não encontrei {DATA_FILE}. Corre primeiro o data_processing.py")
    # só as colunas necessárias, tudo como texto: poupa muita memória
    df = pd.read_csv(DATA_FILE, usecols=["text", "label", "source", "rating"],
                     dtype={"text": str, "label": str, "source": str},
                     low_memory=False)
    df = df[df["text"].notna()].copy()
    if binary:
        df = df[df["label"] != "neutral"].copy()
    return df


def stratified_cap(df: pd.DataFrame, n: int, by: str, seed: int = SEED) -> pd.DataFrame:
    """No máximo n linhas por valor de `by` (amostra aleatória)."""
    if not n:
        return df
    idx = []
    for _, g in df.groupby(by):
        idx.extend(g.sample(min(len(g), n), random_state=seed).index)
    return df.loc[idx].sample(frac=1, random_state=seed)  # baralha


def split(df: pd.DataFrame, max_test: int):
    # estratifica por classe + fonte (com fallback para combinações raras)
    strat = df["label"] + "_" + df["source"]
    counts = strat.value_counts()
    strat = strat.where(strat.map(counts) >= 10, df["label"])
    rest, test = train_test_split(df, test_size=0.15, random_state=SEED, stratify=strat)
    strat_rest = strat.loc[rest.index]
    train, val = train_test_split(rest, test_size=0.15 / 0.85, random_state=SEED,
                                  stratify=strat_rest)
    # validação e teste mantêm a distribuição real, mas limitados em tamanho
    if max_test and len(test) > max_test:
        test = test.sample(max_test, random_state=SEED)
    if max_test and len(val) > max_test:
        val = val.sample(max_test, random_state=SEED)
    return train, val, test


# ---------------------------------------------------------------------------
# Modelos
# ---------------------------------------------------------------------------
def make_vectorizer(max_features: int) -> TfidfVectorizer:
    return TfidfVectorizer(
        preprocessor=preprocess,
        ngram_range=(1, 2),
        min_df=3,
        max_df=0.95,
        max_features=max_features,
        sublinear_tf=True,
        token_pattern=r"(?u)\b\w+\b",   # mantém palavras de 1 letra
        dtype=np.float32,
    )


MODELS = {
    "logreg": (lambda C: LogisticRegression(C=C, class_weight="balanced",
                                            max_iter=2000, random_state=SEED),
               [0.5, 2.0, 8.0]),
    "linearsvc": (lambda C: LinearSVC(C=C, class_weight="balanced", random_state=SEED),
                  [0.1, 0.5, 2.0]),
}


def top_features(pipe: Pipeline, n: int = 25) -> str:
    vec, clf = pipe.named_steps["tfidf"], pipe.named_steps["clf"]
    names = np.array(vec.get_feature_names_out())
    coef = clf.coef_
    classes = clf.classes_
    lines = []
    if coef.shape[0] == 1:  # binário: uma só linha de coeficientes
        order = np.argsort(coef[0])
        lines.append(f"## {classes[0]}\n  " + ", ".join(names[order[:n]]))
        lines.append(f"## {classes[1]}\n  " + ", ".join(names[order[-n:][::-1]]))
    else:
        for i, c in enumerate(classes):
            order = np.argsort(coef[i])[::-1][:n]
            lines.append(f"## {c}\n  " + ", ".join(names[order]))
    return "\n\n".join(lines)


def plot_confusion(y_true, y_pred, labels, path: Path, title: str):
    cm = confusion_matrix(y_true, y_pred, labels=labels, normalize="true")
    fig, ax = plt.subplots(figsize=(5, 4.5))
    ConfusionMatrixDisplay(cm, display_labels=labels).plot(
        ax=ax, cmap="Blues", values_format=".2f", colorbar=False)
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--binary", action="store_true", help="só negative vs positive")
    ap.add_argument("--quick", action="store_true", help="não procura o melhor C")
    ap.add_argument("--max-per-class", type=int, default=60_000,
                    help="máx. de exemplos de treino por classe (0 = sem limite)")
    ap.add_argument("--max-test", type=int, default=100_000,
                    help="máx. de exemplos na validação e no teste (0 = sem limite)")
    ap.add_argument("--max-features", type=int, default=150_000)
    args = ap.parse_args()

    tag = "baseline_binary" if args.binary else "baseline"
    out = RESULTS_DIR / tag
    out.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(exist_ok=True)

    df = load_data(args.binary)
    labels = ["negative", "positive"] if args.binary else ["negative", "neutral", "positive"]
    print(f"Total: {len(df):,} reviews")
    print(pd.crosstab(df["source"], df["label"], margins=True), "\n")

    train_df, val_df, test_df = split(df, args.max_test)
    del df
    train_df = stratified_cap(train_df, args.max_per_class, "label")
    print(f"Treino: {len(train_df):,} | Validação: {len(val_df):,} | Teste: {len(test_df):,}")
    print("Treino por classe:", train_df["label"].value_counts().to_dict(), "\n")

    t0 = time.time()
    vec = make_vectorizer(args.max_features)
    X_tr = vec.fit_transform(train_df["text"])
    X_va = vec.transform(val_df["text"])
    X_te = vec.transform(test_df["text"])
    y_tr, y_va, y_te = train_df["label"].values, val_df["label"].values, test_df["label"].values
    print(f"TF-IDF: {X_tr.shape[1]:,} features ({time.time() - t0:.0f}s)\n")

    results, best_models = {}, {}
    for name, (make, grid) in MODELS.items():
        grid = grid[1:2] if args.quick else grid
        best = None
        for C in grid:
            t1 = time.time()
            clf = make(C).fit(X_tr, y_tr)
            f1v = f1_score(y_va, clf.predict(X_va), average="macro")
            print(f"  {name:10s} C={C:<4} macro-F1 validação = {f1v:.4f} ({time.time() - t1:.0f}s)")
            if best is None or f1v > best[1]:
                best = (C, f1v, clf)
        C, f1v, clf = best
        pred = clf.predict(X_te)
        results[name] = {
            "best_C": C,
            "val_macro_f1": round(f1v, 4),
            "test_macro_f1": round(f1_score(y_te, pred, average="macro"), 4),
            "test_accuracy": round(accuracy_score(y_te, pred), 4),
        }
        best_models[name] = (clf, pred)
        print(f"{name:10s} -> teste macro-F1 = {results[name]['test_macro_f1']:.4f} "
              f"| accuracy = {results[name]['test_accuracy']:.4f}\n")

    majority = pd.Series(y_tr).value_counts().idxmax()
    results["majority_class"] = {
        "test_macro_f1": round(f1_score(y_te, [majority] * len(y_te), average="macro"), 4),
        "test_accuracy": round(accuracy_score(y_te, [majority] * len(y_te)), 4),
    }
    results["setup"] = {"train": len(train_df), "val": len(val_df), "test": len(test_df),
                        "max_per_class": args.max_per_class,
                        "n_features": int(X_tr.shape[1])}

    best = max(best_models, key=lambda k: results[k]["val_macro_f1"])
    clf, pred = best_models[best]
    model = Pipeline([("tfidf", vec), ("clf", clf)])
    print(f"Melhor modelo (pela validação): {best}\n")

    report = classification_report(y_te, pred, labels=labels, digits=3)
    per_source = []
    for src, g in test_df.assign(pred=pred).groupby("source"):
        per_source.append(
            f"{src} (n={len(g):,}): macro-F1 = "
            f"{f1_score(g['label'], g['pred'], average='macro', zero_division=0):.3f}, "
            f"accuracy = {accuracy_score(g['label'], g['pred']):.3f}")
    print(report)
    print("Por fonte:\n  " + "\n  ".join(per_source))

    (out / "classification_report.txt").write_text(
        f"Modelo: {best}\n\n{report}\nPor fonte:\n  " + "\n  ".join(per_source),
        encoding="utf-8")
    (out / "metrics.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    (out / "top_features.txt").write_text(top_features(model), encoding="utf-8")
    plot_confusion(y_te, pred, labels, out / "confusion_matrix.png",
                   f"{best} (normalizada por linha)")

    errors = test_df.assign(pred=pred)
    errors = errors[errors["label"] != errors["pred"]]
    errors[["source", "rating", "label", "pred", "text"]].sample(
        min(200, len(errors)), random_state=SEED).to_csv(
        out / "errors_sample.csv", index=False, encoding="utf-8")

    joblib.dump(model, MODELS_DIR / f"{tag}_{best}.joblib")
    print(f"\nResultados em: {out}\nModelo em: {MODELS_DIR / f'{tag}_{best}.joblib'}")


if __name__ == "__main__":
    main()