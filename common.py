"""
Código partilhado por todos os scripts de treino:
    - caminhos e configuração
    - pré-processamento
    - split treino/validação/teste (criado UMA vez e reutilizado por todos os
      modelos, para a comparação ser justa)
    - TF-IDF
    - avaliação: métricas, relatório, matriz de confusão, exemplos de erros
    - treino genérico de um modelo scikit-learn com escolha de hiperparâmetro
"""
import argparse
import json
import re
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer, strip_accents_unicode
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score,
                             classification_report, confusion_matrix, f1_score,
                             precision_recall_fscore_support)
from sklearn.model_selection import train_test_split

BASE_DIR = Path(__file__).resolve().parent
DATA_FILE = BASE_DIR / "data" / "processed" / "hotel_reviews_sentiment.csv"
SPLIT_FILE = BASE_DIR / "data" / "splits" / "split.csv"
RESULTS_DIR = BASE_DIR / "results"
MODELS_DIR = BASE_DIR / "models"
SEED = 42


def get_labels(binary: bool):
    return ["negative", "positive"] if binary else ["negative", "neutral", "positive"]


def results_dir(name: str, binary: bool) -> Path:
    d = RESULTS_DIR / ("binary" if binary else "3class") / name
    d.mkdir(parents=True, exist_ok=True)
    return d


# ---------------------------------------------------------------------------
# Argumentos comuns
# ---------------------------------------------------------------------------
def base_parser(description: str, max_per_class: int = 60_000) -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=description)
    ap.add_argument("--binary", action="store_true", help="só negative vs positive")
    ap.add_argument("--max-per-class", type=int, default=max_per_class,
                    help="máx. de exemplos de treino por classe (0 = sem limite)")
    ap.add_argument("--resplit", action="store_true",
                    help="recria o split (só se mudares o dataset processado)")
    return ap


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


def make_vectorizer(max_features: int = 150_000) -> TfidfVectorizer:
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


# ---------------------------------------------------------------------------
# Split
# ---------------------------------------------------------------------------
def _create_split(max_eval: int = 100_000):
    """70/15/15 estratificado por classe+fonte. Val e teste limitados a max_eval."""
    if not DATA_FILE.exists():
        raise SystemExit(f"Não encontrei {DATA_FILE}. Corre primeiro o data_processing.py")
    print("A criar o split (só acontece uma vez)...")
    df = pd.read_csv(DATA_FILE, usecols=["review_id", "label", "source", "text"],
                     dtype=str, low_memory=False)
    df = df[df["text"].notna()].drop(columns="text").drop_duplicates("review_id")
    strat = df["label"] + "_" + df["source"]
    strat = strat.where(strat.map(strat.value_counts()) >= 10, df["label"])
    rest, test = train_test_split(df, test_size=0.15, random_state=SEED, stratify=strat)
    train, val = train_test_split(rest, test_size=0.15 / 0.85, random_state=SEED,
                                  stratify=strat.loc[rest.index])
    if len(test) > max_eval:
        test = test.sample(max_eval, random_state=SEED)
    if len(val) > max_eval:
        val = val.sample(max_eval, random_state=SEED)
    split = pd.concat([train.assign(split="train"), val.assign(split="val"),
                       test.assign(split="test")])
    SPLIT_FILE.parent.mkdir(parents=True, exist_ok=True)
    split.to_csv(SPLIT_FILE, index=False)
    print(f"Split guardado em {SPLIT_FILE}: "
          f"{(split.split == 'train').sum():,} / {(split.split == 'val').sum():,} / "
          f"{(split.split == 'test').sum():,}\n")


def read_split(binary: bool, resplit: bool = False) -> pd.DataFrame:
    """Só os ids, labels e fontes (leve: não lê o texto)."""
    if resplit or not SPLIT_FILE.exists():
        _create_split()
    split = pd.read_csv(SPLIT_FILE, dtype=str)
    if binary:
        split = split[split["label"] != "neutral"]
    return split


def cap_per_class(df: pd.DataFrame, n: int) -> pd.DataFrame:
    """No máximo n linhas por classe (amostra aleatória reprodutível)."""
    if not n:
        return df
    idx = []
    for _, g in df.groupby("label"):
        idx.extend(g.sample(min(len(g), n), random_state=SEED).index)
    return df.loc[idx].sample(frac=1, random_state=SEED)


def load_splits(binary: bool, max_per_class: int, resplit: bool = False):
    """Devolve (train, val, test) com o texto. O treino é limitado por classe."""
    split = read_split(binary, resplit)
    df = pd.read_csv(DATA_FILE, usecols=["review_id", "text"], dtype=str, low_memory=False)
    df = split.merge(df.drop_duplicates("review_id"), on="review_id", how="inner")
    train = cap_per_class(df[df["split"] == "train"], max_per_class)
    val = df[df["split"] == "val"]
    test = df[df["split"] == "test"]
    print(f"Treino: {len(train):,} | Validação: {len(val):,} | Teste: {len(test):,}")
    print("Treino por classe:", train["label"].value_counts().to_dict(), "\n")
    return train, val, test


# ---------------------------------------------------------------------------
# Avaliação
# ---------------------------------------------------------------------------
def compute_metrics(y_true, y_pred, labels) -> dict:
    p, r, f, _ = precision_recall_fscore_support(y_true, y_pred, labels=labels,
                                                 zero_division=0)
    mp, mr, mf, _ = precision_recall_fscore_support(y_true, y_pred, labels=labels,
                                                    average="macro", zero_division=0)
    m = {"accuracy": accuracy_score(y_true, y_pred),
         "precision_macro": mp, "recall_macro": mr, "f1_macro": mf,
         "f1_weighted": f1_score(y_true, y_pred, average="weighted", zero_division=0)}
    for i, lab in enumerate(labels):
        m[f"precision_{lab}"], m[f"recall_{lab}"], m[f"f1_{lab}"] = p[i], r[i], f[i]
    return {k: float(v) for k, v in m.items()}


def plot_confusion(y_true, y_pred, labels, path: Path, title: str):
    cm = confusion_matrix(y_true, y_pred, labels=labels, normalize="true")
    fig, ax = plt.subplots(figsize=(5, 4.5))
    ConfusionMatrixDisplay(cm, display_labels=labels).plot(
        ax=ax, cmap="Blues", values_format=".2f", colorbar=False)
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def save_evaluation(out: Path, model_name: str, test_df: pd.DataFrame, pred,
                    labels, extra: dict):
    """Grava metrics.json, report.txt, cm.png e errors_sample.csv em `out`."""
    y_te = test_df["label"].values
    metrics = compute_metrics(y_te, pred, labels)
    report = classification_report(y_te, pred, labels=labels, digits=3, zero_division=0)
    per_source = {
        src: {"n": int(len(g)),
              "f1_macro": float(f1_score(g["label"], g["pred"], average="macro",
                                         zero_division=0)),
              "accuracy": float(accuracy_score(g["label"], g["pred"]))}
        for src, g in test_df.assign(pred=pred).groupby("source")}

    (out / "metrics.json").write_text(json.dumps(
        {"modelo": model_name, **extra, **metrics, "por_fonte": per_source},
        indent=2, ensure_ascii=False), encoding="utf-8")
    src_txt = "\n  ".join(f"{s} (n={v['n']:,}): macro-F1 = {v['f1_macro']:.3f}, "
                          f"accuracy = {v['accuracy']:.3f}" for s, v in per_source.items())
    (out / "report.txt").write_text(f"Modelo: {model_name}\n{extra}\n\n{report}\n"
                                    f"Por fonte:\n  {src_txt}", encoding="utf-8")
    plot_confusion(y_te, pred, labels, out / "cm.png", f"{model_name}\n(normalizada por linha)")
    errors = test_df.assign(pred=pred)
    errors = errors[errors["label"] != errors["pred"]]
    errors[["source", "label", "pred", "text"]].sample(
        min(200, len(errors)), random_state=SEED).to_csv(
        out / "errors_sample.csv", index=False, encoding="utf-8")

    print(report)
    print("Por fonte:\n  " + src_txt)
    print(f"\nResultados em: {out}")
    return metrics


def top_features(vec, clf, n: int = 25) -> str:
    names = np.array(vec.get_feature_names_out())
    if hasattr(clf, "coef_"):
        coef = clf.coef_
    else:  # Naive Bayes: log-prob de cada palavra, centrada entre classes
        coef = clf.feature_log_prob_ - clf.feature_log_prob_.mean(axis=0)
    classes = clf.classes_
    lines = []
    if coef.shape[0] == 1:  # binário com uma só linha de coeficientes
        order = np.argsort(coef[0])
        lines.append(f"## {classes[0]}\n  " + ", ".join(names[order[:n]]))
        lines.append(f"## {classes[1]}\n  " + ", ".join(names[order[-n:][::-1]]))
    else:
        for i, c in enumerate(classes):
            lines.append(f"## {c}\n  " + ", ".join(names[np.argsort(coef[i])[::-1][:n]]))
    return "\n\n".join(lines)


# ---------------------------------------------------------------------------
# Treino genérico para modelos scikit-learn sobre TF-IDF
# ---------------------------------------------------------------------------
def run_sklearn_model(name: str, pretty: str, make_model, grid: list, param_name: str,
                      use_sample_weight: bool = False, description: str = ""):
    """
    name:        identificador curto (pasta de resultados / ficheiro do modelo)
    pretty:      nome para tabelas e gráficos
    make_model:  função param -> modelo scikit-learn por treinar
    grid:        valores a experimentar para o hiperparâmetro
    use_sample_weight: compensar o desequilíbrio com pesos por exemplo
                 (para modelos que não aceitam class_weight, como Naive Bayes)
    """
    import joblib
    from sklearn.pipeline import Pipeline
    from sklearn.utils.class_weight import compute_sample_weight

    ap = base_parser(description or pretty)
    ap.add_argument("--quick", action="store_true", help="não procura o hiperparâmetro")
    ap.add_argument("--max-features", type=int, default=150_000)
    args = ap.parse_args()
    labels = get_labels(args.binary)
    out = results_dir(name, args.binary)

    train_df, val_df, test_df = load_splits(args.binary, args.max_per_class, args.resplit)

    t0 = time.time()
    vec = make_vectorizer(args.max_features)
    X_tr = vec.fit_transform(train_df["text"])
    X_va = vec.transform(val_df["text"])
    X_te = vec.transform(test_df["text"])
    y_tr, y_va = train_df["label"].values, val_df["label"].values
    print(f"TF-IDF: {X_tr.shape[1]:,} features ({time.time() - t0:.0f}s)\n")

    sw = compute_sample_weight("balanced", y_tr) if use_sample_weight else None
    grid = grid[len(grid) // 2: len(grid) // 2 + 1] if args.quick else grid

    best = None
    t_model = time.time()
    for v in grid:
        t1 = time.time()
        clf = make_model(v)
        clf.fit(X_tr, y_tr, sample_weight=sw) if sw is not None else clf.fit(X_tr, y_tr)
        f1v = f1_score(y_va, clf.predict(X_va), average="macro")
        print(f"  {param_name}={v:<6} macro-F1 validação = {f1v:.4f} ({time.time() - t1:.0f}s)")
        if best is None or f1v > best[1]:
            best = (v, f1v, clf)
    v, f1v, clf = best
    print(f"\nMelhor {param_name} = {v} (escolhido pela validação)\n")

    pred = clf.predict(X_te)
    save_evaluation(out, pretty, test_df, pred, labels, {
        "hiperparametro": f"{param_name}={v}",
        "f1_macro_val": float(f1v),
        "treino_s": round(time.time() - t_model, 1),
        "n_train": len(train_df),
    })
    (out / "top_features.txt").write_text(top_features(vec, clf), encoding="utf-8")

    MODELS_DIR.mkdir(exist_ok=True)
    model_file = MODELS_DIR / f"{name}{'_binary' if args.binary else ''}.joblib"
    joblib.dump(Pipeline([("tfidf", vec), ("clf", clf)]), model_file)
    print(f"Modelo em: {model_file}")
