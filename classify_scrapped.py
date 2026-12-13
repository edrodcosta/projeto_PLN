"""
Classifica com o modelo BERT treinado as reviews recolhidas pelo scraper.

Lê:    data/scrapped/*.csv   (ou um ficheiro indicado)
Usa:   models/bert_distilroberta-base   (o modelo do train_bert.py)
Grava:
    data/classified/<ficheiro>_classified.csv     todas as reviews + previsão
    data/negative_neutral/<ficheiro>_negative.csv  só as negativas
    data/negative_neutral/<ficheiro>_neutral.csv   só as neutras

As reviews sem texto (só nota) não são classificadas: ficam com
pred_label = "no_text" no ficheiro completo.

Uso:
    python classify_scraped.py                                    # todos os CSV de data/scrapped
    python classify_scraped.py "data/scrapped/Santa Eufémia Covilhã Hotel_en.csv"
    python classify_scraped.py --model models/bert_xlm-roberta-base
"""
import argparse
import html
import re
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

BASE_DIR = Path(__file__).resolve().parent
SCRAPED_DIR = BASE_DIR / "data" / "scrapped"
CLASSIFIED_DIR = BASE_DIR / "data" / "classified"
FLAGGED_DIR = BASE_DIR / "data" / "negative_neutral"
DEFAULT_MODEL = BASE_DIR / "models" / "bert_distilroberta-base"
DEFAULT_LABELS = ["negative", "neutral", "positive"]

# Mesma limpeza do data_processing.py, para o texto ficar igual ao do treino
EMPTY_TOKENS = {"", "-", "--", ".", "n/a", "na", "none.", "nan", "\\n"}


def clean(s) -> str:
    if s is None or (isinstance(s, float) and pd.isna(s)):
        return ""
    s = html.unescape(str(s)).replace("\r", " ").replace("\n", " ")
    s = re.sub(r"\s+", " ", s).strip()
    return "" if s.lower() in EMPTY_TOKENS else s


def compose(title: str, pos: str, neg: str) -> str:
    parts = []
    if title:
        parts.append(title if title[-1] in ".!?" else title + ".")
    parts += [p for p in (pos, neg) if p]
    return " ".join(parts)


def rating_label(r) -> str:
    """Rótulo a partir da nota Booking (1-10), com os mesmos limites do treino."""
    if pd.isna(r):
        return ""
    r = float(r) / 10
    return "negative" if r <= 0.4 else "neutral" if r <= 0.6 else "positive"


def load_model(model_dir: Path):
    if not model_dir.exists():
        raise SystemExit(f"Não encontrei o modelo em {model_dir}")
    tok = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir)
    model.eval()
    id2label = {int(k): v for k, v in model.config.id2label.items()}
    # se o modelo tiver rótulos genéricos (LABEL_0...), usa a ordem do treino
    if all(v.startswith("LABEL_") for v in id2label.values()):
        id2label = dict(enumerate(DEFAULT_LABELS[:len(id2label)]))
    labels = [id2label[i] for i in range(len(id2label))]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    return tok, model.to(device), labels, device


@torch.no_grad()
def predict(texts, tok, model, device, batch_size=32, max_len=256):
    probs = []
    for i in range(0, len(texts), batch_size):
        enc = tok(texts[i:i + batch_size], truncation=True, max_length=max_len,
                  padding=True, return_tensors="pt").to(device)
        probs.append(torch.softmax(model(**enc).logits, dim=-1).cpu().numpy())
        print(f"\r  {min(i + batch_size, len(texts))}/{len(texts)}", end="", flush=True)
    print()
    return np.vstack(probs).astype(np.float64) if probs else np.zeros((0, len(model.config.id2label)))


def process_file(path: Path, tok, model, labels, device):
    print(f"\n=== {path.name}")
    df = pd.read_csv(path)
    for c in ["title", "positive_text", "negative_text"]:
        df[c] = df[c].map(clean) if c in df else ""
    df["text"] = [compose(t, p, n) for t, p, n in
                  zip(df["title"], df["positive_text"], df["negative_text"])]
    has_text = df["text"].str.len() > 0
    print(f"Reviews: {len(df)} | com texto: {has_text.sum()} (só essas são classificadas)")

    probs = predict(df.loc[has_text, "text"].tolist(), tok, model, device)
    df["pred_label"] = "no_text"
    df.loc[has_text, "pred_label"] = np.array(labels)[probs.argmax(1)] if len(probs) else []
    df["pred_confidence"] = np.nan
    df.loc[has_text, "pred_confidence"] = probs.max(1).round(3) if len(probs) else []
    for j, lab in enumerate(labels):
        df[f"prob_{lab}"] = np.nan
        df.loc[has_text, f"prob_{lab}"] = probs[:, j].round(3) if len(probs) else []
    if "rating" in df:
        df["rating_label"] = df["rating"].map(rating_label)

    stem = path.stem
    CLASSIFIED_DIR.mkdir(parents=True, exist_ok=True)
    FLAGGED_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(CLASSIFIED_DIR / f"{stem}_classified.csv", index=False, encoding="utf-8")

    cols = [c for c in ["hotel_name", "review_id", "review_date", "rating", "pred_label",
                        "pred_confidence", "title", "positive_text", "negative_text",
                        "language", "guest_country", "guest_type", "room_type"] if c in df]
    for lab in ["negative", "neutral"]:
        sub = df[df["pred_label"] == lab].sort_values("pred_confidence", ascending=False)
        sub[cols].to_csv(FLAGGED_DIR / f"{stem}_{lab}.csv", index=False, encoding="utf-8")

    counts = df.loc[has_text, "pred_label"].value_counts().to_dict()
    print("Previsões:", {l: counts.get(l, 0) for l in labels})
    if "rating_label" in df:
        print("\nPrevisão do modelo vs. rótulo pela nota da Booking (só reviews com texto):")
        print(pd.crosstab(df.loc[has_text, "rating_label"], df.loc[has_text, "pred_label"],
                          rownames=["nota"], colnames=["modelo"]))
    print(f"\nCompleto:   {CLASSIFIED_DIR / f'{stem}_classified.csv'}")
    print(f"Negativas:  {FLAGGED_DIR / f'{stem}_negative.csv'}")
    print(f"Neutras:    {FLAGGED_DIR / f'{stem}_neutral.csv'}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="*", help="CSV(s) a classificar (por omissão: data/scrapped/*.csv)")
    ap.add_argument("--model", default=str(DEFAULT_MODEL), help="pasta do modelo")
    args = ap.parse_args()

    files = [Path(f) for f in args.files] or sorted(SCRAPED_DIR.glob("*.csv"))
    if not files:
        raise SystemExit(f"Não há CSV em {SCRAPED_DIR}")

    tok, model, labels, device = load_model(Path(args.model))
    print(f"Modelo: {args.model} | classes: {labels} | {device}")
    for f in files:
        process_file(f, tok, model, labels, device)


if __name__ == "__main__":
    main()