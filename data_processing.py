"""
Junta Booking (train + val), CrawlFeels e TripAdvisor num único dataset
para análise de sentimentos.

Uso:
    python data_processing.py
    (ajusta os nomes dos ficheiros em RAW_FILES, logo abaixo dos imports)

Esquema de saída (uma linha por review):
    review_id      id estável (fonte + hash do texto)
    source         booking | crawlfeels | tripadvisor
    source_split   train | val | full   (split original da fonte)
    text           texto final para o modelo (título + positivo + negativo)
    title, text_positive, text_negative   partes originais (quando existem)
    rating         nota original
    rating_scale   10 ou 5
    rating_norm    nota normalizada para [0, 1]
    label          negative | neutral | positive
    label_id       0 | 1 | 2
    + metadados: hotel_name, hotel_country, guest_type, guest_country, room_nights
"""
import argparse
import csv
import hashlib
import html
import re
from pathlib import Path

import pandas as pd

# ---------------------------------------------------------------------------
# CONFIGURAÇÃO: caminhos relativos a data/raw. Aceita .csv ou .parquet e
# padrões com * (útil para nomes compridos). Para ignorar uma fonte, mete None.
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
RAW_DIR = BASE_DIR / "data" / "raw"
OUT_DIR = BASE_DIR / "data" / "processed"
OUT_NAME = "hotel_reviews_sentiment.csv"

RAW_FILES = {
    "booking_train": "booking_reviews_data/train.csv",
    "booking_val": "booking_reviews_data/val.csv",
    "crawlfeels": "crawlfeeds_booking_reviews_data/Crawlfeeds_*.csv",
    # "train-*" apanha o .csv convertido se existir (vem antes de .parquet)
    "tripadvisor": "tripadvisor_hotel_reviews_data/data/train-*",
}

LABELS = {"negative": 0, "neutral": 1, "positive": 2}

# Títulos que a Booking gera automaticamente a partir da nota.
# Se ficassem no texto, o modelo aprendia a nota pelo título (fuga de rótulo).
AUTO_TITLES = {
    "exceptional", "superb", "fabulous", "very good", "good", "pleasant",
    "okay", "ok", "passable", "disappointing", "poor", "bad", "very poor",
    "review score",
}

# Campos "vazios" que não trazem informação.
EMPTY_TOKENS = {"", "-", "--", ".", "n/a", "na", "none.", "nan", "\\n"}


def clean(s) -> str:
    if s is None or (isinstance(s, float) and pd.isna(s)):
        return ""
    s = html.unescape(str(s))
    s = s.replace("\r", " ").replace("\n", " ")
    s = re.sub(r"\s+", " ", s).strip()
    return "" if s.lower() in EMPTY_TOKENS else s


def drop_auto_title(t: str) -> str:
    return "" if t.lower().strip(" .!") in AUTO_TITLES else t


def compose(title: str, pos: str, neg: str) -> str:
    parts = []
    if title:
        parts.append(title if title[-1] in ".!?" else title + ".")
    if pos:
        parts.append(pos)
    if neg:
        parts.append(neg)
    return " ".join(parts)


def label_from_norm(r: float) -> str:
    # 5 estrelas: 1-2 neg, 3 neu, 4-5 pos
    # 10 pontos:  1-4 neg, 5-6 neu, 7-10 pos
    if r <= 0.4:
        return "negative"
    if r <= 0.6:
        return "neutral"
    return "positive"


def read_table(path: Path) -> pd.DataFrame:
    if path.suffix.lower() == ".parquet":
        return pd.read_parquet(path)
    return pd.read_csv(path)


def load_booking(path: Path, split: str) -> pd.DataFrame:
    df = read_table(path)
    out = pd.DataFrame({
        "source": "booking",
        "source_split": split,
        "title": df["review_title"].map(clean).map(drop_auto_title),
        "text_positive": df["review_positive"].map(clean),
        "text_negative": df["review_negative"].map(clean),
        "rating": df["review_score"].astype(float),
        "rating_scale": 10,
        "hotel_name": df["accommodation_id"].astype(str),  # dataset anonimizado
        "hotel_country": df["accommodation_country"],
        "guest_type": df["guest_type"],
        "guest_country": df["guest_country"],
        "room_nights": df["room_nights"],
    })
    return out


def load_crawlfeels(path: Path) -> pd.DataFrame:
    if path.suffix.lower() == ".parquet":
        return _crawlfeels_frame(pd.read_parquet(path).replace({"\\N": pd.NA}))
    # Leitura tolerante: excertos podem acabar a meio de um registo.
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        header = next(reader)
        rows = []
        try:
            for row in reader:
                if len(row) == len(header):
                    rows.append(row)
        except csv.Error:
            pass
    df = pd.DataFrame(rows, columns=header).replace({"\\N": pd.NA})
    return _crawlfeels_frame(df)


def _crawlfeels_frame(df: pd.DataFrame) -> pd.DataFrame:
    df["rating"] = pd.to_numeric(df["rating"], errors="coerce")
    if "language" in df:
        df = df[df["language"].fillna("en") == "en"]
    # tags: "Leisure trip, Couple, <quarto>, Stayed N nights"
    tags = df["tags"].fillna("")
    guest_type = tags.str.split(",").str[1].str.strip().str.replace("_", " ")
    nights = tags.str.extract(r"Stayed (\d+) night")[0].astype("Int64")
    out = pd.DataFrame({
        "source": "crawlfeels",
        "source_split": "full",
        "title": df["review_title"].map(clean).map(drop_auto_title),
        "text_positive": df["positive_review_text"].map(clean),
        "text_negative": df["negative_review_text"].map(clean),
        "rating": df["rating"].astype(float),
        "rating_scale": 10,
        "hotel_name": df["hotel_name"],
        "hotel_country": df["country"],
        "guest_type": guest_type,
        "guest_country": df["reviewer_country"],
        "room_nights": nights,
    })
    return out


def load_tripadvisor(path: Path) -> pd.DataFrame:
    if path.suffix.lower() == ".parquet":
        csv_path = path.with_suffix(".csv")
        if csv_path.exists():
            df = pd.read_csv(csv_path)
        else:
            raw = pd.read_parquet(path)  # precisa de pyarrow, só da 1.ª vez
            # Formato Argilla: a nota original (1-5) está em prediction[0]["label"]
            df = pd.DataFrame({
                "text": raw["text"],
                "rating": raw["prediction"].map(lambda p: int(p[0]["label"])),
            })
            df.to_csv(csv_path, index=False)
            print(f"  parquet convertido para CSV: {csv_path.name}")
    else:
        df = pd.read_csv(path)
    out = pd.DataFrame({
        "source": "tripadvisor",
        "source_split": "full",
        "title": "",
        "text_positive": df["text"].map(clean),
        "text_negative": "",
        "rating": df["rating"].astype(float),
        "rating_scale": 5,
        "hotel_name": pd.NA,
        "hotel_country": pd.NA,
        "guest_type": pd.NA,
        "guest_country": pd.NA,
        "room_nights": pd.NA,
    })
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default=str(RAW_DIR))
    ap.add_argument("--out", default=str(OUT_DIR))
    ap.add_argument("--force", action="store_true",
                    help="recria o CSV processado mesmo que já exista")
    args = ap.parse_args()
    raw, out = Path(args.raw), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    out_file = out / OUT_NAME

    if out_file.exists() and not args.force:
        print(f"O dataset processado já foi criado: {out_file}")
        print("Para o recriar, corre: python data_processing.py --force")
        return

    def resolve(pattern):
        matches = sorted(raw.glob(pattern))
        return matches[0] if matches else raw / pattern

    paths = {k: (resolve(v) if v else None) for k, v in RAW_FILES.items()}
    missing = [str(p) for p in paths.values() if p is not None and not p.exists()]
    if missing:
        found = sorted(
            str(f.relative_to(raw)) for f in raw.rglob("*")
            if f.is_file() and ".cache" not in f.parts
            and f.suffix.lower() in (".csv", ".parquet")
        ) if raw.exists() else []
        raise SystemExit(
            "Ficheiros em falta:\n  " + "\n  ".join(missing)
            + f"\n\nFicheiros encontrados em {raw}:\n  "
            + ("\n  ".join(found) if found else "(pasta vazia ou inexistente)")
            + "\n\nAjusta os nomes em RAW_FILES no topo do script."
        )

    loaders = {
        "booking_train": lambda p: load_booking(p, "train"),
        "booking_val": lambda p: load_booking(p, "val"),
        "crawlfeels": load_crawlfeels,
        "tripadvisor": load_tripadvisor,
    }
    frames = []
    for k, p in paths.items():
        if p is None:
            continue
        print(f"a ler {k}: {p.relative_to(raw)}")
        frames.append(loaders[k](p))
    df = pd.concat(frames, ignore_index=True)
    n_in = len(df)

    df["text"] = [compose(t, p, n) for t, p, n in
                  zip(df["title"], df["text_positive"], df["text_negative"])]
    df = df[df["text"].str.len() > 0]
    n_empty = n_in - len(df)

    df = df[df["rating"].notna()]
    df["rating_norm"] = (df["rating"] / df["rating_scale"]).round(3)
    df["label"] = df["rating_norm"].map(label_from_norm)
    df["label_id"] = df["label"].map(LABELS)

    before = len(df)
    df = df.drop_duplicates(subset=["text"])
    n_dupes = before - len(df)

    df["review_id"] = [
        f"{s}_{hashlib.md5(t.encode()).hexdigest()[:12]}"
        for s, t in zip(df["source"], df["text"])
    ]

    cols = ["review_id", "source", "source_split", "text", "title",
            "text_positive", "text_negative", "rating", "rating_scale",
            "rating_norm", "label", "label_id", "hotel_name", "hotel_country",
            "guest_type", "guest_country", "room_nights"]
    df = df[cols].reset_index(drop=True)

    df.to_csv(out_file, index=False, encoding="utf-8")
    print(f"Dataset guardado em: {out_file}")

    print(f"linhas lidas: {n_in} | sem texto: {n_empty} | duplicados: {n_dupes} | final: {len(df)}")
    print(pd.crosstab(df["source"], df["label"], margins=True))


if __name__ == "__main__":
    main()