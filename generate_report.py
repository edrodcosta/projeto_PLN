"""
Gera um relatório para a gestão do hotel a partir das reviews classificadas
como negativas e neutras, usando a API do Gemini.

Lê:
    data/negative_neutral/<ficheiro>_negative.csv
    data/negative_neutral/<ficheiro>_neutral.csv
    data/classified/<ficheiro>_classified.csv   (opcional: estatísticas gerais)
Grava:
    reports/<Nome do Hotel>_<AAAA-MM-DD>.md
    (se já existir um relatório do mesmo hotel nesse dia: ..._2.md, ..._3.md)

Instalação:
    python -m pip install google-genai

Chave da API (https://aistudio.google.com/apikey), numa destas formas:
    - ficheiro .env na raiz do projeto com:   GEMINI_API_KEY=a_tua_chave
    - variável de ambiente (PowerShell):      $env:GEMINI_API_KEY="a_tua_chave"
Confirma que o .env está no .gitignore, para a chave não ir para o GitHub.

Uso:
    python generate_report.py                         # todos os hotéis em data/negative_neutral
    python generate_report.py "Santa Eufémia Covilhã Hotel_en"
    python generate_report.py --dry-run               # mostra o prompt sem chamar a API
    python generate_report.py --model gemini-3.5-flash-lite
"""
import argparse
import os
import re
import sys
import time
from pathlib import Path

import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
FLAGGED_DIR = BASE_DIR / "data" / "negative_neutral"
CLASSIFIED_DIR = BASE_DIR / "data" / "classified"
REPORTS_DIR = BASE_DIR / "reports"
DEFAULT_MODEL = "gemini-3.8-flash"
ENV_STATUS = ""

SYSTEM_PROMPT = """És um consultor de hotelaria que analisa comentários de hóspedes \
para a direção de um hotel. Escreves em português de Portugal, de forma clara, \
direta e profissional, para um gestor ocupado.

Regras:
- Baseia-te APENAS nos comentários fornecidos. Não inventes problemas, números \
nem citações.
- Sempre que afirmares um problema, indica quantos comentários o referem e cita \
os IDs entre parênteses retos, por exemplo [8d71fa15].
- As citações curtas de hóspedes vão entre aspas e na língua original.
- Os comentários foram classificados automaticamente por um modelo de análise de \
sentimentos e podem ter erros: se um comentário classificado como negativo ou \
neutro for claramente positivo, ignora-o e menciona isso nas limitações.
- Distingue problemas estruturais (instalações, equipamento) de problemas de \
serviço (pessoal, processos) e de expectativas (informação no anúncio, preço)."""

REPORT_INSTRUCTIONS = """Escreve o relatório em Markdown com esta estrutura:

# Relatório de comentários negativos e neutros — {hotel}

## 1. Resumo executivo
3 a 5 frases com o essencial: quantos comentários, os 2-3 problemas mais \
importantes e a ação mais urgente.

## 2. Principais problemas
Uma tabela com: Problema | Categoria (estrutura / serviço / expectativas) | \
N.º de comentários | Gravidade (alta / média / baixa) | IDs.
Depois, para cada problema importante, um parágrafo curto com o que os hóspedes \
dizem e 1-2 citações curtas.

## 3. Aspetos elogiados mesmo nos comentários críticos
O que os hóspedes insatisfeitos ainda valorizam (útil para não perder pontos fortes).

## 4. Evolução no tempo
Só se as datas mostrarem algo relevante (problema recente, recorrente ou já \
resolvido). Se não houver padrão claro, diz isso numa frase.

## 5. Recomendações
Lista priorizada de ações concretas. Para cada uma: o que fazer, que problema \
resolve, impacto esperado (alto/médio/baixo) e esforço (alto/médio/baixo). \
Começa pelas de alto impacto e baixo esforço.

## 6. Limitações
Número de comentários analisados, possíveis erros da classificação automática e \
qualquer outra ressalva relevante."""


def load_reviews(stem: str, max_reviews: int) -> pd.DataFrame:
    parts = []
    for lab in ["negative", "neutral"]:
        f = FLAGGED_DIR / f"{stem}_{lab}.csv"
        if f.exists():
            parts.append(pd.read_csv(f).assign(pred_label=lab))
    if not parts:
        raise SystemExit(f"Não encontrei {stem}_negative.csv nem {stem}_neutral.csv em {FLAGGED_DIR}")
    df = pd.concat(parts, ignore_index=True)
    # negativas primeiro; dentro de cada classe, as mais recentes
    df["_order"] = df["pred_label"].map({"negative": 0, "neutral": 1})
    sort_cols = ["_order", "review_date"] if "review_date" in df else ["_order"]
    df = df.sort_values(sort_cols, ascending=[True, False][:len(sort_cols)]).drop(columns="_order")
    if max_reviews and len(df) > max_reviews:
        print(f"Aviso: {len(df)} comentários; só os primeiros {max_reviews} vão para o relatório.")
        df = df.head(max_reviews)
    return df


def overall_stats(stem: str) -> str:
    f = CLASSIFIED_DIR / f"{stem}_classified.csv"
    if not f.exists():
        return ""
    df = pd.read_csv(f)
    lines = [f"- Total de comentários recolhidos: {len(df)}"]
    if "pred_label" in df:
        c = df["pred_label"].value_counts()
        with_text = len(df) - c.get("no_text", 0)
        lines.append(f"- Com texto (classificados): {with_text}")
        for lab in ["positive", "neutral", "negative"]:
            n = c.get(lab, 0)
            lines.append(f"- Classificados como {lab}: {n} ({n / max(with_text, 1):.0%})")
    if "rating" in df:
        lines.append(f"- Nota média na Booking (1-10): {df['rating'].mean():.1f}")
    if "review_date" in df:
        lines.append(f"- Período: {df['review_date'].min()} a {df['review_date'].max()}")
    return "\n".join(lines)


def fmt(v) -> str:
    return "" if pd.isna(v) else " ".join(str(v).split())


def format_reviews(df: pd.DataFrame) -> str:
    blocks = []
    for _, r in df.iterrows():
        rid = fmt(r.get("review_id"))[:8]
        meta = [f"ID {rid}", f"classe: {r['pred_label']}"]
        for col, name in [("review_date", "data"), ("rating", "nota"),
                          ("guest_type", "hóspede"), ("room_type", "quarto"),
                          ("guest_country", "país")]:
            if col in df and fmt(r.get(col)):
                meta.append(f"{name}: {fmt(r.get(col))}")
        text = []
        for col, name in [("title", "Título"), ("positive_text", "Gostou"),
                          ("negative_text", "Não gostou")]:
            if col in df and fmt(r.get(col)):
                text.append(f"{name}: {fmt(r.get(col))}")
        blocks.append("[" + " | ".join(meta) + "]\n" + "\n".join(text))
    return "\n\n".join(blocks)


def build_prompt(stem: str, df: pd.DataFrame) -> str:
    hotel = fmt(df["hotel_name"].iloc[0]) if "hotel_name" in df else stem
    stats = overall_stats(stem)
    n_neg = (df["pred_label"] == "negative").sum()
    n_neu = (df["pred_label"] == "neutral").sum()
    return "\n\n".join(filter(None, [
        f"Hotel: {hotel}",
        f"Estatísticas gerais (todos os comentários):\n{stats}" if stats else "",
        f"A seguir estão {len(df)} comentários classificados automaticamente como "
        f"negativos ({n_neg}) ou neutros ({n_neu}). 'Nota' é a nota dada na Booking (1-10).",
        "=== COMENTÁRIOS ===\n" + format_reviews(df) + "\n=== FIM DOS COMENTÁRIOS ===",
        REPORT_INSTRUCTIONS.format(hotel=hotel),
    ])), hotel


def safe_filename(name: str) -> str:
    """Nome de ficheiro seguro no Windows: letras (com acentos), dígitos, espaços, . _ -"""
    name = re.sub(r"[^\w\s.\-]", "", name, flags=re.UNICODE)
    return re.sub(r"\s+", " ", name).strip(" .") or "hotel"


def report_path(hotel: str, ext: str) -> Path:
    """reports/<Hotel>_<data>.<ext>, sem nunca escrever por cima de um existente."""
    base = f"{safe_filename(hotel)}_{time.strftime('%Y-%m-%d')}"
    out, n = REPORTS_DIR / f"{base}{ext}", 2
    while out.exists():
        out, n = REPORTS_DIR / f"{base}_{n}{ext}", n + 1
    return out


def load_env_file(path: Path) -> str:
    """
    Lê variáveis de um ficheiro .env sem precisar do python-dotenv.
    Aceita UTF-8, UTF-8 com BOM e UTF-16 (o que o PowerShell cria com `echo > .env`),
    aspas à volta do valor, espaços e linhas `export VAR=...`.
    Devolve uma mensagem de diagnóstico.
    """
    if not path.exists():
        return f".env não encontrado em {path}"
    raw = path.read_bytes()
    for enc in ("utf-8-sig", "utf-16"):
        try:
            text = raw.decode(enc)
            if "=" in text:
                break
        except UnicodeDecodeError:
            continue
    else:
        return f".env encontrado mas não consegui lê-lo ({path})"
    found = []
    for line in text.splitlines():
        line = line.strip().lstrip("\ufeff")
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.replace("export ", "").strip()
        val = val.strip().strip('"').strip("'").strip()
        if key and val and not os.environ.get(key):
            os.environ[key] = val
            found.append(key)
    return f".env lido ({path.name}): {', '.join(found) if found else 'nenhuma variável nova'}"


def call_gemini(prompt: str, model: str, temperature: float) -> str:
    from google import genai
    from google.genai import types

    api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if not api_key:
        sys.exit(f"Falta a chave da API. {ENV_STATUS}\n"
                 f"O ficheiro {BASE_DIR / '.env'} deve ter uma linha: GEMINI_API_KEY=a_tua_chave")
    client = genai.Client(api_key=api_key)
    config = types.GenerateContentConfig(system_instruction=SYSTEM_PROMPT,
                                         temperature=temperature)
    for attempt in range(1, 5):
        try:
            resp = client.models.generate_content(model=model, contents=prompt, config=config)
            if resp.text:
                return resp.text
            raise RuntimeError(f"resposta vazia ({getattr(resp, 'prompt_feedback', '')})")
        except Exception as e:
            msg = str(e)
            # erros que não vale a pena repetir
            if "API_KEY_INVALID" in msg or "API key not valid" in msg:
                sys.exit("A chave foi lida mas a Google diz que não é válida. Confirma que "
                         "copiaste a chave inteira do Google AI Studio (aistudio.google.com/apikey).")
            if any(k in msg for k in ["PERMISSION_DENIED", "NOT_FOUND"]):
                sys.exit(f"Erro da API: {msg[:300]}")
            if attempt == 4:
                sys.exit(f"Erro da API depois de 4 tentativas: {msg[:300]}")
            wait = 10 * attempt
            print(f"  tentativa {attempt} falhou ({msg[:120]}); nova tentativa em {wait}s")
            time.sleep(wait)


def main():
    global ENV_STATUS
    ENV_STATUS = load_env_file(BASE_DIR / ".env")
    print(ENV_STATUS)

    ap = argparse.ArgumentParser(description="Relatório para a gestão do hotel (Gemini)")
    ap.add_argument("stems", nargs="*",
                    help="nome do ficheiro sem _negative/_neutral (por omissão: todos)")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--max-reviews", type=int, default=500,
                    help="máx. de comentários enviados ao modelo")
    ap.add_argument("--temperature", type=float, default=0.3)
    ap.add_argument("--dry-run", action="store_true",
                    help="grava e mostra o prompt sem chamar a API")
    args = ap.parse_args()

    stems = args.stems or sorted({
        f.stem.rsplit("_", 1)[0] for f in FLAGGED_DIR.glob("*.csv")
        if f.stem.endswith(("_negative", "_neutral"))})
    if not stems:
        raise SystemExit(f"Não há ficheiros em {FLAGGED_DIR}. Corre primeiro o classify_scraped.py")
    REPORTS_DIR.mkdir(exist_ok=True)

    for stem in stems:
        print(f"\n=== {stem}")
        df = load_reviews(stem, args.max_reviews)
        if df.empty:
            print("Sem comentários negativos ou neutros: não há relatório a gerar.")
            continue
        prompt, hotel = build_prompt(stem, df)
        print(f"Hotel: {hotel} | comentários: {len(df)} | prompt: {len(prompt):,} caracteres")

        if args.dry_run:
            out = report_path(hotel, "_prompt.txt")
            out.write_text(f"[SYSTEM]\n{SYSTEM_PROMPT}\n\n[USER]\n{prompt}", encoding="utf-8")
            print(f"Prompt guardado em {out} (não foi chamada a API)")
            continue

        print(f"A gerar o relatório com {args.model}...")
        t0 = time.time()
        report = call_gemini(prompt, args.model, args.temperature)
        footer = (f"\n\n---\n*Relatório gerado automaticamente com {args.model} a partir de "
                  f"{len(df)} comentários da Booking.com classificados como negativos ou "
                  f"neutros por um modelo de análise de sentimentos. "
                  f"Data: {time.strftime('%Y-%m-%d')}.*\n")
        out = report_path(hotel, ".md")
        out.write_text(report.strip() + footer, encoding="utf-8")
        print(f"Relatório guardado em {out} ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()