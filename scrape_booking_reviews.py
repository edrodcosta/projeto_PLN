"""
Scraper de reviews da Booking.com para um hotel.

Como funciona:
  1. Abre a página do hotel num browser real (Playwright), que passa a
     verificação em JavaScript da Booking (um simples `requests` é bloqueado).
  2. Clica em "Ler todos os comentários" e apanha o pedido GraphQL
     "ReviewList" que a própria página faz (com os cabeçalhos e tokens certos).
  3. Repete esse pedido de dentro da página, 25 reviews de cada vez, até ter
     todas, e grava um CSV.

Não guarda o nome nem a foto dos hóspedes.

Instalação (uma vez):
    python -m pip install playwright pandas
    python -m playwright install chromium

Uso:
    python scrape_booking_reviews.py "https://www.booking.com/hotel/pt/santa-eufemia.pt-pt.html"
    python scrape_booking_reviews.py URL --lang en          # só reviews escritas em inglês
    python scrape_booking_reviews.py URL --lang en pt       # inglês e português
    python scrape_booking_reviews.py URL --headless         # sem janela (pode ser bloqueado)

Saída: data/scrapped/<Nome do Hotel>.csv  (ou <Nome do Hotel>_<línguas>.csv com --lang)
"""
import argparse
import json
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from playwright.sync_api import TimeoutError as PWTimeout
from playwright.sync_api import sync_playwright

BASE_DIR = Path(__file__).resolve().parent
PAGE_SIZE = 25
DELAY_S = 0.7          # pausa entre pedidos, para não sobrecarregar o site

# Função JS corrida dentro da página: faz um pedido ReviewList e devolve o JSON.
FETCH_JS = """
async ({url, headers, body}) => {
  for (let tries = 1; tries <= 4; tries++) {
    try {
      const r = await fetch(url, {method: "POST", headers, body, credentials: "include"});
      if (r.ok) {
        const j = await r.json();
        if (j.data && j.data.reviewListFrontend) return j.data.reviewListFrontend;
        if (j.errors) return {__error: JSON.stringify(j.errors).slice(0, 300)};
      }
    } catch (e) {}
    await new Promise(res => setTimeout(res, 3000 * tries));
  }
  return {__error: "pedido falhou 4 vezes"};
}
"""


def clean_url(url: str) -> str:
    """Tira os parâmetros de pesquisa (aid, sid, datas...) do link do hotel."""
    return url.split("?")[0].split("#")[0]


def safe_filename(name: str) -> str:
    """Nome de ficheiro seguro no Windows: letras (com acentos), dígitos, espaços, . _ -"""
    name = re.sub(r"[^\w\s.\-]", "", name, flags=re.UNICODE)
    return re.sub(r"\s+", " ", name).strip(" .") or "hotel"


def get_hotel_name(page, fallback: str) -> str:
    """Nome do hotel: cabeçalho da página, senão o título do separador."""
    for sel in ["[data-testid='property-header'] h2", "h2.pp-header__title", "#hp_hotel_name"]:
        loc = page.locator(sel)
        if loc.count():
            txt = loc.first.inner_text().strip()
            if txt:
                return txt.splitlines()[-1].strip()
    title = page.title()            # "Santa Eufémia Covilhã Hotel, Covilhã (preços ...)"
    return title.split(",")[0].strip() if title else fallback


def dismiss_cookies(page):
    # escolhe sempre a opção que recusa cookies não essenciais
    for name in [r"Rejeitar", r"Recusar", r"Decline", r"Reject"]:
        btn = page.get_by_role("button", name=re.compile(name, re.I))
        if btn.count():
            try:
                btn.first.click(timeout=2000)
                return
            except Exception:
                pass


def capture_review_request(page):
    """Abre o painel de reviews e devolve (url, headers, body) do pedido ReviewList."""
    def is_review_list(req):
        return "graphql" in req.url and req.method == "POST" and \
               '"ReviewList"' in (req.post_data or "")

    open_btn = page.get_by_role(
        "button", name=re.compile(r"Ler todos os comentários|Read all reviews", re.I)).first
    open_btn.scroll_into_view_if_needed()
    with page.expect_request(is_review_list, timeout=20_000) as req_info:
        open_btn.click()
    req = req_info.value
    # cabeçalhos que o browser trata sozinho não podem ser passados ao fetch
    skip = {"cookie", "content-length", "host", "origin", "referer", "user-agent",
            "accept-encoding", "connection"}
    headers = {k: v for k, v in req.all_headers().items()
               if not k.startswith(":") and not k.startswith("sec-") and k not in skip}
    return req.url, headers, json.loads(req.post_data)


def parse_card(c: dict) -> dict:
    t = c.get("textDetails") or {}
    g = c.get("guestDetails") or {}
    b = c.get("bookingDetails") or {}
    reply = c.get("partnerReply") or {}
    ts = c.get("reviewedDate")
    return {
        "review_id": c.get("reviewUrl"),
        "review_date": datetime.fromtimestamp(ts, timezone.utc).date().isoformat() if ts else "",
        "rating": c.get("reviewScore"),
        "title": t.get("title") or "",
        "positive_text": t.get("positiveText") or "",
        "negative_text": t.get("negativeText") or "",
        "language": t.get("lang") or "",
        "guest_country": g.get("countryName") or "",
        "guest_type": g.get("guestTypeTranslation") or "",
        "customer_type": b.get("customerType") or "",
        "room_type": ((b.get("roomType") or {}).get("name") or "").strip(),
        "checkin": b.get("checkinDate") or "",
        "checkout": b.get("checkoutDate") or "",
        "nights": b.get("numNights"),
        "helpful_votes": c.get("helpfulVotesCount") or 0,
        "hotel_reply": reply.get("reply") or reply.get("text") or "",
    }


def main():
    ap = argparse.ArgumentParser(description="Scraper de reviews da Booking.com")
    ap.add_argument("url", help="link da página do hotel na Booking")
    ap.add_argument("--lang", nargs="+", default=None,
                    help="só reviews escritas nestas línguas (ex.: en, pt, es)")
    ap.add_argument("--headless", action="store_true",
                    help="sem janela visível (a Booking pode bloquear)")
    ap.add_argument("--out", default=None,
                    help="caminho do CSV (por omissão: data/scrapped/<Nome do Hotel>.csv)")
    args = ap.parse_args()

    url = clean_url(args.url)
    slug = re.search(r"/hotel/\w+/([^./]+)", url)
    slug = slug.group(1) if slug else "hotel"

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=args.headless)
        page = browser.new_page(locale="pt-PT", viewport={"width": 1400, "height": 900})
        print(f"A abrir {url}")
        page.goto(url, wait_until="domcontentloaded", timeout=60_000)
        page.wait_for_timeout(3000)
        dismiss_cookies(page)

        hotel = get_hotel_name(page, slug)
        suffix = f"_{'_'.join(args.lang)}" if args.lang else ""
        out = Path(args.out) if args.out else \
            BASE_DIR / "data" / "scrapped" / f"{safe_filename(hotel)}{suffix}.csv"
        out.parent.mkdir(parents=True, exist_ok=True)
        print(f"Hotel: {hotel}")

        try:
            gql_url, headers, body = capture_review_request(page)
        except PWTimeout:
            browser.close()
            sys.exit("Não consegui abrir o painel de reviews. Se apareceu uma verificação "
                     "('não sou um robô'), corre sem --headless e resolve-a na janela.")

        inp = body["variables"]["input"]
        inp["sorter"] = "NEWEST_FIRST"          # ordem estável para paginar
        inp["limit"] = PAGE_SIZE
        inp["filters"] = {"text": ""}
        if args.lang:
            inp["filters"]["languages"] = args.lang

        reviews, skip, total = [], 0, None
        t0 = time.time()
        while True:
            inp["skip"] = skip
            res = page.evaluate(FETCH_JS, {"url": gql_url, "headers": headers,
                                           "body": json.dumps(body)})
            if "__error" in res:
                print(f"\nErro em skip={skip}: {res['__error']}")
                break
            total = res.get("reviewsCount", total)
            cards = res.get("reviewCard") or []
            reviews.extend(parse_card(c) for c in cards)
            skip += PAGE_SIZE
            print(f"\r{len(reviews):,} / {total:,} reviews", end="", flush=True)
            if not cards or skip >= total:
                break
            time.sleep(DELAY_S)
        browser.close()

    print(f"  ({time.time() - t0:.0f}s)")
    df = pd.DataFrame(reviews).drop_duplicates("review_id")
    df.insert(0, "hotel_name", hotel)
    df.to_csv(out, index=False, encoding="utf-8")

    has_text = (df["title"] + df["positive_text"] + df["negative_text"]).str.strip() != ""
    print(f"\nGuardado: {out}")
    print(f"Reviews: {len(df):,} (com texto: {has_text.sum():,})")
    if len(df) < (total or 0):
        print(f"Atenção: a Booking indica {total:,}; faltam {total - len(df):,}.")
    print("Línguas:", df["language"].value_counts().head(8).to_dict())
    print("Notas:", df["rating"].value_counts().sort_index().to_dict())


if __name__ == "__main__":
    main()