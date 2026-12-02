#!/usr/bin/env python3
"""
insider_monitor.py - Detecta compras (P) y ventas (S) grandes de insiders
usando la API pública de EDGAR (Form 4) y avisa de Form 144 (venta planeada).

Envía a Telegram por defecto, usando las MISMAS credenciales que ranking_volatilidad.py
(deja este archivo en la misma carpeta). Si no encuentra ese módulo, usa las variables de
entorno TELEGRAM_BOT_TOKEN y TELEGRAM_CHAT_ID.

Uso:
    python insider_monitor.py                         # watchlist por defecto, mínimo 5,000 acciones, últimos 14 días
    python insider_monitor.py NVDA AAPL TSLA          # tickers específicos
    python insider_monitor.py NVDA --min-shares 20000 --min-value 1000000 --days 30
    python insider_monitor.py --loop --interval 300   # repite cada 5 min
    python insider_monitor.py --no-telegram           # solo consola
    python insider_monitor.py --reset                 # borra seen_filings.json y vuelve a alertar todo
    python insider_monitor.py --test-telegram         # mensaje de prueba

Requisitos:  python -m pip install requests
Importante:  pon tu nombre y correo en SEC_USER_AGENT (la SEC bloquea sin User-Agent).
"""
import argparse
import html
import json
import os
import time
import xml.etree.ElementTree as ET
from collections import defaultdict
from datetime import date, timedelta
from pathlib import Path

import requests

# Telegram: se reutiliza el envío de ranking_volatilidad.py (el que ya te funciona)
try:
    import ranking_volatilidad as rv
except Exception:
    rv = None

# ----------------------------- CONFIG ---------------------------------------
USER_AGENT = os.environ.get("SEC_USER_AGENT", "Andres tucorreo@ejemplo.com")  # <- CAMBIA ESTO
# SPY y QQQ son ETFs: no tienen insiders ni Form 4. Se vigilan sus acciones más pesadas.
DEFAULT_WATCHLIST = [
    "NVDA", "AAPL", "MSFT", "AMZN", "GOOGL", "META", "TSLA", "AVGO", "AMD",
    "NFLX", "COST", "ORCL", "PLTR", "JPM", "LLY", "V", "MA", "WMT", "XOM",
    "BRK-B", "UNH", "HD", "CSCO", "ADBE", "QCOM", "INTC", "MU",
]
DEFAULT_MIN_SHARES = 5_000           # acciones mínimas por insider y tipo de operación
DEFAULT_MIN_VALUE = 0                # USD mínimo (0 = sin filtro por monto)
DEFAULT_DAYS = 14                    # días hacia atrás
SEEN_FILE = Path("seen_filings.json")  # evita repetir alertas

# Solo se usan si no se puede importar ranking_volatilidad.py. NO escribas el token aquí.
TELEGRAM_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "")
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID", "")

HEADERS = {"User-Agent": USER_AGENT, "Accept-Encoding": "gzip, deflate"}
MIN_DELAY = 0.15  # ~6-7 req/s, por debajo del límite de 10 req/s de la SEC
_last_request = 0.0


# ----------------------------- HTTP -----------------------------------------
def get(url: str) -> requests.Response:
    """GET con rate limit y User-Agent declarado."""
    global _last_request
    wait = MIN_DELAY - (time.monotonic() - _last_request)
    if wait > 0:
        time.sleep(wait)
    r = requests.get(url, headers=HEADERS, timeout=30)
    _last_request = time.monotonic()
    r.raise_for_status()
    return r


def ticker_to_cik() -> dict:
    data = get("https://www.sec.gov/files/company_tickers.json").json()
    return {v["ticker"].upper(): int(v["cik_str"]) for v in data.values()}


# ----------------------------- FILINGS --------------------------------------
def recent_filings(cik: int, since: str):
    """Form 4 / 4/A / 144 presentados desde 'since' (YYYY-MM-DD)."""
    data = get(f"https://data.sec.gov/submissions/CIK{cik:010d}.json").json()
    rec = data["filings"]["recent"]
    for i, form in enumerate(rec["form"]):
        fdate = rec["filingDate"][i]
        if fdate < since:
            break  # vienen ordenados del más nuevo al más viejo
        if form not in ("4", "4/A", "144"):
            continue
        acc = rec["accessionNumber"][i]
        doc = rec["primaryDocument"][i].split("/")[-1]  # quita la carpeta xsl... -> XML crudo
        folder = f"https://www.sec.gov/Archives/edgar/data/{cik}/{acc.replace('-', '')}"
        yield {
            "form": form,
            "date": fdate,
            "acc": acc,
            "xml_url": f"{folder}/{doc}",
            "index_url": f"{folder}/{acc}-index.htm",
        }


def _txt(node, path):
    el = node.find(path)
    return el.text.strip() if el is not None and el.text else None


def _num(node, path):
    try:
        return float(_txt(node, path) or 0)
    except ValueError:
        return 0.0


def parse_form4(xml_bytes: bytes) -> list[dict]:
    """Devuelve una fila por (insider, código) con acciones, valor total y precio medio."""
    root = ET.fromstring(xml_bytes)
    symbol = _txt(root, "issuer/issuerTradingSymbol") or "?"
    footnotes = " ".join((f.text or "") for f in root.iter("footnote")).lower()
    plan_10b5 = "10b5-1" in footnotes

    owners = []
    for ro in root.findall("reportingOwner"):
        name = _txt(ro, "reportingOwnerId/rptOwnerName") or "?"
        rel = ro.find("reportingOwnerRelationship")
        roles = []
        if rel is not None:
            if _txt(rel, "isOfficer") in ("1", "true"):
                roles.append(_txt(rel, "officerTitle") or "Officer")
            if _txt(rel, "isDirector") in ("1", "true"):
                roles.append("Director")
            if _txt(rel, "isTenPercentOwner") in ("1", "true"):
                roles.append("10% Owner")
        owners.append((name, ", ".join(roles)))
    owner_name = " / ".join(o[0] for o in owners) or "?"
    owner_role = owners[0][1] if owners else ""

    agg = defaultdict(lambda: {"shares": 0.0, "value": 0.0})
    for t in root.findall("nonDerivativeTable/nonDerivativeTransaction"):
        code = _txt(t, "transactionCoding/transactionCode")
        if code not in ("P", "S"):  # P = compra mercado abierto, S = venta mercado abierto
            continue
        shares = _num(t, "transactionAmounts/transactionShares/value")
        price = _num(t, "transactionAmounts/transactionPricePerShare/value")
        agg[code]["shares"] += shares
        agg[code]["value"] += shares * price

    rows = []
    for code, a in agg.items():
        if a["shares"] <= 0:
            continue
        rows.append({
            "symbol": symbol,
            "owner": owner_name,
            "role": owner_role,
            "code": code,
            "shares": a["shares"],
            "value": a["value"],
            "avg_price": a["value"] / a["shares"],
            "plan_10b5_1": plan_10b5,
        })
    return rows


def parse_form144(xml_bytes: bytes) -> dict:
    """Lee un Form 144: acciones a vender, valor de mercado y vendedor (si los encuentra)."""
    root = ET.fromstring(xml_bytes)
    for el in root.iter():  # quita namespaces
        el.tag = el.tag.split("}")[-1]
    shares = value = 0.0
    found = False
    seller = None
    for el in root.iter():
        t = el.tag.lower()
        if not (el.text and el.text.strip()):
            continue
        try:
            if "noofunitssold" in t:
                shares += float(el.text.replace(",", ""))
                found = True
            elif "aggregatemarketvalue" in t:
                value += float(el.text.replace(",", ""))
        except ValueError:
            continue
        if "nameofpersonforwhoseaccount" in t and seller is None:
            seller = el.text.strip()
    return {"shares": shares if found else None, "value": value, "seller": seller}


# ----------------------------- ALERTAS --------------------------------------
def fmt_usd(x: float) -> str:
    if x >= 1e9:
        return f"${x / 1e9:.2f}B"
    if x >= 1e6:
        return f"${x / 1e6:.2f}M"
    return f"${x / 1e3:.0f}K"


def build_message(row: dict, f: dict) -> str:
    icon, side = ("🟢", "COMPRA") if row["code"] == "P" else ("🔴", "VENTA")
    plan = " | plan 10b5-1 (programada)" if row["plan_10b5_1"] else ""
    return (
        f"{icon} {side} {row['symbol']} - {fmt_usd(row['value'])}\n"
        f"{row['owner']} ({row['role'] or 'insider'})\n"
        f"{row['shares']:,.0f} acciones @ ${row['avg_price']:,.2f}{plan}\n"
        f"Presentado: {f['date']} | {f['index_url']}"
    )


def send_telegram(text: str):
    """Envía por ranking_volatilidad.tg_send (mismas credenciales que tus otros scripts).
    Si ese módulo no está, cae a las variables de entorno TELEGRAM_BOT_TOKEN / TELEGRAM_CHAT_ID."""
    if rv is not None and hasattr(rv, "tg_send"):
        try:
            rv.tg_send([html.escape(text)])
            print("   ✔ enviado a Telegram")
        except Exception as e:
            print(f"   ✘ Error enviando a Telegram: {e}")
        return

    if not (TELEGRAM_TOKEN and TELEGRAM_CHAT_ID):
        print("   (Telegram no configurado: deja este archivo junto a ranking_volatilidad.py "
              "o define TELEGRAM_BOT_TOKEN y TELEGRAM_CHAT_ID)")
        return
    try:
        r = requests.post(
            f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendMessage",
            data={"chat_id": TELEGRAM_CHAT_ID, "text": text, "disable_web_page_preview": True},
            timeout=15,
        )
        if r.ok:
            print("   ✔ enviado a Telegram")
        else:
            print(f"   ✘ Telegram rechazó el mensaje ({r.status_code}): {r.text}")
    except requests.RequestException as e:
        print(f"   ✘ Error de conexión con Telegram: {e}")


# ----------------------------- ESTADO ---------------------------------------
def load_seen() -> set:
    if SEEN_FILE.exists():
        try:
            return set(json.loads(SEEN_FILE.read_text()))
        except json.JSONDecodeError:
            pass
    return set()


def save_seen(seen: set):
    SEEN_FILE.write_text(json.dumps(sorted(seen)))


# ----------------------------- MAIN -----------------------------------------
def scan(tickers, cik_map, days, min_shares, min_value, telegram, seen):
    since = (date.today() - timedelta(days=days)).isoformat()
    enviados = 0
    for tk in tickers:
        cik = cik_map.get(tk.upper())
        if not cik:
            print(f"[{tk}] no encontrado en EDGAR")
            continue
        try:
            filings = list(recent_filings(cik, since))
        except requests.RequestException as e:
            print(f"[{tk}] error: {e}")
            continue

        for f in filings:
            key = f"{tk}:{f['acc']}"
            if key in seen:
                continue

            if f["form"] == "144":
                try:
                    d = parse_form144(get(f["xml_url"]).content)
                except (requests.RequestException, ET.ParseError) as e:
                    print(f"[{tk}] no pude leer el 144 {f['acc']}: {e}")
                    continue
                seen.add(key)
                # Si no se pudo leer la cantidad, avisa igual (mejor de más que perderlo)
                if d["shares"] is not None and (d["shares"] < min_shares or (d["value"] > 0 and d["value"] < min_value)):
                    continue
                qty = f"{d['shares']:,.0f} acciones (~{fmt_usd(d['value'])})" if d["shares"] is not None \
                    else "cantidad no detectada, revisa el link"
                msg = (f"🟠 FORM 144 (venta planeada) {tk} - {qty}\n"
                       f"{d['seller'] or 'insider'}\n"
                       f"Presentado: {f['date']} | {f['index_url']}")
                print(msg + "\n")
                enviados += 1
                if telegram:
                    send_telegram(msg)
                continue

            try:
                rows = parse_form4(get(f["xml_url"]).content)
            except (requests.RequestException, ET.ParseError) as e:
                print(f"[{tk}] no pude leer {f['acc']}: {e}")
                continue
            seen.add(key)

            for row in rows:
                if row["shares"] >= min_shares and row["value"] >= min_value:
                    msg = build_message(row, f)
                    print(msg + "\n")
                    enviados += 1
                    if telegram:
                        send_telegram(msg)
    print(f"-- {enviados} alerta(s) en este escaneo --")


def main():
    ap = argparse.ArgumentParser(description="Detector de compras/ventas grandes de insiders (EDGAR)")
    ap.add_argument("tickers", nargs="*", help="Tickers a vigilar (default: watchlist interna)")
    ap.add_argument("--min-shares", type=float, default=DEFAULT_MIN_SHARES,
                    help=f"Acciones mínimas (default {DEFAULT_MIN_SHARES} = sin filtro)")
    ap.add_argument("--min-value", type=float, default=DEFAULT_MIN_VALUE,
                    help=f"USD mínimo (default {DEFAULT_MIN_VALUE:,.0f})")
    ap.add_argument("--days", type=int, default=DEFAULT_DAYS, help=f"Días hacia atrás (default {DEFAULT_DAYS})")
    ap.add_argument("--loop", action="store_true", help="Repetir el escaneo continuamente")
    ap.add_argument("--interval", type=int, default=300, help="Segundos entre escaneos con --loop")
    ap.add_argument("--no-telegram", action="store_true", help="No enviar a Telegram (solo consola)")
    ap.add_argument("--telegram", action="store_true", help="(ya es el default, se mantiene por compatibilidad)")
    ap.add_argument("--test-telegram", action="store_true", help="Enviar un mensaje de prueba y salir")
    ap.add_argument("--reset", action="store_true", help="Borrar seen_filings.json y volver a alertar todo")
    args = ap.parse_args()

    telegram = not args.no_telegram

    if args.test_telegram:
        send_telegram("✅ Prueba de insider_monitor.py: si ves esto, Telegram funciona.")
        return
    if args.reset and SEEN_FILE.exists():
        SEEN_FILE.unlink()
        print("seen_filings.json borrado.\n")

    tickers = [t.upper() for t in (args.tickers or DEFAULT_WATCHLIST)]
    filtros = []
    if args.min_shares:
        filtros.append(f"{args.min_shares:,.0f} acciones")
    if args.min_value:
        filtros.append(fmt_usd(args.min_value))
    minimo = "mínimo " + " y ".join(filtros) if filtros else "sin mínimo"
    print(f"Vigilando {len(tickers)} tickers | {minimo} | "
          f"últimos {args.days} días | Telegram: {'sí' if telegram else 'no'}\n")

    cik_map = ticker_to_cik()
    seen = load_seen()

    while True:
        scan(tickers, cik_map, args.days, args.min_shares, args.min_value, telegram, seen)
        save_seen(seen)
        if not args.loop:
            break
        print(f"-- próximo escaneo en {args.interval}s --\n")
        time.sleep(args.interval)


if __name__ == "__main__":
    main()
