#!/usr/bin/env python3
"""
radar_insiders.py - Radar de ventas y compras grandes de insiders en TODO el mercado.

Lee los filings más recientes de EDGAR (Form 144 = aviso de venta, Form 4 = operación
real), calcula el tamaño de cada operación y te avisa solo de las grandes. Después usas
niveles_insiders.py con el ticker que te interese para dibujar los niveles.

  - Form 144: nivel APROXIMADO = valor de mercado declarado / acciones.
  - Form 4:   precio REAL promedio ponderado (compras P y ventas S).

Modos:
  python radar_insiders.py                    # EN VIVO + reporte a Telegram (por defecto)
  python radar_insiders.py --loop             # repite cada 5 min y manda cada reporte a Telegram
  python radar_insiders.py --dias 3           # HISTÓRICO: revisa los últimos 3 días
  python radar_insiders.py --solo-144         # solo avisos de venta (mucho más rápido)
  python radar_insiders.py --min-valor 20000000 --min-compra 250000
  python radar_insiders.py --no-telegram      # solo consola

TELEGRAM (activado por defecto): cada escaneo con operaciones grandes manda
  1) las alertas (agrupadas en pocos mensajes) y 2) el RESUMEN POR TICKER.
  Con --loop, si no hay nada nuevo no manda nada (para no llenarte el chat).

Requisitos: python -m pip install requests
Debe estar en la MISMA carpeta que insider_monitor.py y niveles_insiders.py.
"""
import argparse
import csv
import html
import json
import os
import re
import time
import xml.etree.ElementTree as ET
from collections import defaultdict
from datetime import date, datetime, timedelta
from pathlib import Path

import requests

try:
    from insider_monitor import get, ticker_to_cik
    from niveles_insiders import parse_144, parse_form4, ya_confirmado, fmt_usd
except ImportError:
    raise SystemExit("Pon este archivo en la misma carpeta que insider_monitor.py y niveles_insiders.py")

# --- Telegram: variables de entorno, o los valores de aquí ---
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID", "")
TELEGRAM_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "")

BASE = "https://www.sec.gov/Archives/"
ATOM = "{http://www.w3.org/2005/Atom}"
VISTO_FILE = Path("radar_visto.json")
CSV_FILE = Path("radar_insiders.csv")


# ----------------------------- FUENTES --------------------------------------
def _acc_con_guiones(acc18: str) -> str:
    return f"{acc18[:10]}-{acc18[10:12]}-{acc18[12:]}"


def filings_en_vivo(tipos: list[str], paginas: int) -> dict:
    """Últimos filings publicados (feed 'Latest Filings' de EDGAR)."""
    out = {}
    for tipo in tipos:
        for p in range(paginas):
            url = ("https://www.sec.gov/cgi-bin/browse-edgar?action=getcurrent"
                   f"&type={tipo}&company=&dateb=&owner=include&start={p * 100}&count=100&output=atom")
            try:
                root = ET.fromstring(get(url).content)
            except (requests.RequestException, ET.ParseError) as e:
                print(f"  feed {tipo} pág {p + 1}: {e}")
                break
            entradas = root.findall(f"{ATOM}entry")
            if not entradas:
                break
            for en in entradas:
                cat = en.find(f"{ATOM}category")
                forma = cat.get("term") if cat is not None else (en.findtext(f"{ATOM}title") or "").split(" - ")[0]
                forma = (forma or "").strip()
                if forma not in ("144", "4", "4/A"):  # el filtro de EDGAR por tipo es por prefijo (cuela 424B5...)
                    continue
                link = en.find(f"{ATOM}link")
                m = re.search(r"/data/(\d+)/(\d{18})/", link.get("href") if link is not None else "")
                if not m:
                    continue
                cik, acc = int(m.group(1)), _acc_con_guiones(m.group(2))
                fecha = (en.findtext(f"{ATOM}updated") or "")[:10]
                try:
                    d = datetime.strptime(fecha, "%Y-%m-%d").date()
                except ValueError:
                    d = date.today()
                info = out.setdefault(acc, {"forma": forma, "date": d, "ciks": set(),
                                            "txt_url": f"{BASE}edgar/data/{cik}/{acc}.txt"})
                info["ciks"].add(cik)
    return out


def filings_historico(dias: int, tipos: list[str]) -> dict:
    """Índice diario de EDGAR (master.AAAAMMDD.idx) de los últimos N días."""
    out = {}
    for n in range(dias, -1, -1):
        dia = date.today() - timedelta(days=n)
        if dia.weekday() >= 5:
            continue
        q = (dia.month - 1) // 3 + 1
        url = f"{BASE}edgar/daily-index/{dia.year}/QTR{q}/master.{dia:%Y%m%d}.idx"
        try:
            texto = get(url).text
        except requests.RequestException:
            print(f"  {dia}: índice no disponible (feriado o aún no publicado)")
            continue
        formas = set(tipos) | ({"4/A"} if "4" in tipos else set())
        for linea in texto.splitlines():
            partes = linea.split("|")
            if len(partes) != 5 or partes[2] not in formas:
                continue
            cik, _nombre, forma, _fecha, archivo = partes
            m = re.search(r"(\d{10}-\d{2}-\d{6})\.txt", archivo)
            if not (m and cik.isdigit()):
                continue
            info = out.setdefault(m.group(1), {"forma": forma, "date": dia, "ciks": set(),
                                               "txt_url": BASE + archivo})
            info["ciks"].add(int(cik))
    return out


# ----------------------------- ANÁLISIS -------------------------------------
def extraer_xml(texto: str):
    i = texto.find("<XML>")
    j = texto.find("</XML>", i + 1)
    if i < 0 or j < 0:
        return None
    return texto[i + 5:j].strip().encode("utf-8")


def analizar(acc: str, info: dict, cik_ticker: dict, args) -> list[dict]:
    try:
        texto = get(info["txt_url"]).text
    except requests.RequestException as e:
        print(f"  no pude leer {acc}: {e}")
        return []
    xml = extraer_xml(texto)
    if xml is None:
        return []
    try:
        evs = parse_144(xml, info["date"]) if info["forma"] == "144" else parse_form4(xml, info["date"])
    except ET.ParseError:
        return []

    ticker = next((cik_ticker[c] for c in info["ciks"] if c in cik_ticker), None)
    if not ticker:
        m = re.search(r"<issuerTradingSymbol>\s*([^<\s]+)", texto) or re.search(r"<issuerName>\s*([^<]+)", texto)
        ticker = m.group(1).strip().upper() if m else "?"
    cik = sorted(info["ciks"])[0]
    index_url = f"{BASE}edgar/data/{cik}/{acc.replace('-', '')}/{acc}-index.htm"

    out = []
    for e in evs:
        if e["shares"] < args.min_shares:
            continue
        minimo = args.min_compra if e["side"] == "COMPRA" else args.min_valor
        if e["value"] >= minimo:
            out.append({**e, "ticker": ticker, "acc": acc, "index_url": index_url})
    return out


def depurar(eventos: list[dict]) -> list[dict]:
    """Quita los avisos 144 que ya tienen su Form 4 (precio real) en esta misma corrida."""
    por_ticker = defaultdict(list)
    for e in eventos:
        por_ticker[e["ticker"]].append(e)
    out = []
    for evs in por_ticker.values():
        f4 = [e for e in evs if e["fuente"] == "Form 4"]
        out += [e for e in evs if not (e["fuente"] == "144" and ya_confirmado(e, f4))]
    return sorted(out, key=lambda e: -e["value"])


# ----------------------------- SALIDA ---------------------------------------
def mensaje(e: dict) -> str:
    icono = "🟢" if e["side"] == "COMPRA" else "🔴"
    aprox = "~" if e["fuente"] == "144" else ""
    tipo = "aviso 144 (nivel aproximado)" if e["fuente"] == "144" else "Form 4 (precio real)"
    plan = " | plan 10b5-1" if e["plan"] else ""
    return (
        f"{icono} RADAR {e['side']} {e['ticker']} - {e['shares']:,.0f} acc a {aprox}${e['price']:,.2f} = {fmt_usd(e['value'])}\n"
        f"{e['owner']} | {tipo}{plan}\n"
        f"Fecha: {e['date']} | {e['index_url']}\n"
        f"Niveles: python niveles_insiders.py {e['ticker']}"
    )


def resumen(eventos: list[dict]) -> str:
    """Imprime el resumen por ticker y devuelve la tabla (para Telegram)."""
    por = defaultdict(lambda: {"ventas": 0.0, "compras": 0.0, "n": 0})
    for e in eventos:
        por[e["ticker"]]["ventas" if e["side"] == "VENTA" else "compras"] += e["value"]
        por[e["ticker"]]["n"] += 1
    orden = sorted(por.items(), key=lambda kv: -(kv[1]["ventas"] + kv[1]["compras"]))
    lineas = [f"{'Ticker':<8}{'Ventas':>10}{'Compras':>10}{'Ops':>5}"]
    for tk, d in orden:
        v = fmt_usd(d["ventas"]) if d["ventas"] else "-"
        c = fmt_usd(d["compras"]) if d["compras"] else "-"
        lineas.append(f"{tk:<8}{v:>10}{c:>10}{d['n']:>5}")
    tabla = "\n".join(lineas)
    print("RESUMEN POR TICKER")
    print(tabla)
    print("\nSiguiente paso (dibujar los niveles):")
    for tk, _ in orden[:5]:
        print(f"  python niveles_insiders.py {tk}")
    return tabla


def tg_enviar(bloques: list[str]) -> None:
    """Envía bloques HTML agrupados en mensajes de <= ~3800 caracteres."""
    if not TELEGRAM_TOKEN or not TELEGRAM_CHAT_ID:
        print("[!] Telegram sin configurar (token / chat ID) -> no se envió")
        return
    msgs, cur = [], ""
    for b in bloques:
        b = b[:3800]
        if cur and len(cur) + len(b) + 2 > 3800:
            msgs.append(cur)
            cur = ""
        cur = f"{cur}\n\n{b}" if cur else b
    if cur:
        msgs.append(cur)
    url = f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendMessage"
    for m in msgs:
        try:
            r = requests.post(url, data={"chat_id": TELEGRAM_CHAT_ID, "text": m,
                                         "parse_mode": "HTML",
                                         "disable_web_page_preview": "true"}, timeout=20)
            r.raise_for_status()
        except requests.RequestException as e:
            print(f"[!] Telegram falló: {e}")
            return
    print(f"[ok] Reporte enviado a Telegram ({len(msgs)} mensaje(s))")


def guardar_csv(eventos: list[dict]):
    nuevo = not CSV_FILE.exists()
    with CSV_FILE.open("a", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        if nuevo:
            w.writerow(["fecha", "ticker", "tipo", "fuente", "acciones", "nivel", "valor_usd", "insider", "acc"])
        for e in eventos:
            w.writerow([e["date"], e["ticker"], e["side"], e["fuente"], f"{e['shares']:.0f}",
                        f"{e['price']:.2f}", f"{e['value']:.0f}", e["owner"], e["acc"]])


def cargar_visto() -> set:
    if VISTO_FILE.exists():
        try:
            return set(json.loads(VISTO_FILE.read_text()))
        except json.JSONDecodeError:
            pass
    return set()


# ----------------------------- MAIN -----------------------------------------
def escanear(args, cik_ticker: dict, visto: set) -> list[dict]:
    tipos = ["144"] if args.solo_144 else ["144", "4"]
    filings = filings_historico(args.dias, tipos) if args.dias else filings_en_vivo(tipos, args.paginas)
    nuevos = {a: i for a, i in filings.items() if a not in visto}
    print(f"{len(filings)} filings en la fuente, {len(nuevos)} nuevos. Leyendo...")
    eventos = []
    for acc, info in nuevos.items():
        eventos += analizar(acc, info, cik_ticker, args)
        visto.add(acc)
    return depurar(eventos)


def main():
    ap = argparse.ArgumentParser(description="Radar de ventas/compras grandes de insiders (EDGAR)")
    ap.add_argument("--dias", type=int, default=0, help="Modo histórico: últimos N días (default: en vivo)")
    ap.add_argument("--paginas", type=int, default=2, help="Modo en vivo: páginas de 100 filings por tipo (default 2)")
    ap.add_argument("--solo-144", action="store_true", help="Solo avisos 144 (más rápido; sin compras)")
    ap.add_argument("--min-valor", type=float, default=5_000_000, help="USD mínimo para ventas/144 (default 5000000)")
    ap.add_argument("--min-compra", type=float, default=100_000, help="USD mínimo para compras (default 100000)")
    ap.add_argument("--min-shares", type=float, default=0, help="Acciones mínimas (default 0)")
    ap.add_argument("--telegram", action="store_true", help="(ya es el comportamiento por defecto)")
    ap.add_argument("--no-telegram", action="store_true", help="No enviar nada a Telegram")
    ap.add_argument("--loop", action="store_true", help="Repetir el escaneo continuamente")
    ap.add_argument("--interval", type=int, default=300, help="Segundos entre escaneos con --loop (default 300)")
    ap.add_argument("--reset", action="store_true", help="Olvidar los filings ya vistos")
    args = ap.parse_args()

    if args.reset and VISTO_FILE.exists():
        VISTO_FILE.unlink()
    cik_ticker = {c: t for t, c in ticker_to_cik().items()}
    visto = cargar_visto()
    modo = f"histórico {args.dias} días" if args.dias else "en vivo"
    print(f"Radar {modo} | ventas >= {fmt_usd(args.min_valor)} | compras >= {fmt_usd(args.min_compra)}\n")

    while True:
        eventos = escanear(args, cik_ticker, visto)
        VISTO_FILE.write_text(json.dumps(sorted(visto)))
        if eventos:
            print()
            alertas = []
            for e in eventos:
                msg = mensaje(e)
                print(msg + "\n")
                alertas.append(html.escape(msg))
            guardar_csv(eventos)
            tabla = resumen(eventos)
            if not args.no_telegram:
                hora = datetime.now().strftime("%d/%m %H:%M")
                tg_enviar(
                    [f"<b>RADAR INSIDERS</b> {hora} - {len(eventos)} operacion(es) grande(s) ({modo})"]
                    + alertas
                    + [f"<b>Resumen por ticker</b>\n<pre>{html.escape(tabla)}</pre>"]
                )
        else:
            print("Sin operaciones grandes nuevas.")
        if not args.loop:
            break
        print(f"\n-- próximo escaneo en {args.interval}s --\n")
        time.sleep(args.interval)


if __name__ == "__main__":
    main()
