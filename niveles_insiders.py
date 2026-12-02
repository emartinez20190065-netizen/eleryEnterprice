#!/usr/bin/env python3
"""
niveles_insiders.py - Niveles de precio donde los insiders vendieron o compraron.

Para un ticker, lee los Form 144 (avisos de venta) y los Form 4 (operaciones reales)
de EDGAR y calcula el nivel de cada operación:
  - Form 4  -> precio REAL promedio ponderado de la operación.
  - Form 144 -> precio APROXIMADO = valor de mercado declarado / acciones a vender.
                (solo si aún no aparece su Form 4; si ya apareció, se usa el real)

Luego agrupa los niveles cercanos en ZONAS y las muestra con su cantidad de acciones.
También genera:
  - niveles_<TICKER>.pine  (script de TradingView con las zonas dibujadas)

TELEGRAM: envía el resumen (zonas + operaciones) como mensaje y el archivo .pine
como documento. NO se genera ni se envía el CSV.

Uso:
    python niveles_insiders.py PLTR
    python niveles_insiders.py NVDA --days 180 --min-shares 20000 --zona 1.5
    python niveles_insiders.py AMD --sin-144
    python niveles_insiders.py AMD --no-telegram     (solo consola + archivo .pine)

Requisitos: python -m pip install requests
Debe estar en la MISMA carpeta que insider_monitor.py (usa su conexión a EDGAR y tu
SEC_USER_AGENT).
"""
import argparse
import html
import os
import xml.etree.ElementTree as ET
from collections import defaultdict
from datetime import date, datetime, timedelta
from pathlib import Path

import requests

# --- Telegram: variables de entorno, o los valores de aquí ---
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID", "")
TELEGRAM_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "")

try:
    from insider_monitor import get, ticker_to_cik, recent_filings
except ImportError:
    raise SystemExit("Pon este archivo en la misma carpeta que insider_monitor.py")


# ----------------------------- UTILIDADES -----------------------------------
def fmt_usd(x: float) -> str:
    if x >= 1e9:
        return f"${x / 1e9:.2f}B"
    if x >= 1e6:
        return f"${x / 1e6:.2f}M"
    return f"${x / 1e3:.0f}K"


def _num(text):
    try:
        return float(str(text).replace(",", "").replace("$", "").strip())
    except (ValueError, TypeError):
        return None


def _fecha(text):
    for fmt in ("%m/%d/%Y", "%Y-%m-%d"):
        try:
            return datetime.strptime(str(text).strip(), fmt).date()
        except ValueError:
            pass
    return None


def _txt(node, path):
    el = node.find(path)
    return el.text.strip() if el is not None and el.text else None


# ----------------------------- PARSERS --------------------------------------
def parse_144(xml_bytes: bytes, filing_date: date) -> list[dict]:
    """Un evento por cada bloque 'securitiesInformation' del Form 144."""
    root = ET.fromstring(xml_bytes)
    for el in root.iter():  # quita namespaces
        el.tag = el.tag.split("}")[-1]

    seller = None
    for el in root.iter():
        if "nameofpersonforwhoseaccount" in el.tag.lower() and el.text and el.text.strip():
            seller = el.text.strip()
            break

    bloques = [el for el in root.iter() if el.tag.lower() == "securitiesinformation"] or [root]
    eventos = []
    for b in bloques:
        shares = value = None
        sale_date = None
        for el in b.iter():
            t = el.tag.lower()
            txt = (el.text or "").strip()
            if not txt:
                continue
            if "noofunitssold" in t:
                shares = _num(txt)
            elif "aggregatemarketvalue" in t:
                value = _num(txt)
            elif "approxsaledate" in t:
                sale_date = _fecha(txt)
        if shares and value:
            eventos.append({
                "fuente": "144", "date": sale_date or filing_date, "owner": seller or "?",
                "side": "VENTA", "shares": shares, "price": value / shares, "value": value,
                "plan": False,
            })
    return eventos


def parse_form4(xml_bytes: bytes, filing_date: date) -> list[dict]:
    """Una fila por (fecha, tipo) con acciones y precio promedio ponderado."""
    root = ET.fromstring(xml_bytes)
    owner = " / ".join(
        _txt(ro, "reportingOwnerId/rptOwnerName") or "?" for ro in root.findall("reportingOwner")
    ) or "?"
    notas = " ".join((f.text or "") for f in root.iter("footnote")).lower()
    plan = "10b5-1" in notas

    agg = defaultdict(lambda: {"shares": 0.0, "value": 0.0})
    for t in root.findall("nonDerivativeTable/nonDerivativeTransaction"):
        code = _txt(t, "transactionCoding/transactionCode")
        if code not in ("P", "S"):
            continue
        shares = _num(_txt(t, "transactionAmounts/transactionShares/value")) or 0.0
        price = _num(_txt(t, "transactionAmounts/transactionPricePerShare/value")) or 0.0
        if shares <= 0 or price <= 0:
            continue
        d = _fecha(_txt(t, "transactionDate/value")) or filing_date
        agg[(d, code)]["shares"] += shares
        agg[(d, code)]["value"] += shares * price

    return [{
        "fuente": "Form 4", "date": d, "owner": owner,
        "side": "COMPRA" if code == "P" else "VENTA",
        "shares": a["shares"], "price": a["value"] / a["shares"], "value": a["value"],
        "plan": plan,
    } for (d, code), a in agg.items()]


# ----------------------------- LÓGICA ---------------------------------------
def ya_confirmado(e144: dict, eventos_f4: list[dict]) -> bool:
    """El 144 ya tiene su Form 4 si hay una venta real parecida (±10% acciones, -3/+7 días)."""
    for e in eventos_f4:
        if e["side"] != "VENTA":
            continue
        dif = abs(e["shares"] - e144["shares"]) / e144["shares"]
        dias = (e["date"] - e144["date"]).days
        if dif <= 0.10 and -3 <= dias <= 7:
            return True
    return False


def agrupar_zonas(eventos: list[dict], pct: float) -> list[dict]:
    zonas = []
    for lado in ("VENTA", "COMPRA"):
        evs = sorted((e for e in eventos if e["side"] == lado), key=lambda e: e["price"])
        grupo = []

        def cerrar():
            if not grupo:
                return
            shares = sum(e["shares"] for e in grupo)
            value = sum(e["value"] for e in grupo)
            zonas.append({
                "side": lado, "shares": shares, "value": value, "avg": value / shares,
                "lo": min(e["price"] for e in grupo), "hi": max(e["price"] for e in grupo),
                "n": len(grupo), "ultima": max(e["date"] for e in grupo),
                "aprox": any(e["fuente"] == "144" for e in grupo),
            })

        for e in evs:
            if grupo and e["price"] > grupo[0]["price"] * (1 + pct / 100):
                cerrar()
                grupo = []
            grupo.append(e)
        cerrar()
    return sorted(zonas, key=lambda z: -z["avg"])


def generar_pine(ticker: str, zonas: list[dict]) -> str:
    out = [
        "//@version=5",
        f'indicator("Niveles insiders {ticker}", overlay=true, max_lines_count=100, max_labels_count=100)',
        "// Rojo = ventas de insiders | Verde = compras | (aprox) = incluye Form 144 sin confirmar",
        "if barstate.islast",
    ]
    for z in zonas:
        col = "color.red" if z["side"] == "VENTA" else "color.green"
        aprox = " (aprox)" if z["aprox"] else ""
        texto = f'{z["side"]} {z["shares"]:,.0f} acc | {z["avg"]:.2f} | {fmt_usd(z["value"])}{aprox}'
        y = f'{z["avg"]:.2f}'
        out.append(f"    line.new(bar_index - 30, {y}, bar_index, {y}, extend=extend.right, "
                   f"color={col}, style=line.style_dashed)")
        out.append(f'    label.new(bar_index, {y}, "{texto}", style=label.style_label_left, '
                   f"color=color.new({col}, 75), textcolor={col}, size=size.small)")
    return "\n".join(out) + "\n"


# ----------------------------- TELEGRAM -------------------------------------
def _tg_ok() -> bool:
    if not TELEGRAM_TOKEN or not TELEGRAM_CHAT_ID:
        print("[!] Telegram sin configurar (token / chat ID) -> no se envió")
        return False
    return True


def tg_texto(bloques: list[str]) -> None:
    """Envía bloques HTML agrupados en mensajes de <= ~3800 caracteres."""
    if not _tg_ok():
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
                                         "parse_mode": "HTML"}, timeout=20)
            r.raise_for_status()
        except requests.RequestException as e:
            print(f"[!] Telegram falló (mensaje): {e}")
            return
    print("[ok] Resumen enviado a Telegram")


def tg_archivo(path: Path, caption: str) -> None:
    if not _tg_ok():
        return
    url = f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendDocument"
    try:
        with path.open("rb") as fh:
            r = requests.post(url, data={"chat_id": TELEGRAM_CHAT_ID, "caption": caption},
                              files={"document": (path.name, fh)}, timeout=30)
        r.raise_for_status()
        print(f"[ok] {path.name} enviado a Telegram")
    except requests.RequestException as e:
        print(f"[!] Telegram falló (archivo): {e}")


def bloques_telegram(tk: str, days: int, zonas: list[dict], usados: list[dict], zona_pct: float) -> list[str]:
    z_lines = [f"{'Lado':<7}{'Nivel':>9}{'Acciones':>11}{'Valor':>8}{'Ops':>4}  Ultima"]
    for z in zonas:
        marca = "~" if z["aprox"] else " "
        z_lines.append(f"{z['side']:<7}{'$' + format(z['avg'], ',.2f') + marca:>9}"
                       f"{z['shares']:>11,.0f}{fmt_usd(z['value']):>8}{z['n']:>4}  {z['ultima'].strftime('%d/%m')}")

    o_lines = [f"{'Fecha':<6}{'Tipo':<7}{'Acciones':>10}{'Nivel':>9}{'Valor':>8}  Insider"]
    for e in usados[:25]:
        nivel = f"${e['price']:,.2f}" + ("~" if e["fuente"] == "144" else " ")
        plan = " [10b5-1]" if e["plan"] else ""
        o_lines.append(f"{e['date'].strftime('%d/%m'):<6}{e['side']:<7}{e['shares']:>10,.0f}"
                       f"{nivel:>9}{fmt_usd(e['value']):>8}  {e['owner'][:22]}{plan}")

    ventas = sum(z["value"] for z in zonas if z["side"] == "VENTA")
    compras = sum(z["value"] for z in zonas if z["side"] == "COMPRA")
    hora = datetime.now().strftime("%d/%m %H:%M")
    return [
        f"<b>INSIDERS {html.escape(tk)}</b> - ultimos {days} dias | {hora}\n"
        f"Ventas: {fmt_usd(ventas)} | Compras: {fmt_usd(compras)}",
        f"<b>Zonas</b> (niveles dentro de {zona_pct}% agrupados)\n<pre>{html.escape(chr(10).join(z_lines))}</pre>",
        f"<b>Operaciones</b> (mas recientes primero)\n<pre>{html.escape(chr(10).join(o_lines))}</pre>",
        "~ = nivel aproximado de un Form 144 sin Form 4 (no es precio de ejecucion)",
    ]


# ----------------------------- MAIN -----------------------------------------
def main():
    ap = argparse.ArgumentParser(description="Niveles de precio de compras/ventas de insiders")
    ap.add_argument("ticker", help="Ticker, por ejemplo PLTR")
    ap.add_argument("--days", type=int, default=90, help="Días hacia atrás (default 90)")
    ap.add_argument("--min-shares", type=float, default=10000, help="Acciones mínimas por operación (default 10000)")
    ap.add_argument("--zona", type=float, default=1.0, help="%% para agrupar niveles cercanos (default 1.0)")
    ap.add_argument("--sin-144", action="store_true", help="Usar solo Form 4 (precios reales)")
    ap.add_argument("--carpeta", default=".", help="Carpeta donde guardar el .pine")
    ap.add_argument("--no-telegram", action="store_true", help="No enviar nada a Telegram")
    args = ap.parse_args()

    tk = args.ticker.upper()
    cik = ticker_to_cik().get(tk)
    if not cik:
        raise SystemExit(f"{tk} no se encontró en EDGAR (los ETFs no tienen insiders)")

    since = (date.today() - timedelta(days=args.days)).isoformat()
    filings = list(recent_filings(cik, since))
    print(f"{tk}: {len(filings)} filings (Form 4 / 144) en los últimos {args.days} días. Leyendo...\n")

    f4, f144 = [], []
    for f in filings:
        fdate = datetime.strptime(f["date"], "%Y-%m-%d").date()
        try:
            contenido = get(f["xml_url"]).content
            if f["form"] == "144":
                if not args.sin_144:
                    f144 += parse_144(contenido, fdate)
            else:
                f4 += parse_form4(contenido, fdate)
        except (requests.RequestException, ET.ParseError) as e:
            print(f"  no pude leer {f['acc']}: {e}")

    f4 = [e for e in f4 if e["shares"] >= args.min_shares]
    f144 = [e for e in f144 if e["shares"] >= args.min_shares]
    pendientes = [e for e in f144 if not ya_confirmado(e, f4)]
    omitidos = len(f144) - len(pendientes)
    usados = sorted(f4 + pendientes, key=lambda e: e["date"], reverse=True)

    if not usados:
        print("No hay operaciones que cumplan el mínimo de acciones en ese período.")
        return

    print("OPERACIONES (más recientes primero)")
    print(f"{'Fecha':<11}{'Tipo':<8}{'Fuente':<8}{'Acciones':>12}{'Nivel':>10}{'Valor':>10}  Insider")
    for e in usados:
        nivel = f"${e['price']:,.2f}" + ("~" if e["fuente"] == "144" else " ")
        extra = " [plan 10b5-1]" if e["plan"] else ""
        print(f"{e['date'].isoformat():<11}{e['side']:<8}{e['fuente']:<8}{e['shares']:>12,.0f}"
              f"{nivel:>10}{fmt_usd(e['value']):>10}  {e['owner']}{extra}")
    print("\n~ = nivel aproximado de un Form 144 todavía sin Form 4 (no es precio de ejecución)")
    if omitidos:
        print(f"({omitidos} aviso(s) 144 omitidos porque ya aparecen como Form 4 con precio real)")

    zonas = agrupar_zonas(usados, args.zona)
    print(f"\nZONAS (niveles dentro de {args.zona}% agrupados, de mayor a menor precio)")
    print(f"{'Lado':<8}{'Nivel medio':>12}{'Rango':>22}{'Acciones':>12}{'Valor':>10}{'Ops':>5}  Última")
    for z in zonas:
        rango = f"${z['lo']:,.2f}-${z['hi']:,.2f}"
        marca = "~" if z["aprox"] else " "
        print(f"{z['side']:<8}{'$' + format(z['avg'], ',.2f') + marca:>12}{rango:>22}"
              f"{z['shares']:>12,.0f}{fmt_usd(z['value']):>10}{z['n']:>5}  {z['ultima'].isoformat()}")

    carpeta = Path(args.carpeta)
    carpeta.mkdir(parents=True, exist_ok=True)
    pine_path = carpeta / f"niveles_{tk}.pine"
    pine_path.write_text(generar_pine(tk, zonas), encoding="utf-8")
    print(f"\nGuardado: {pine_path}")
    print("TradingView: abre el Pine Editor, pega el contenido del .pine y pulsa 'Add to chart'.")

    if not args.no_telegram:
        tg_texto(bloques_telegram(tk, args.days, zonas, usados, args.zona))
        tg_archivo(pine_path, f"TradingView {tk}: Pine Editor > pegar > Add to chart")


if __name__ == "__main__":
    main()
