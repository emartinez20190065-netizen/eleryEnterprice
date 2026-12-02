"""
Gamma Wall Scanner (swing): encuentra los contratos con mayor "GAMMA WALL" en las
cadenas de opciones de 1-2 semanas de SPY, QQQ y GLD.

Es tu columna de ThinkorSwim:
    Valor = OI * gamma * Spot^2 / 1,000,000     (solo OTM: call K > S, put K < S)
con el gamma calculado por Black-Scholes a partir de la IV de cada strike (yfinance).

USO:
  python gamma_wall_scanner.py                       -> SPY QQQ GLD, 2 semanas, envía a Telegram
  python gamma_wall_scanner.py --semanas=1           -> solo hasta 7 días
  python gamma_wall_scanner.py SPY QQQ NVDA          -> otros tickers
  python gamma_wall_scanner.py --top=15 --min-dte=2  -> top 15, sin 0DTE ni 1DTE
  python gamma_wall_scanner.py --no-telegram         -> solo consola
  python gamma_wall_scanner.py --loop=60             -> repite cada 60 min
  python gamma_wall_scanner.py --alertas --loop=30   -> solo escribe a Telegram si hay novedades:
        * el Call Wall o Put Wall swing (suma de vencimientos) cambió de strike
        * aparece un contrato del top con Vol/OI >= --voloi (default 1.0), una vez por día
        (la primera corrida manda el reporte completo como base)

pip install yfinance pandas numpy
"""
import html
import json
import math
import os
import sys
import time
import urllib.parse
import urllib.request
from datetime import datetime

import numpy as np
import pandas as pd
import yfinance as yf

# --- Telegram: el MISMO token y chat ID de tus otros scripts ---
TELEGRAM_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "")
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID", "")

DEFAULT_TICKERS = ["SPY", "QQQ", "GLD"]
R = 0.045  # tasa libre de riesgo aproximada
STATE_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "gamma_wall_state.json")

MESES = ["JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"]
DIAS = ["Lun", "Mar", "Mié", "Jue", "Vie", "Sáb", "Dom"]


# ------------------------------------------------------------------- cálculo
def bs_gamma(S, K, T, sigma, r=R):
    d1 = (np.log(S / K) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    pdf = np.exp(-0.5 * d1**2) / math.sqrt(2 * math.pi)
    return pdf / (S * sigma * np.sqrt(T))


def last_price(t) -> float:
    """Precio actual (fast_info); si falla, último cierre diario."""
    try:
        p = float(t.fast_info["last_price"])
        if p > 0:
            return p
    except Exception:
        pass
    return float(t.history(period="5d")["Close"].dropna().iloc[-1])


def contrato(sym: str, exp: str, strike: float, lado: str) -> str:
    """Etiqueta estilo ThinkorSwim: 'SPY 02NOV26 750 P'."""
    d = datetime.strptime(exp, "%Y-%m-%d")
    return f"{sym} {d.day:02d}{MESES[d.month - 1]}{d:%y} {strike:g} {lado[0]}"


def scan(sym: str, min_dte: int, max_dte: int):
    t = yf.Ticker(sym)
    spot = last_price(t)
    today = datetime.now().date()

    frames = []
    for exp in t.options:
        d = datetime.strptime(exp, "%Y-%m-%d").date()
        dte = (d - today).days
        if dte < min_dte or dte > max_dte:
            continue
        T = max(dte, 0.5) / 365
        ch = t.option_chain(exp)
        for lado, df in (("CALL", ch.calls), ("PUT", ch.puts)):
            df = df[(df["openInterest"] > 0) & (df["impliedVolatility"] > 0.01)]
            df = df[df["strike"] > spot] if lado == "CALL" else df[df["strike"] < spot]
            if df.empty:
                continue
            oi = df["openInterest"].values.astype(float)
            g = bs_gamma(spot, df["strike"].values, T, df["impliedVolatility"].values)
            vol = pd.to_numeric(df["volume"], errors="coerce").fillna(0).values
            frames.append(
                pd.DataFrame(
                    {
                        "Vence": exp,
                        "Dia": DIAS[d.weekday()],
                        "DTE": dte,
                        "Lado": lado,
                        "Strike": df["strike"].values,
                        "OI": oi.astype(int),
                        "Vol": vol.astype(int),
                        "Valor": oi * g * spot**2 / 1e6,
                    }
                )
            )

    if not frames:
        raise RuntimeError(f"sin vencimientos entre {min_dte} y {max_dte} días")

    d = pd.concat(frames, ignore_index=True)
    d["Dist %"] = (d["Strike"] / spot - 1) * 100
    d["Vol/OI"] = d["Vol"] / d["OI"]
    d["% total"] = d["Valor"] / d["Valor"].sum() * 100
    d["Contrato"] = [contrato(sym, e, k, l) for e, k, l in zip(d["Vence"], d["Strike"], d["Lado"])]
    return spot, d


# ------------------------------------------------------------------- reporte
def tabla_top(d: pd.DataFrame, n: int) -> pd.DataFrame:
    top = d.sort_values("Valor", ascending=False).head(n).copy()
    top["Nuevo"] = np.where(top["Vol/OI"] >= 1, "*", "")  # volumen >= OI: posiciones frescas hoy
    out = top[["Contrato", "Vence", "Dia", "DTE", "Dist %", "OI", "Vol", "Vol/OI", "Valor", "% total", "Nuevo"]].copy()
    out["Dist %"] = out["Dist %"].map(lambda x: f"{x:+.2f}")
    out["Vol/OI"] = out["Vol/OI"].map(lambda x: f"{x:.2f}")
    out["Valor"] = out["Valor"].map(lambda x: f"{x:,.1f}")
    out["% total"] = out["% total"].map(lambda x: f"{x:.1f}")
    return out


def muros_por_vencimiento(d: pd.DataFrame, sym: str) -> list:
    lines = []
    for exp, g in d.groupby("Vence"):
        dte, dia = int(g["DTE"].iloc[0]), g["Dia"].iloc[0]
        parts = []
        for lado in ("CALL", "PUT"):
            s = g[g["Lado"] == lado]
            if not s.empty:
                r = s.loc[s["Valor"].idxmax()]
                parts.append(f"{lado} {r['Strike']:g} ({r['Valor']:,.0f})")
        lines.append(f"{exp[5:]} {dia} (DTE {dte}): " + " | ".join(parts))
    return lines


def muros_agregados(d: pd.DataFrame) -> dict:
    """Muro swing por lado: strike con mayor valor sumando todos los vencimientos."""
    out = {}
    for lado, key in (("CALL", "call"), ("PUT", "put")):
        v = d[d["Lado"] == lado].groupby("Strike")["Valor"].sum()
        if not v.empty:
            out[key] = (float(v.idxmax()), float(v.max()))
    return out


def load_state():
    try:
        with open(STATE_FILE, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def save_state(state: dict):
    try:
        with open(STATE_FILE, "w", encoding="utf-8") as f:
            json.dump(state, f)
    except Exception as e:
        print(f"[!] No se pudo guardar el estado ({e})")


def reporte(sym: str, spot: float, d: pd.DataFrame, top: int):
    console = [f"\n=== {sym} | spot {spot:.2f} | {d['Vence'].nunique()} vencimientos ==="]
    console.append(tabla_top(d, top).to_string(index=False))
    console.append("(* = volumen de hoy >= OI: posicionamiento nuevo)")
    walls = muros_agregados(d)
    wl = " | ".join(f"{k.upper()} {v[0]:g} ({v[1]:,.0f})" for k, v in walls.items())
    console.append(f"\nMuro swing (suma de vencimientos): {wl}")
    console.append("\nMuro principal por vencimiento (valor entre paréntesis):")
    muros = muros_por_vencimiento(d, sym)
    console.extend(muros)

    tg = f"<b>{sym} - Gamma Wall swing</b> (spot {spot:.2f})\n"
    tg += f"Muro swing: <b>{html.escape(wl)}</b>\n"
    tg += "<pre>" + html.escape(tabla_top(d, min(top, 7))[["Contrato", "DTE", "Dist %", "Vol/OI", "Valor", "Nuevo"]].to_string(index=False)) + "</pre>"
    tg += "\n<pre>" + html.escape("\n".join(muros[:8])) + "</pre>"
    return "\n".join(console), tg


# ------------------------------------------------------------------- telegram
def tg_send(blocks):
    if not TELEGRAM_TOKEN or TELEGRAM_TOKEN.startswith("PEGA") or TELEGRAM_CHAT_ID.startswith("PEGA"):
        print("[!] Telegram sin configurar (token / chat ID) -> no se envió")
        return
    url = f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendMessage"
    for b in blocks:
        data = urllib.parse.urlencode(
            {"chat_id": TELEGRAM_CHAT_ID, "text": b[:4000], "parse_mode": "HTML"}
        ).encode()
        try:
            urllib.request.urlopen(urllib.request.Request(url, data=data), timeout=15).read()
        except Exception as e:
            print(f"[!] Telegram falló: {e}")
            return
    print("[ok] Reporte enviado a Telegram")


# ----------------------------------------------------------------------- main
def run(tickers, min_dte, max_dte, top, send_tg, alertas=False, voloi=1.0):
    state = load_state()
    today_s = datetime.now().strftime("%Y-%m-%d")
    new_state = {"_alerted": {"date": today_s, "keys": []}}
    if state and state.get("_alerted", {}).get("date") == today_s:
        new_state["_alerted"]["keys"] = list(state["_alerted"]["keys"])

    blocks, alerts = [], []
    for sym in tickers:
        try:
            spot, d = scan(sym, min_dte, max_dte)
        except Exception as e:
            print(f"[!] {sym}: {e}")
            continue
        console, tg = reporte(sym, spot, d, top)
        print(console)
        blocks.append(tg)

        walls = muros_agregados(d)
        new_state[sym] = {k: v[0] for k, v in walls.items()}

        if alertas and state is not None:
            prev = state.get(sym, {})
            for k, label in (("call", "CALL WALL"), ("put", "PUT WALL")):
                if k in walls and k in prev and prev[k] != walls[k][0]:
                    alerts.append(f"<b>{sym}</b> {label} swing cambió: {prev[k]:g} -> <b>{walls[k][0]:g}</b> (spot {spot:.2f})")
            for _, r in d.sort_values("Valor", ascending=False).head(top).iterrows():
                if r["Vol/OI"] >= voloi and r["Contrato"] not in new_state["_alerted"]["keys"]:
                    new_state["_alerted"]["keys"].append(r["Contrato"])
                    alerts.append(
                        f"<b>{html.escape(r['Contrato'])}</b> inusual: Vol/OI {r['Vol/OI']:.2f} "
                        f"(vol {int(r['Vol']):,} / OI {int(r['OI']):,}), valor {r['Valor']:,.1f}, "
                        f"{r['Dist %']:+.2f}% del spot"
                    )

    save_state(new_state)
    if not send_tg:
        return

    stamp = f"{datetime.now():%d/%m %H:%M}"
    if alertas and state is not None:
        if alerts:
            tg_send([f"<b>GAMMA WALL ALERTAS</b> {stamp}"] + alerts)
        else:
            print("[ok] Sin novedades -> no se envió nada")
    elif blocks:
        header = f"<b>GAMMA WALL SCANNER</b> {stamp} | {min_dte}-{max_dte} DTE\n* = vol >= OI (posiciones nuevas)"
        tg_send([header] + blocks)


def main():
    argv = sys.argv[1:]
    send = "--no-telegram" not in argv
    semanas, min_dte, top, loop, voloi = 2, 1, 10, None, 1.0
    alertas = "--alertas" in argv
    for a in argv:
        if a.startswith("--semanas="):
            semanas = int(a.split("=")[1])
        elif a.startswith("--min-dte="):
            min_dte = int(a.split("=")[1])
        elif a.startswith("--top="):
            top = int(a.split("=")[1])
        elif a.startswith("--voloi="):
            voloi = float(a.split("=")[1])
        elif a.startswith("--loop"):
            loop = float(a.split("=")[1]) if "=" in a else 60.0
    tickers = [a.upper() for a in argv if not a.startswith("-")] or DEFAULT_TICKERS
    max_dte = 7 * semanas

    while True:
        run(tickers, min_dte, max_dte, top, send, alertas, voloi)
        if loop is None:
            break
        print(f"\n(siguiente corrida en {loop:g} min)")
        time.sleep(loop * 60)


if __name__ == "__main__":
    main()
