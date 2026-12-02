"""
Ranking de "quién se mueve más hoy".

USO:
  python ranking_volatilidad.py                  -> ES, NQ, YM, GC (futuros) + liquidez Fed
  python ranking_volatilidad.py TSLA             -> una acción
  python ranking_volatilidad.py TSLA NVDA AAPL   -> varias acciones, rankeadas

  Flags:  --no-telegram   solo imprime en consola (por defecto TAMBIÉN envía a Telegram)
          --loop=15       repite cada 15 min (cambia el número); Ctrl+C para parar

Movimiento esperado (%) = mezcla de:
  1) Volatilidad implícita (VIX/VXN/VXD/GVZ en índices; IV ATM de la acción) -> IV / sqrt(252)
  2) ATR(14) diario en %
  3) Rango overnight (acciones: after-hours + premarket) vs promedio 20 días (ajuste 0.6x-1.6x)
  4) Régimen de GEX (yfinance + Black-Scholes, solo OTM, 0DTE/1DTE o vencimiento más cercano)
     - GEX neto negativo -> dealers amplifican (multiplicador > 1)
     - GEX neto positivo -> dealers frenan     (multiplicador < 1)

pip install yfinance pandas numpy
"""
import html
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

# nombre -> (futuro, índice de vol implícita, ETF con opciones para el GEX)
INDICES = {
    "ES (S&P500)": ("ES=F", "^VIX", "SPY"),
    "NQ (Nasdaq)": ("NQ=F", "^VXN", "QQQ"),
    "YM (US30)":   ("YM=F", "^VXD", "DIA"),
    "GC (Oro)":    ("GC=F", "^GVZ", "GLD"),
}

# --- Telegram: usa el MISMO token y chat ID de tus otros scripts ---
# (variables de entorno, o pega los valores aquí)
TELEGRAM_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "")
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID", "")

R = 0.045            # tasa libre de riesgo aproximada
MAX_DTE = 1          # 0DTE y 1DTE (si no hay, usa el vencimiento más cercano)
GEX_STRENGTH = 0.25  # cuánto mueve el GEX el ranking (+-25% max.)


# ---------------------------------------------------------------- volatilidad
def atr_pct(d: pd.DataFrame, n: int = 14) -> float:
    pc = d["Close"].shift()
    tr = pd.concat(
        [d["High"] - d["Low"], (d["High"] - pc).abs(), (d["Low"] - pc).abs()], axis=1
    ).max(axis=1)
    return float(tr.rolling(n).mean().iloc[-1] / d["Close"].iloc[-1] * 100)


def overnight_ratio(h: pd.DataFrame, kind: str = "fut"):
    """
    Rango fuera del horario regular de hoy vs promedio de 20 sesiones.
      fut  : 18:00 ET -> 09:00 ET
      stock: after-hours (16:00+) del día previo + premarket (hasta 09:00 ET)
    """
    h = h.tz_convert("America/New_York")
    shift = 6 if kind == "fut" else 8
    sess = (h.index + pd.Timedelta(hours=shift)).normalize()
    dow = sess.dayofweek
    sess = sess + pd.to_timedelta(np.where(dow == 5, 2, np.where(dow == 6, 1, 0)), unit="D")
    h = h.assign(sess=sess, hr=h.index.hour)
    mask = (h["hr"] < 9) if kind == "fut" else ((h["hr"] < 9) | (h["hr"] >= 16))
    g = h[mask].groupby("sess")
    on = ((g["High"].max() - g["Low"].min()) / g["Close"].last() * 100).dropna()
    if len(on) < 5:
        raise ValueError("pocos datos fuera de horario")
    today, base = on.iloc[-1], on.iloc[-21:-1].mean()
    return float(today / base), float(today)


def implied_move_pct(iv_ticker: str) -> float:
    iv = yf.Ticker(iv_ticker).history(period="5d")["Close"].dropna().iloc[-1]
    return float(iv / np.sqrt(252))


def stock_iv_move(t: yf.Ticker, spot: float) -> float:
    """IV ATM (promedio call/put) del vencimiento más cercano con >=1 día -> % diario."""
    today = datetime.now().date()
    exps = [(e, (datetime.strptime(e, "%Y-%m-%d").date() - today).days) for e in t.options]
    exps = [(e, d) for e, d in exps if d >= 0]
    if not exps:
        raise ValueError("sin opciones")
    pick = [e for e, d in exps if d >= 1]
    exp = pick[0] if pick else exps[0][0]
    ch = t.option_chain(exp)
    ivs = []
    for df in (ch.calls, ch.puts):
        df = df[df["impliedVolatility"] > 0.01]
        if df.empty:
            continue
        k = (df["strike"] - spot).abs().idxmin()
        ivs.append(float(df.loc[k, "impliedVolatility"]))
    if not ivs:
        raise ValueError("sin IV ATM")
    return float(np.mean(ivs) * 100 / np.sqrt(252))


def earnings_flag(t: yf.Ticker) -> str:
    try:
        cal = t.calendar
        d = cal.get("Earnings Date") if isinstance(cal, dict) else None
        if d:
            days = (pd.Timestamp(d[0]).date() - datetime.now().date()).days
            if 0 <= days <= 2:
                return f"!! earnings en {days}d"
    except Exception:
        pass
    return ""


# ------------------------------------------------------------------------ GEX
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


def gex_profile(sym: str):
    """
    Mismo método de tu extractor: valor = OI * gamma * Spot^2 / 1e6, solo OTM
    (call: strike > spot, put: strike < spot). Calls suman, puts restan.
    Devuelve (ratio_neto [-1..1], call_wall, put_wall, pin, spot, vencimientos).
    """
    t = yf.Ticker(sym)
    spot = last_price(t)
    today = datetime.now().date()

    exps = [(e, (datetime.strptime(e, "%Y-%m-%d").date() - today).days) for e in t.options]
    exps = [(e, d) for e, d in exps if d >= 0]
    sel = [(e, d) for e, d in exps if d <= MAX_DTE]
    if not sel and exps:   # fin de semana / sin 0-1DTE -> el más cercano
        sel = [exps[0]]

    rows = []
    for exp, dte in sel:
        T = max(dte, 0.5) / 365
        ch = t.option_chain(exp)
        for kind, df in (("C", ch.calls), ("P", ch.puts)):
            df = df[(df["openInterest"] > 0) & (df["impliedVolatility"] > 0.01)]
            df = df[df["strike"] > spot] if kind == "C" else df[df["strike"] < spot]
            if df.empty:
                continue
            g = bs_gamma(spot, df["strike"].values, T, df["impliedVolatility"].values)
            val = df["openInterest"].values * g * spot**2 / 1e6
            rows.append(pd.DataFrame({"strike": df["strike"].values, "kind": kind, "val": val}))

    if not rows:
        raise RuntimeError("sin cadena de opciones utilizable")

    d = pd.concat(rows)
    calls = d[d.kind == "C"].groupby("strike")["val"].sum()
    puts = d[d.kind == "P"].groupby("strike")["val"].sum()
    tot = d.groupby("strike")["val"].sum()

    ratio = float((calls.sum() - puts.sum()) / (calls.sum() + puts.sum()))
    used = ", ".join(e for e, _ in sel)
    return ratio, float(calls.idxmax()), float(puts.idxmax()), float(tot.idxmax()), spot, used


# ------------------------------------------------------------------- liquidez
def fred(series_id: str) -> pd.Series:
    url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}"
    s = pd.read_csv(url, index_col=0, parse_dates=True).iloc[:, 0]
    return pd.to_numeric(s, errors="coerce").dropna()


def net_liquidity():
    """Balance Fed (WALCL) - TGA (WTREGEN) - Reverse Repo (RRPONTSYD), miles de millones USD."""
    walcl, tga, rrp = fred("WALCL"), fred("WTREGEN"), fred("RRPONTSYD")
    df = pd.concat([walcl / 1e3, tga / 1e3, rrp], axis=1, keys=["walcl", "tga", "rrp"], sort=True)
    df = df.loc["2025-01-01":].ffill().dropna()
    net = df["walcl"] - df["tga"] - df["rrp"]
    return net.iloc[-1], net.iloc[-1] - net.iloc[-21]


# ------------------------------------------------------------------- telegram
def tg_send(blocks):
    """Envía los bloques (HTML) agrupados en mensajes de <= ~3800 caracteres."""
    if not TELEGRAM_TOKEN or TELEGRAM_TOKEN.startswith("PEGA") or TELEGRAM_CHAT_ID.startswith("PEGA"):
        print("[!] Telegram sin configurar (token / chat ID) -> no se envió")
        return
    msgs, cur = [], ""
    for b in blocks:
        b = b[:3800]
        if cur and len(cur) + len(b) + 2 > 3800:
            msgs.append(cur)
            cur = ""
        cur = f"{cur}\n\n{b}" if cur else b
    if cur:
        msgs.append(cur)

    url = f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendMessage"
    for m in msgs:
        data = urllib.parse.urlencode(
            {"chat_id": TELEGRAM_CHAT_ID, "text": m, "parse_mode": "HTML"}
        ).encode()
        try:
            urllib.request.urlopen(urllib.request.Request(url, data=data), timeout=15).read()
        except Exception as e:
            print(f"[!] Telegram falló: {e}")
            return
    print("[ok] Reporte enviado a Telegram")


# ----------------------------------------------------------------------- main
def build_jobs(args):
    """(nombre, símbolo de precio, ticker de IV o None, símbolo para GEX, tipo)"""
    if args:
        return [(a.upper(), a.upper(), None, a.upper(), "stock") for a in args]
    return [(n, f, v, e, "fut") for n, (f, v, e) in INDICES.items()]


def run(args, send_tg=True):
    jobs = build_jobs(args)
    stock_mode = bool(args)

    rows, levels, msg = [], [], []
    for name, sym, ivt, gsym, kind in jobs:
        try:
            t = yf.Ticker(sym)
            daily = t.history(period="6mo", interval="1d").dropna()
            px = float(daily["Close"].iloc[-1])
            atr = atr_pct(daily)
        except Exception as e:
            print(f"[!] {name}: no se pudieron bajar precios ({e})")
            continue

        try:
            iv_move = implied_move_pct(ivt) if ivt else stock_iv_move(t, px)
        except Exception as e:
            print(f"[!] {name}: IV no disponible ({e}) -> uso solo ATR")
            iv_move = np.nan

        on_ratio, on_today = 1.0, np.nan
        try:
            hourly = t.history(period="60d", interval="1h", prepost=(kind == "stock")).dropna()
            on_ratio, on_today = overnight_ratio(hourly, kind)
        except Exception as e:
            print(f"[!] {name}: overnight no disponible ({e}) -> neutro")

        gex_ratio, gex_mult = np.nan, 1.0
        try:
            gex_ratio, cw, pw, pin, spot, used = gex_profile(gsym)
            gex_mult = 1 - GEX_STRENGTH * gex_ratio   # neg -> >1 ; pos -> <1
            levels.append(
                f"{gsym}: spot {spot:.2f} | Call Wall {cw} | Put Wall {pw} | PIN {pin} | venc: {used}"
            )
        except Exception as e:
            print(f"[!] {name}: GEX no disponible ({e}) -> multiplicador neutro")

        comps = [x for x in (iv_move, atr) if not np.isnan(x)]
        base = float(np.mean(comps))
        score = base * float(np.clip(on_ratio, 0.6, 1.6)) * gex_mult

        move = score * px / 100
        rango = f"±${move:,.2f}" if kind == "stock" else f"±{move:,.0f} pts"

        row = {
            "Activo": name,
            "IV move %": round(iv_move, 2) if not np.isnan(iv_move) else None,
            "ATR14 %": round(atr, 2),
            "Overnight vs prom": round(on_ratio, 2),
            "GEX neto": round(gex_ratio, 2) if not np.isnan(gex_ratio) else None,
            "Régimen": "gamma NEG (amplifica)" if gex_ratio < 0
            else "gamma POS (frena)" if gex_ratio > 0 else "n/d",
            "Mov. esperado %": round(score, 2),
            "vs normal (x)": round(score / atr, 2),
            "Rango esperado": rango,
        }
        if stock_mode:
            row["Alerta"] = earnings_flag(t)
        rows.append(row)

    if rows:
        out = pd.DataFrame(rows).sort_values("Mov. esperado %", ascending=False)
        print("\n=== RANKING: quién se mueve más hoy (heurístico) ===")
        print(out.to_string(index=False))
        print(f"\n-> Candidato #1: {out.iloc[0]['Activo']}")
        print("(vs normal > 1 = más expandido de lo habitual para ese activo)")

        cols = ["Activo", "Mov. esperado %", "vs normal (x)", "Rango esperado", "GEX neto"]
        if stock_mode:
            cols.append("Alerta")
        titulo = ("RANKING ACCIONES" if stock_mode else "RANKING INDICES") + datetime.now().strftime(" %d/%m %H:%M")
        msg.append(f"<b>{titulo}</b>\n<pre>{html.escape(out[cols].to_string(index=False))}</pre>")
        msg.append(f"#1: <b>{html.escape(str(out.iloc[0]['Activo']))}</b> (vs normal &gt; 1 = más expandido de lo habitual)")

    if levels:
        print("\n=== NIVELES GAMMA (0DTE/1DTE o vencimiento más cercano) ===")
        print("\n".join(levels))
        msg.append("<b>Niveles gamma</b>\n<pre>" + html.escape("\n".join(levels)) + "</pre>")

    if not stock_mode:
        try:
            level, chg = net_liquidity()
            print("\n=== LIQUIDEZ NETA FED (contexto) ===")
            print(f"Nivel: {level:,.0f} mil M USD | Cambio ~4 semanas: {chg:+,.0f} mil M USD")
            msg.append(f"Liquidez neta Fed: {level:,.0f} mil M USD ({chg:+,.0f} en ~4 sem)")
        except Exception as e:
            print(f"[!] Liquidez FRED no disponible ({e})")

    if send_tg and msg:
        tg_send(msg)


def main():
    argv = sys.argv[1:]
    send = "--no-telegram" not in argv
    loop = None
    for a in argv:
        if a.startswith("--loop"):
            loop = float(a.split("=")[1]) if "=" in a else 15.0
    args = [a for a in argv if not a.startswith("-")]

    while True:
        run(args, send)
        if loop is None:
            break
        print(f"\n(siguiente corrida en {loop:g} min)")
        time.sleep(loop * 60)


if __name__ == "__main__":
    main()
