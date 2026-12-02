"""
Gamma Wall DAY TRADING: niveles de la jornada con opciones 0DTE y 1DTE.
Misma fórmula de tu columna GAMMA WALL de ThinkorSwim:
    Valor = OI * gamma * Spot^2 / 1,000,000     (solo OTM: call K > S, put K < S)
con gamma Black-Scholes calculado con la IV de cada strike (yfinance).

Lo que agrega frente a gamma_wall_scanner.py (que es para swing):
  * Solo 0DTE y 1DTE (el gamma que de verdad mueve el precio hoy). El tiempo hasta el
    vencimiento se calcula con las horas que faltan para las 16:00 ET.
  * Niveles del día: Call Wall, Put Wall, PIN y GAMMA FLIP (el precio donde el gamma
    neto de los dealers cambia de signo) + régimen actual:
      - arriba del flip -> gamma POSITIVA: los dealers frenan el movimiento (rango/reversión)
      - abajo del flip  -> gamma NEGATIVA: los dealers amplifican (tendencia/extensión)
  * Cada nivel en su equivalente de futuros (QQQ->NQ, SPY->ES, IWM->RTY, DIA->YM, GLD->GC,
    USO->CL) usando el ratio en vivo entre el futuro y el ETF.
  * Alertas intradía (--alertas): precio cerca de un nivel, cruce del flip, contrato 0DTE
    inusual (Vol/OI alto). Pensado para correr con --loop durante la sesión.

REQUIERE: gamma_wall_scanner.py en la MISMA carpeta (reusa el gamma, el precio y el
envío a Telegram: el token y chat ID se toman de ese archivo).

USO:
  python gamma_wall_dia.py                         -> QQQ y SPY, reporte completo a Telegram
  python gamma_wall_dia.py QQQ                     -> solo QQQ
  python gamma_wall_dia.py QQQ SPY IWM GLD
  python gamma_wall_dia.py QQQ --no-telegram       -> solo consola
  python gamma_wall_dia.py --alertas --loop=5      -> vigila cada 5 min en horario de mercado y
                                                      solo escribe si hay novedades
  python gamma_wall_dia.py --dte=2                 -> incluye vencimientos hasta 2 días
  Flags de alertas: --prox=0.15 (% de cercanía a un nivel)  --voloi=1.0  --minvol=1000
                    --siempre (no pausar el loop fuera de horario)

pip install yfinance pandas numpy
"""
import html
import json
import os
import sys
import time
from datetime import datetime

import numpy as np
import pandas as pd
import yfinance as yf

from gamma_wall_scanner import DIAS, bs_gamma, contrato, last_price, tg_send

DEFAULT_TICKERS = ["QQQ", "SPY"]
FUTURO = {"QQQ": "NQ=F", "SPY": "ES=F", "IWM": "RTY=F", "DIA": "YM=F", "GLD": "GC=F", "USO": "CL=F"}
FUT_NOMBRE = {"NQ=F": "NQ", "ES=F": "ES", "RTY=F": "RTY", "YM=F": "YM", "GC=F": "GC", "CL=F": "CL"}
STATE_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "gamma_wall_dia_state.json")


# --------------------------------------------------------------------- tiempo
def ahora_et():
    return pd.Timestamp.now(tz="America/New_York")


def despues_del_cierre() -> bool:
    """True entre las 16:00 y las 24:00 ET de un día hábil (las opciones de hoy ya vencieron)."""
    try:
        now = ahora_et()
        return now.weekday() < 5 and now.hour >= 16
    except Exception:
        return False


def horas_restantes() -> float:
    """Horas hasta el próximo cierre de las 16:00 ET (mínimo 0.5 para no disparar el gamma)."""
    try:
        now = ahora_et()
        cierre = now.replace(hour=16, minute=0, second=0, microsecond=0)
        if despues_del_cierre():
            cierre = cierre + pd.Timedelta(days=1)
        return max((cierre - now).total_seconds() / 3600, 0.5)
    except Exception:
        return 6.5


def mercado_abierto() -> bool:
    try:
        now = ahora_et()
        hora = now.hour + now.minute / 60
        return now.weekday() < 5 and 9.5 <= hora < 16.0
    except Exception:
        return True


# ------------------------------------------------------------------- cálculo
def gamma_flip(spot, K, iv, oi, T, sign, ancho=0.06, max_flip=0.04):
    """
    Gamma neta de la cadena completa (calls +, puts -) evaluada en una malla de precios
    +-6% alrededor del spot. Devuelve (flip, net_en_spot): el cruce por cero más cercano
    al spot (solo si está a menos de 4%) y el gamma neto en el spot.
    """
    grid = np.linspace(spot * (1 - ancho), spot * (1 + ancho), 241)
    g = bs_gamma(grid[:, None], K[None, :], T[None, :], iv[None, :])
    net = (sign[None, :] * oi[None, :] * g * grid[:, None] ** 2).sum(axis=1) / 1e6
    net_spot = float(np.interp(spot, grid, net))

    s = np.sign(net)
    idx = np.where(s[:-1] * s[1:] < 0)[0]
    if len(idx) == 0:
        return None, net_spot
    cruces = [grid[i] - net[i] * (grid[i + 1] - grid[i]) / (net[i + 1] - net[i]) for i in idx]
    flip = min(cruces, key=lambda x: abs(x - spot))
    if abs(flip / spot - 1) > max_flip:   # un flip muy lejos del spot no es relevante para el día
        return None, net_spot
    return float(flip), net_spot


def ratio_futuro(fut: str, spot: float) -> float:
    """
    Puntos del futuro por cada $1 del ETF. En horario regular usa el precio actual de ambos.
    Fuera de horario el spot del ETF es el cierre de las 16:00, así que el futuro se toma a
    esa misma hora (cierre de la barra horaria de las 15:00 ET) y no su precio de ahora.
    """
    if mercado_abierto():
        return last_price(yf.Ticker(fut)) / spot
    h = yf.Ticker(fut).history(period="5d", interval="1h").dropna()
    h = h.tz_convert("America/New_York")
    cierre = h[h.index.hour == 15]
    if cierre.empty:
        return last_price(yf.Ticker(fut)) / spot
    return float(cierre["Close"].iloc[-1]) / spot


def analizar(sym: str, max_dte: int, ancho: float = 0.06, max_flip: float = 0.04):
    t = yf.Ticker(sym)
    spot = last_price(t)
    today = datetime.now().date()

    exps = [(e, (datetime.strptime(e, "%Y-%m-%d").date() - today).days) for e in t.options]
    desde = 1 if despues_del_cierre() else 0     # después de las 16:00 el 0DTE de hoy ya venció
    exps = [(e, d) for e, d in exps if d >= desde]
    sel = [(e, d) for e, d in exps if d <= max_dte]
    if not sel and exps:   # p. ej. GLD sin 0DTE -> el vencimiento más cercano
        sel = [exps[0]]
    if not sel:
        raise RuntimeError("sin cadena de opciones")

    h = horas_restantes()
    frames, fK, fiv, foi, fT, fs = [], [], [], [], [], []

    for exp, dte in sel:
        dt = datetime.strptime(exp, "%Y-%m-%d").date()
        T = ((dte - desde) + h / 24) / 365
        ch = t.option_chain(exp)
        for lado, df, sg in (("CALL", ch.calls, 1.0), ("PUT", ch.puts, -1.0)):
            df = df[(df["openInterest"] > 0) & (df["impliedVolatility"] > 0.01) & (df["impliedVolatility"] < 5)]
            if df.empty:
                continue
            K = df["strike"].values.astype(float)
            iv = df["impliedVolatility"].values.astype(float)
            oi = df["openInterest"].values.astype(float)
            vol = pd.to_numeric(df["volume"], errors="coerce").fillna(0).values

            fK.append(K); fiv.append(iv); foi.append(oi)
            fT.append(np.full(len(K), T)); fs.append(np.full(len(K), sg))

            m = K > spot if lado == "CALL" else K < spot   # solo OTM, como tu columna
            if not m.any():
                continue
            g = bs_gamma(spot, K[m], T, iv[m])
            frames.append(
                pd.DataFrame(
                    {
                        "Vence": exp,
                        "Dia": DIAS[dt.weekday()],
                        "DTE": dte,
                        "Lado": lado,
                        "Strike": K[m],
                        "OI": oi[m].astype(int),
                        "Vol": vol[m].astype(int),
                        "Valor": oi[m] * g * spot**2 / 1e6,
                    }
                )
            )

    if not frames:
        raise RuntimeError("sin contratos OTM con OI e IV utilizables")

    d = pd.concat(frames, ignore_index=True)
    d["Dist %"] = (d["Strike"] / spot - 1) * 100
    d["Vol/OI"] = d["Vol"] / d["OI"]
    d["% total"] = d["Valor"] / d["Valor"].sum() * 100
    d["Contrato"] = [contrato(sym, e, k, l) for e, k, l in zip(d["Vence"], d["Strike"], d["Lado"])]

    calls = d[d["Lado"] == "CALL"].groupby("Strike")["Valor"].sum()
    puts = d[d["Lado"] == "PUT"].groupby("Strike")["Valor"].sum()
    total = d.groupby("Strike")["Valor"].sum()
    niveles = {"Call Wall": float(calls.idxmax()) if not calls.empty else None,
               "Put Wall": float(puts.idxmax()) if not puts.empty else None,
               "PIN": float(total.idxmax())}

    flip, net_spot = gamma_flip(
        spot, np.concatenate(fK), np.concatenate(fiv), np.concatenate(foi), np.concatenate(fT), np.concatenate(fs),
        ancho, max_flip,
    )
    niveles["Gamma Flip"] = flip

    ratio, fut = None, FUTURO.get(sym)
    if fut:
        try:
            ratio = ratio_futuro(fut, spot)
        except Exception:
            ratio = None

    return {
        "sym": sym, "spot": spot, "d": d, "niveles": {k: v for k, v in niveles.items() if v is not None},
        "net_spot": net_spot, "ratio": ratio, "fut": FUT_NOMBRE.get(fut, ""), "venc": [e for e, _ in sel],
    }


# ------------------------------------------------------------------- reporte
def regimen(a) -> str:
    if a["net_spot"] > 0:
        return "gamma POSITIVA: dealers frenan el movimiento (rango / reversión a la media)"
    return "gamma NEGATIVA: dealers amplifican el movimiento (tendencia / extensión)"


def lineas_niveles(a) -> list:
    spot, ratio, fut = a["spot"], a["ratio"], a["fut"]
    lines = []
    for nombre, nivel in sorted(a["niveles"].items(), key=lambda kv: -kv[1]):
        dist = (nivel / spot - 1) * 100
        eq = f" | {fut} ~ {nivel * ratio:,.0f}" if ratio else ""
        lines.append(f"{nombre:<10} {nivel:>9.2f}  ({dist:+.2f}%){eq}")
    pos = f"{'SPOT':<10} {spot:>9.2f}" + (f"  | {fut} ~ {spot * ratio:,.0f}" if ratio else "")
    lines.append(pos)
    return lines


def tabla_top(d: pd.DataFrame, n: int) -> pd.DataFrame:
    top = d.sort_values("Valor", ascending=False).head(n).copy()
    top["Nuevo"] = np.where(top["Vol/OI"] >= 1, "*", "")
    out = top[["Contrato", "DTE", "Dist %", "OI", "Vol", "Vol/OI", "Valor", "% total", "Nuevo"]].copy()
    out["Dist %"] = out["Dist %"].map(lambda x: f"{x:+.2f}")
    out["Vol/OI"] = out["Vol/OI"].map(lambda x: f"{x:.2f}")
    out["Valor"] = out["Valor"].map(lambda x: f"{x:,.1f}")
    out["% total"] = out["% total"].map(lambda x: f"{x:.1f}")
    return out


def reporte(a, top: int):
    sym, spot = a["sym"], a["spot"]
    niv = "\n".join(lineas_niveles(a))
    tabla = tabla_top(a["d"], top)

    console = [f"\n=== {sym} | spot {spot:.2f} | venc: {', '.join(a['venc'])} ==="]
    console.append(f"Régimen: {regimen(a)}")
    console.append("\nNIVELES DEL DÍA:\n" + niv)
    console.append("\nTOP CONTRATOS por valor (0DTE/1DTE):\n" + tabla.to_string(index=False))
    console.append("(* = volumen de hoy >= OI: posicionamiento nuevo)")

    tg = f"<b>{sym} - Day Trading</b> (venc: {', '.join(a['venc'])})\n"
    tg += f"{html.escape(regimen(a))}\n"
    tg += "<pre>" + html.escape(niv) + "</pre>\n"
    tg += "<pre>" + html.escape(tabla_top(a["d"], min(top, 6))[["Contrato", "Dist %", "Vol/OI", "Valor", "Nuevo"]].to_string(index=False)) + "</pre>"
    return "\n".join(console), tg


# -------------------------------------------------------------------- estado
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


# ----------------------------------------------------------------------- main
def run(tickers, max_dte, top, send_tg, alertas=False, prox=0.15, voloi=1.0, minvol=1000):
    state = load_state()
    today_s = datetime.now().strftime("%Y-%m-%d")
    new_state = {"_alerted": {"date": today_s, "keys": []}}
    if state and state.get("_alerted", {}).get("date") == today_s:
        new_state["_alerted"]["keys"] = list(state["_alerted"]["keys"])
    ya = new_state["_alerted"]["keys"]

    blocks, alerts = [], []
    for sym in tickers:
        try:
            a = analizar(sym, max_dte)
        except Exception as e:
            print(f"[!] {sym}: {e}")
            continue
        console, tg = reporte(a, top)
        print(console)
        blocks.append(tg)

        spot, niv, ratio, fut = a["spot"], a["niveles"], a["ratio"], a["fut"]
        flip = niv.get("Gamma Flip")
        lado = None if flip is None else ("arriba" if spot > flip else "abajo")
        new_state[sym] = {"lado": lado}

        if alertas and state is not None:
            eq = lambda x: f" ({fut} ~ {x * ratio:,.0f})" if ratio else ""
            prev = state.get(sym, {}).get("lado")
            if lado and prev and lado != prev:
                nuevo = "POSITIVA (dealers frenan)" if lado == "arriba" else "NEGATIVA (dealers amplifican)"
                alerts.append(f"<b>{sym}</b> cruzó el Gamma Flip {flip:.2f}{eq(flip)}: ahora gamma {nuevo}. Spot {spot:.2f}")

            for nombre, nivel in niv.items():
                dist = abs(spot / nivel - 1) * 100
                key = f"{sym}|{nombre}|{nivel:g}"
                if dist <= prox and key not in ya:
                    ya.append(key)
                    alerts.append(f"<b>{sym}</b> a {dist:.2f}% del {nombre} {nivel:g}{eq(nivel)}. Spot {spot:.2f}")

            for _, r in a["d"].sort_values("Valor", ascending=False).head(top).iterrows():
                if r["Vol/OI"] >= voloi and r["Vol"] >= minvol and r["Contrato"] not in ya:
                    ya.append(r["Contrato"])
                    alerts.append(
                        f"<b>{html.escape(r['Contrato'])}</b> inusual: Vol/OI {r['Vol/OI']:.2f} "
                        f"(vol {int(r['Vol']):,} / OI {int(r['OI']):,}), valor {r['Valor']:,.1f}, "
                        f"{r['Dist %']:+.2f}% del spot"
                    )

    save_state(new_state)
    if not send_tg:
        return

    stamp = f"{ahora_et():%H:%M} ET"
    if alertas and state is not None:
        if alerts:
            tg_send([f"<b>GAMMA WALL DIA - ALERTAS</b> {stamp}"] + alerts)
        else:
            print("[ok] Sin novedades -> no se envió nada")
    elif blocks:
        tg_send([f"<b>GAMMA WALL DAY TRADING</b> {stamp} | 0-{max_dte} DTE\n* = vol >= OI (posiciones nuevas)"] + blocks)


def main():
    argv = sys.argv[1:]
    send = "--no-telegram" not in argv
    alertas = "--alertas" in argv
    siempre = "--siempre" in argv
    max_dte, top, loop, prox, voloi, minvol = 1, 8, None, 0.15, 1.0, 1000
    for a in argv:
        if a.startswith("--dte="):
            max_dte = int(a.split("=")[1])
        elif a.startswith("--top="):
            top = int(a.split("=")[1])
        elif a.startswith("--prox="):
            prox = float(a.split("=")[1])
        elif a.startswith("--voloi="):
            voloi = float(a.split("=")[1])
        elif a.startswith("--minvol="):
            minvol = int(a.split("=")[1])
        elif a.startswith("--loop"):
            loop = float(a.split("=")[1]) if "=" in a else 5.0
    tickers = [a.upper() for a in argv if not a.startswith("-")] or DEFAULT_TICKERS

    if loop is None and not mercado_abierto():
        print("[!] Mercado cerrado: el OI y el volumen pueden estar desactualizados.")

    while True:
        if loop is not None and not siempre and not mercado_abierto():
            print(f"[{ahora_et():%a %H:%M} ET] Mercado cerrado, esperando...")
        else:
            run(tickers, max_dte, top, send, alertas, prox, voloi, minvol)
        if loop is None:
            break
        print(f"\n(siguiente corrida en {loop:g} min)")
        time.sleep(loop * 60)


if __name__ == "__main__":
    main()
