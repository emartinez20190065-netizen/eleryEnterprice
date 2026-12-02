"""
SCANNER DE ANOMALÍA DE NIVEL: CALL y PUT en el mismo strike + reacción del precio.

Busca, en muchas acciones, el caso que viste en PLTR:
    Máx Swing:      CALL 170 | PUT 170
    Máx 12-04 Vie:  CALL 170 | PUT 170
o sea, el máximo de tu columna GAMMA WALL de los CALLS y el de los PUTS caen en el MISMO strike
(en el muro swing y/o en uno o más vencimientos), y luego revisa si el precio REACCIONÓ en ese nivel.

CÓMO LO CALCULA (misma lógica de combo_nq.py, pero independiente: no necesita otros archivos)
  Valor = OI * gamma * Spot^2 / 1,000,000   (solo OTM: call K > S, put K < S)
  Se repite el cálculo con cada vela de 5 min del día (premarket + sesión regular, precio de cada
  vela + OI e IV de AHORA) y se guarda el máximo del día de cada muro: swing (suma de vencimientos)
  y por vencimiento, CALL y PUT. Como un strike solo cuenta como CALL cuando el precio está por
  debajo y como PUT cuando está por encima, que ambos máximos coincidan significa que el precio
  estuvo rondando ese strike: es un imán / nivel de decisión.

  Es una estimación (yfinance no guarda el historial de OI ni IV), igual que la reconstrucción de
  combo_nq.py. Los números pueden diferir un poco de tu reporte en vivo.

REACCIÓN
  Se toman las velas de 5 min del día que tocaron el nivel (zona = nivel ± --toque %). Después de
  cada racha de toques se mide cuánto se alejó el precio antes del siguiente toque. Si el mayor
  alejamiento >= --reaccion %, el estado es REACCIONÓ (con dirección, % y hora).
    REACCIONÓ            -> tocó y se fue (ARRIBA o ABAJO)
    EN EL NIVEL          -> el precio está ahora mismo en la zona, aún sin reacción (vigilar)
    TOCÓ, SIN REACCIÓN   -> tocó pero no se alejó lo suficiente
    NO HA TOCADO         -> hay coincidencia pero el precio aún no llegó

USO:
  python scanner_anomalia_niveles.py                      -> lista por defecto, envía a Telegram
  python scanner_anomalia_niveles.py PLTR NVDA AMD        -> solo esos tickers
  python scanner_anomalia_niveles.py --solo-reaccion      -> solo los que ya reaccionaron
  python scanner_anomalia_niveles.py --minimo=1           -> también coincidencias en una sola línea
  python scanner_anomalia_niveles.py --tol=1              -> acepta 1 strike de diferencia (CALL vs PUT)
  python scanner_anomalia_niveles.py --dte=8 --reaccion=1.0 --toque=0.4
  python scanner_anomalia_niveles.py --alertas --loop=15  -> repite cada 15 min, avisa solo lo nuevo
  python scanner_anomalia_niveles.py --no-telegram        -> solo consola

pip install yfinance pandas numpy
"""
import argparse
import html
import json
import math
import os
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf

# --- Telegram: usa el MISMO token y chat ID de tus otros scripts (los toma de gamma_wall_scanner.py
#     si está en la carpeta; si no, de las variables de entorno TELEGRAM_BOT_TOKEN / TELEGRAM_CHAT_ID) ---
try:
    from gamma_wall_scanner import TELEGRAM_TOKEN, TELEGRAM_CHAT_ID
except Exception:
    TELEGRAM_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "")
    TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID", "")

R = 0.045
NY = "America/New_York"
DIAS = ["Lun", "Mar", "Mié", "Jue", "Vie", "Sáb", "Dom"]
ESTADO_FILE = Path(__file__).resolve().with_name("anomalia_estado.json")

# Acciones líquidas con opciones. Edita a tu gusto o pasa tickers por la línea de comandos.
UNIVERSO = [
    "PLTR", "NVDA", "AMD", "MU", "AVGO", "TSM", "ARM", "SMCI", "INTC", "QCOM",
    "TSLA", "AAPL", "MSFT", "AMZN", "META", "GOOGL", "NFLX", "ORCL", "CRM", "UBER",
    "COIN", "MSTR", "HOOD", "SOFI", "AFRM", "UPST", "PYPL", "SHOP", "APP", "RDDT",
    "CRWD", "PANW", "NET", "DDOG", "SNOW", "RBLX", "DKNG", "CVNA", "RIVN", "NIO",
    "BABA", "BA", "DIS", "F", "IONQ", "OKLO", "SOUN", "JOBY", "SPY", "QQQ", "IWM",
]


# ------------------------------------------------------------------- cálculo
def bs_gamma(S, K, T, sigma, r=R):
    with np.errstate(all="ignore"):
        d1 = (np.log(S / K) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
        pdf = np.exp(-0.5 * d1**2) / math.sqrt(2 * math.pi)
        return pdf / (S * sigma * np.sqrt(T))


def cargar_cadena(t, ref, max_dte):
    """Contratos con OI e IV válidos de los vencimientos 0..max_dte días."""
    K, IV, OI, SG, DTE, EXP = [], [], [], [], [], []
    etq = {}
    for exp in t.options:
        d = datetime.strptime(exp, "%Y-%m-%d").date()
        dte = (d - ref).days
        if dte < 0 or dte > max_dte:
            continue
        try:
            ch = t.option_chain(exp)
        except Exception:
            continue
        etq[exp] = f"{exp[5:]} {DIAS[d.weekday()]} (DTE {dte})"
        for sg, df in ((1.0, ch.calls), (-1.0, ch.puts)):
            df = df[(df["openInterest"] > 0) & (df["impliedVolatility"] > 0.01) & (df["impliedVolatility"] < 5)]
            if df.empty:
                continue
            n = len(df)
            K.append(df["strike"].values.astype(float))
            IV.append(df["impliedVolatility"].values.astype(float))
            OI.append(df["openInterest"].values.astype(float))
            SG.append(np.full(n, sg))
            DTE.append(np.full(n, float(dte)))
            EXP.append(np.full(n, exp, dtype=object))
    if not K:
        return None
    return tuple(np.concatenate(v) for v in (K, IV, OI, SG, DTE, EXP)) + (etq,)


def maximos_del_dia(px_reg, K, IV, OI, SG, DTE, EXP):
    """
    Máximo del día de cada muro: 'swing' (suma de vencimientos) y por vencimiento, CALL y PUT.
    Devuelve {(clave, lado): (strike, valor, 'HH:MM')} donde clave = 'swing' o 'YYYY-MM-DD'.
    """
    S = px_reg["Close"].values.astype(float)[:, None]
    hh = np.asarray(px_reg.index.hour) + np.asarray(px_reg.index.minute) / 60.0
    h = np.maximum(16 - hh, 0.5)                                         # horas hasta las 16:00 en cada vela
    T = (DTE[None, :] + h[:, None] / 24) / 365
    V = OI[None, :] * bs_gamma(S, K[None, :], T, IV[None, :]) * S**2 / 1e6
    otm = np.where(SG[None, :] > 0, K[None, :] > S, K[None, :] < S)      # solo OTM, como tu columna
    V = np.where(otm & np.isfinite(V), V, 0.0)
    horas = [f"~{ts:%H:%M}" for ts in px_reg.index]

    res = {}
    for sg, lado in ((1.0, "CALL"), (-1.0, "PUT")):
        cols = np.where(SG == sg)[0]
        if len(cols) == 0:
            continue
        ks, inv = np.unique(K[cols], return_inverse=True)
        M = np.zeros((len(cols), len(ks)))
        M[np.arange(len(cols)), inv] = 1.0
        por_strike = V[:, cols] @ M
        b = int(por_strike.max(axis=1).argmax())
        if por_strike[b].max() > 0:
            j = int(por_strike[b].argmax())
            res[("swing", lado)] = (float(ks[j]), float(por_strike[b, j]), horas[b])
        for exp in dict.fromkeys(EXP[cols]):
            c = cols[EXP[cols] == exp]
            sub = V[:, c]
            i, j = np.unravel_index(sub.argmax(), sub.shape)
            if sub[i, j] > 0:
                res[(exp, lado)] = (float(K[c][j]), float(sub[i, j]), horas[i])
    return res


def coincidencias(res, etq, tol_abs):
    """Claves (swing / vencimientos) donde el máximo CALL y el máximo PUT caen en el mismo strike,
    agrupadas por nivel. Devuelve una lista de grupos (cada uno es una lista de miembros)."""
    claves = ["swing"] + sorted(etq)
    coinc = []
    for clave in claves:
        c, p = res.get((clave, "CALL")), res.get((clave, "PUT"))
        if c and p and abs(c[0] - p[0]) <= tol_abs + 1e-9:
            coinc.append({
                "etq": "Swing" if clave == "swing" else etq[clave],
                "nivel": (c[0] + p[0]) / 2,
                "kc": c[0], "vc": c[1], "hc": c[2],
                "kp": p[0], "vp": p[1], "hp": p[2],
            })
    coinc.sort(key=lambda x: x["nivel"])
    grupos = []
    for m in coinc:
        if grupos and m["nivel"] - grupos[-1][0]["nivel"] <= tol_abs + 1e-9:
            grupos[-1].append(m)
        else:
            grupos.append([m])
    return grupos


def reaccion(px_all, nivel, toque_pct, react_pct):
    """¿Tocó el nivel el precio de hoy y se alejó después?"""
    lo, hi = px_all["Low"].values, px_all["High"].values
    z = nivel * toque_pct / 100
    toca = (lo <= nivel + z) & (hi >= nivel - z)
    if not toca.any():
        return {"estado": "NO HA TOCADO"}
    idx = np.where(toca)[0]
    runs = np.split(idx, np.where(np.diff(idx) > 1)[0] + 1)             # rachas de velas que tocan el nivel

    mejor = None
    for n, r in enumerate(runs):
        fin = int(r[-1])
        sig = int(runs[n + 1][0]) if n + 1 < len(runs) else len(px_all)
        seg = px_all.iloc[fin + 1:sig]
        if seg.empty:
            continue
        up = (seg["High"].max() / nivel - 1) * 100
        dn = (seg["Low"].min() / nivel - 1) * 100
        arriba = up >= -dn
        mag = up if arriba else -dn
        if mejor is None or mag > mejor["mag"]:
            mejor = {
                "mag": float(mag),
                "dir": "ARRIBA" if arriba else "ABAJO",
                "signo": up if arriba else dn,
                "toque": f"{px_all.index[int(r[0])]:%H:%M}",
                "extremo": float(seg["High"].max() if arriba else seg["Low"].min()),
                "hora": f"{(seg['High'].idxmax() if arriba else seg['Low'].idxmin()):%H:%M}",
            }

    if mejor and mejor["mag"] >= react_pct:
        return dict(mejor, estado="REACCIONÓ")
    out = dict(mejor or {})
    out["estado"] = "EN EL NIVEL" if toca[-1] else "TOCÓ, SIN REACCIÓN"
    return out


def analizar(sym, a):
    t = yf.Ticker(sym)
    h = t.history(period="5d", interval="5m", prepost=True)[["High", "Low", "Close"]].dropna()
    if h.empty:
        raise ValueError("sin velas de 5 min")
    h.index = h.index.tz_convert(NY)
    dia = h.index[-1].date()
    px_all = h[h.index.date == dia]
    px_reg = px_all[px_all.index.hour < 16]
    if len(px_reg) < 6:
        raise ValueError("pocas velas del día")
    spot = float(px_all["Close"].iloc[-1])
    s0 = float(px_reg["Close"].median())

    cad = cargar_cadena(t, dia, a.dte)
    if cad is None:
        return []
    K, IV, OI, SG, DTE, EXP, etq = cad
    m = np.abs(K / s0 - 1) <= a.rango                                    # solo strikes razonablemente cerca
    K, IV, OI, SG, DTE, EXP = K[m], IV[m], OI[m], SG[m], DTE[m], EXP[m]
    if len(K) == 0:
        return []

    ku = np.unique(K[np.abs(K / s0 - 1) <= 0.05])
    d = np.diff(ku)
    d = d[d > 0]
    paso = float(np.median(d)) if len(d) else 0.5
    tol_abs = a.tol * paso

    res = maximos_del_dia(px_reg, K, IV, OI, SG, DTE, EXP)
    hits = []
    for g in coincidencias(res, etq, tol_abs):
        mejor = max(g, key=lambda x: x["vc"] + x["vp"])
        nivel = mejor["nivel"]
        hits.append({
            "sym": sym, "dia": str(dia), "spot": spot, "nivel": nivel,
            "dist": (spot / nivel - 1) * 100, "miembros": g,
            "swing": any(x["etq"] == "Swing" for x in g),
            "reac": reaccion(px_all, nivel, a.toque, a.reaccion),
        })
    return hits


def seguro(sym, a):
    try:
        return sym, analizar(sym, a)
    except Exception as e:
        return sym, str(e)


# ------------------------------------------------------------------- reporte
RANGO_ESTADO = {"REACCIONÓ": 0, "EN EL NIVEL": 1, "TOCÓ, SIN REACCIÓN": 2, "NO HA TOCADO": 3}


def texto_hit(h):
    r = h["reac"]
    ls = [f"{h['sym']} ${h['spot']:,.2f} | NIVEL {h['nivel']:g} ({h['dist']:+.1f}% del precio) | {r['estado']}"]
    for m in h["miembros"]:
        ls.append(f"  {m['etq']}: CALL {m['kc']:g} ({m['vc']:,.0f} @{m['hc']}) | PUT {m['kp']:g} ({m['vp']:,.0f} @{m['hp']})")
    if r["estado"] == "REACCIONÓ":
        ls.append(f"  Reacción {r['dir']} {r['signo']:+.1f}%: toque {r['toque']} -> extremo {r['extremo']:,.2f} @{r['hora']} ET")
    elif "mag" in r:
        ls.append(f"  Mayor alejamiento tras tocar: {r['mag']:.1f}% (< umbral)")
    return "\n".join(ls)


def tg_send(bloques):
    if not TELEGRAM_TOKEN or not TELEGRAM_CHAT_ID:
        print("[!] Telegram sin configurar (token / chat ID) -> no se envió")
        return
    url = f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendMessage"
    for b in bloques:
        data = urllib.parse.urlencode({"chat_id": TELEGRAM_CHAT_ID, "text": b[:4000], "parse_mode": "HTML"}).encode()
        try:
            urllib.request.urlopen(urllib.request.Request(url, data=data), timeout=15).read()
        except Exception as e:
            print(f"[!] Telegram falló: {e}")
            return
    print("[ok] Enviado a Telegram")


def cargar_estado():
    hoy = datetime.now().strftime("%Y-%m-%d")
    try:
        e = json.loads(ESTADO_FILE.read_text(encoding="utf-8"))
        if e.get("fecha") == hoy:
            return e
    except Exception:
        pass
    return {"fecha": hoy, "keys": []}


def run(tickers, a):
    stamp = f"{datetime.now(tz=None):%d/%m %H:%M}"
    print(f"Scanner anomalía de nivel | {stamp} | {len(tickers)} tickers | DTE 0-{a.dte} | tol {a.tol:g} strikes")

    with ThreadPoolExecutor(max_workers=a.workers) as ex:
        salida = list(ex.map(lambda s: seguro(s, a), tickers))

    hits, errores = [], []
    for sym, r in salida:
        if isinstance(r, str):
            errores.append(f"{sym}: {r}")
        else:
            hits += r
    for e in errores:
        print(f"[!] {e}")

    hits = [h for h in hits if len(h["miembros"]) >= a.minimo]
    if a.solo_reaccion:
        hits = [h for h in hits if h["reac"]["estado"] == "REACCIONÓ"]
    hits.sort(key=lambda h: (RANGO_ESTADO[h["reac"]["estado"]], -len(h["miembros"]), -h["reac"].get("mag", 0)))

    print(f"Revisadas {len(tickers) - len(errores)} acciones | con anomalía: {len(hits)}\n")
    if not hits:
        print("Sin coincidencias con esos filtros.")
        return
    for h in hits:
        print(texto_hit(h) + "\n")

    if not a.no_telegram:
        if a.alertas:
            est = cargar_estado()
            nuevos = []
            for h in hits:
                k = f"{h['sym']}:{h['nivel']:g}:{h['reac']['estado']}"
                if k not in est["keys"]:
                    est["keys"].append(k)
                    nuevos.append(h)
            try:
                ESTADO_FILE.write_text(json.dumps(est), encoding="utf-8")
            except Exception as e:
                print(f"[!] no se pudo guardar el estado: {e}")
            hits = nuevos
            if not hits:
                print("[ok] Sin novedades -> no se envió nada")
                return
        msgs = [f"<b>ANOMALÍA DE NIVEL</b> {stamp} | CALL y PUT en el mismo strike"]
        buf = ""
        for h in hits:
            bloque = html.escape(texto_hit(h))
            if len(buf) + len(bloque) > 3300:
                msgs.append(f"<pre>{buf}</pre>")
                buf = ""
            buf += bloque + "\n\n"
        if buf:
            msgs.append(f"<pre>{buf.rstrip()}</pre>")
        msgs.append("Referencia de datos (OI/IV de ahora, reconstruido con velas de 5 min), no señal de entrada.")
        tg_send(msgs)


def main():
    p = argparse.ArgumentParser(description="Scanner: CALL y PUT máximos en el mismo strike + reacción del precio")
    p.add_argument("tickers", nargs="*", help="tickers (por defecto, la lista UNIVERSO del script)")
    p.add_argument("--dte", type=int, default=8, help="vencimientos hasta N días (default 8)")
    p.add_argument("--tol", type=float, default=0, help="diferencia máxima CALL vs PUT en strikes (default 0 = exacto)")
    p.add_argument("--minimo", type=int, default=2, help="líneas que deben coincidir en el nivel (default 2: p. ej. swing + un vencimiento)")
    p.add_argument("--toque", type=float, default=0.4, help="zona de toque del nivel, en %% (default 0.4)")
    p.add_argument("--reaccion", type=float, default=1.0, help="alejamiento mínimo para contar como reacción, en %% (default 1.0)")
    p.add_argument("--rango", type=float, default=0.25, help="solo strikes dentro de ±N del precio (default 0.25 = 25%%)")
    p.add_argument("--solo-reaccion", action="store_true", help="mostrar solo los que ya reaccionaron")
    p.add_argument("--alertas", action="store_true", help="a Telegram solo lo nuevo del día (útil con --loop)")
    p.add_argument("--no-telegram", action="store_true")
    p.add_argument("--loop", nargs="?", const=15.0, type=float, default=None, help="repetir cada N min (default 15)")
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()

    tickers = [t.upper() for t in a.tickers] or list(dict.fromkeys(UNIVERSO))
    while True:
        run(tickers, a)
        if a.loop is None:
            break
        print(f"\n(siguiente corrida en {a.loop:g} min)")
        time.sleep(a.loop * 60)


if __name__ == "__main__":
    main()
