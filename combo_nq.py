"""
COMBO NQ: todo en uno para premarket y sesión de NY.
Junta, para NQ y para las acciones que muevan el Nasdaq (por defecto NVDA, AMD, MU y QQQ):

  1) RANGO ESPERADO del día (±$ y %, zona = cierre previo ± rango, cuánto ya se consumió)
  2) MUROS DE GAMMA: muro swing (suma de vencimientos) y muro por vencimiento, en el mismo
     formato de tu scanner:  CALL 575 (41) | PUT 550 (10)   /   11-13 Vie (DTE 1): CALL ... | PUT ...
  3) OBJETIVOS: el nivel más cercano por arriba y por abajo entre el techo/piso de la zona del
     día, los muros (swing y del primer vencimiento) y el PIN
  4) ALINEACIÓN: dirección de cada una vs su cierre previo, posición frente al Gamma Flip y
     comparación con NQ
  5) CORRELACIÓN REAL de cada acción con NQ (retornos de 15 min, últimos ~30 días) y quién lidera.
     Sirve para comprobar con datos si de verdad "van de la mano" o no.
  6) MÁXIMOS DE SESIÓN: por cada acción, el valor más alto que ha tenido cada muro (swing y por
     vencimiento, CALL y PUT) en lo que va del día, con su strike y la hora (ET). No baja aunque
     lleguen reportes con números menores. Se guarda en maximos_sesion.json (sobrevive a reinicios)
     y se reinicia solo cuando cambia el día (hora de Nueva York).
     RECONSTRUCCIÓN: si arrancas el script a mitad del día, la primera corrida por acción
     reconstruye un máximo APROXIMADO de lo que pasó desde el premarket: repite el cálculo de los
     muros con cada vela de 5 min del día (precio de cada vela + OI e IV de ahora). Esos máximos
     salen con la hora "@~HH:MM" (la ~ indica que es estimado, no un reporte real).

Es una referencia de datos, NO una señal de entrada: los objetivos son niveles de posicionamiento
y de volatilidad esperada, no una predicción. Para QQQ muestra además los niveles en puntos de NQ.

REQUIERE en la MISMA carpeta: ranking_volatilidad.py, gamma_wall_scanner.py,
gamma_wall_dia.py y rango_indices.py (el Telegram se toma de ranking_volatilidad.py).

USO:
  python combo_nq.py                          -> NQ + NVDA AMD MU QQQ, envía a Telegram
  python combo_nq.py NVDA AMD MU AVGO QQQ     -> otras acciones
  python combo_nq.py --dte=8 --lineas=4       -> vencimientos hasta 8 días; 4 líneas por acción
  python combo_nq.py --no-telegram            -> solo consola
  python combo_nq.py --sin-nq                 -> sin la sección de NQ
  python combo_nq.py --loop=15                -> repite cada 15 min (Ctrl+C para parar)
  python combo_nq.py --reset-max              -> borra los máximos guardados y empieza de cero
  python combo_nq.py --sin-reconstruir        -> no reconstruir el pasado del día, solo registrar desde ahora

pip install yfinance pandas numpy
"""
import html
import json
import sys
import time
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf

import ranking_volatilidad as rv
import rango_indices as ri
from gamma_wall_dia import analizar
from gamma_wall_scanner import DIAS, bs_gamma, muros_agregados

DEFAULT = ["NVDA", "AMD", "MU", "QQQ"]
UMBRAL_DIR = 0.15   # % bajo el cual la dirección del día se considera NEUTRA

ARCHIVO_MAX = Path(__file__).resolve().with_name("maximos_sesion.json")
ESTADO_MAX = {"fecha": None, "datos": {}, "reconstruido": {}}     # datos[sym][clave] = {"strike", "valor", "hora"}


def ahora_et() -> pd.Timestamp:
    return pd.Timestamp.now(tz="America/New_York")


def sesion_actual() -> str:
    now = ahora_et()
    h = now.hour + now.minute / 60
    if now.weekday() >= 5:
        return "fin de semana"
    if 4 <= h < 9.5:
        return "PREMARKET"
    if 9.5 <= h < 16:
        return "SESIÓN REGULAR"
    if 16 <= h < 20:
        return "after-hours"
    return "overnight (solo futuros)"


# ------------------------------------------------------- máximos de la sesión
def cargar_max(forzar_reset: bool = False) -> None:
    """Carga los máximos del disco; si cambió el día (ET) o se pide reset, empieza de cero."""
    hoy = f"{ahora_et():%Y-%m-%d}"
    if ESTADO_MAX["fecha"] is None and not forzar_reset:      # primera vez en este proceso
        try:
            ESTADO_MAX.update(json.loads(ARCHIVO_MAX.read_text(encoding="utf-8")))
        except Exception:
            pass
    if forzar_reset or ESTADO_MAX.get("fecha") != hoy:
        ESTADO_MAX["fecha"], ESTADO_MAX["datos"], ESTADO_MAX["reconstruido"] = hoy, {}, {}


def guardar_max() -> None:
    try:
        ARCHIVO_MAX.write_text(json.dumps(ESTADO_MAX, ensure_ascii=False, indent=1), encoding="utf-8")
    except Exception as e:
        print(f"[!] no se pudo guardar {ARCHIVO_MAX.name}: {e}")


def actualizar_max(sym: str, clave: str, nivel, hora: str) -> bool:
    """nivel = (strike, valor). Guarda solo si supera el máximo previo. True si es un máximo nuevo."""
    if not nivel:
        return False
    strike, valor = float(nivel[0]), float(nivel[1])
    d = ESTADO_MAX["datos"].setdefault(sym, {})
    prev = d.get(clave)
    if prev is None or valor > prev["valor"]:
        d[clave] = {"strike": strike, "valor": valor, "hora": hora}
        return True
    return False


def txt_max(sym: str, clave: str) -> str:
    m = ESTADO_MAX["datos"].get(sym, {}).get(clave)
    if not m:
        return ""
    lado = clave.rsplit(" ", 1)[1]
    return f"{lado} {m['strike']:g} ({m['valor']:,.0f} @{m['hora']})"


def lineas_max(sym: str, walls: dict, por: list, n: int) -> list:
    """Actualiza los máximos con este reporte y devuelve las líneas 'Máx sesión'."""
    hora = f"{ahora_et():%H:%M}"
    claves = [("Swing", {"CALL": walls.get("call"), "PUT": walls.get("put")})]
    for dte, cw, pw, etiqueta in por[:n]:
        claves.append((etiqueta, {"CALL": cw, "PUT": pw}))

    out = []
    for etiqueta, lados in claves:
        partes = []
        for lado in ("CALL", "PUT"):
            clave = f"{etiqueta} {lado}"
            nuevo = actualizar_max(sym, clave, lados[lado], hora)
            t = txt_max(sym, clave)
            if t:
                partes.append(t + (" ▲" if nuevo else ""))
        if partes:
            out.append(f"  Máx {etiqueta}: " + " | ".join(partes))
    if out:
        out.insert(0, "  --- MÁXIMOS SESIÓN (▲ = nuevo máximo en este reporte) ---")
    return out


def reconstruir_max(sym: str, max_dte: int) -> int:
    """
    Máximos APROXIMADOS de lo que pasó hoy desde el premarket (por si el script no estaba corriendo).
    Repite la fórmula de gamma_wall_dia.analizar:  Valor = OI * gamma * Spot^2 / 1e6  (solo OTM),
    pero con el precio de cada vela de 5 min del día y las horas que faltaban para las 16:00 en ese
    momento. El OI y la IV son los de AHORA (yfinance no guarda el historial), por eso es una estimación.
    Devuelve cuántas líneas (muro swing / vencimiento x lado) se evaluaron.
    """
    t = yf.Ticker(sym)
    hoy = ahora_et().date()
    px = t.history(period="5d", interval="5m", prepost=True)["Close"].dropna()
    px.index = px.index.tz_convert("America/New_York")
    px = px[(px.index.date == hoy) & (px.index.hour < 16)]             # premarket + sesión regular de hoy
    if px.empty:
        return 0

    K, IV, OI, SG, DTE, LAB = [], [], [], [], [], []
    for exp in t.options:
        d = datetime.strptime(exp, "%Y-%m-%d").date()
        dte = (d - hoy).days
        if dte < 0 or dte > max_dte:
            continue
        try:
            ch = t.option_chain(exp)
        except Exception:
            continue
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
            LAB.append(np.full(n, f"{exp[5:]} {DIAS[d.weekday()]}", dtype=object))
    if not K:
        return 0
    K, IV, OI, SG, DTE, LAB = (np.concatenate(v) for v in (K, IV, OI, SG, DTE, LAB))

    S = px.values.astype(float)[:, None]                                  # (velas, 1)
    h = np.maximum(16 - (np.asarray(px.index.hour) + np.asarray(px.index.minute) / 60.0), 0.5)    # horas hasta las 16:00 en cada vela
    T = (DTE[None, :] + h[:, None] / 24) / 365                            # (velas, contratos)
    V = OI[None, :] * bs_gamma(S, K[None, :], T, IV[None, :]) * S**2 / 1e6
    V = np.where(np.where(SG[None, :] > 0, K[None, :] > S, K[None, :] < S), V, 0.0)   # solo OTM, como tu columna
    horas = [f"~{ts:%H:%M}" for ts in px.index]

    n_lineas = 0
    for sg, lado in ((1.0, "CALL"), (-1.0, "PUT")):
        cols = np.where(SG == sg)[0]
        if len(cols) == 0:
            continue
        # muro swing: suma de todos los vencimientos por strike, el strike más alto de cada vela
        ks, inv = np.unique(K[cols], return_inverse=True)
        M = np.zeros((len(cols), len(ks)))
        M[np.arange(len(cols)), inv] = 1.0
        por_strike = V[:, cols] @ M
        b = int(por_strike.max(axis=1).argmax())
        if por_strike[b].max() > 0:
            actualizar_max(sym, f"Swing {lado}", (ks[int(por_strike[b].argmax())], float(por_strike[b].max())), horas[b])
            n_lineas += 1
        # muro por vencimiento: el contrato más alto de cada vela
        for lab in dict.fromkeys(LAB[cols]):
            c = cols[LAB[cols] == lab]
            sub = V[:, c]
            i, j = np.unravel_index(sub.argmax(), sub.shape)
            if sub[i, j] > 0:
                actualizar_max(sym, f"{lab} {lado}", (K[c][j], float(sub[i, j])), horas[i])
                n_lineas += 1
    return n_lineas


def seguro_reconstruir(sym: str, max_dte: int):
    try:
        return sym, reconstruir_max(sym, max_dte)
    except Exception as e:
        return sym, str(e)


# ---------------------------------------------------- etapa 1: rango esperado
def base_rango(sym: str) -> dict:
    """Mismo cálculo de top10_telegram.py sin gamma: IV ATM + ATR14, ajustado por overnight."""
    t = yf.Ticker(sym)
    daily = t.history(period="6mo", interval="1d").dropna()
    if len(daily) < 20:
        raise ValueError("pocos datos")
    ahora = ahora_et()
    en_curso = daily.index[-1].date() == ahora.date() and ahora.hour < 16    # vela de hoy sin cerrar
    prev = float(daily["Close"].iloc[-2] if en_curso else daily["Close"].iloc[-1])
    px_reg = rv.last_price(t)

    on, px = 1.0, px_reg
    try:
        h = t.history(period="60d", interval="1h", prepost=True).dropna()
        on, _ = rv.overnight_ratio(h, "stock")
        px = float(h["Close"].iloc[-1])            # precio actual incluyendo premarket / after-hours
    except Exception:
        pass

    atr = rv.atr_pct(daily)
    try:
        iv = rv.stock_iv_move(t, px_reg)
    except Exception:
        iv = np.nan
    base = float(np.mean([x for x in (iv, atr) if not np.isnan(x)]))
    return {"sym": sym, "px": px, "prev": prev, "atr": atr, "pct": base * float(np.clip(on, 0.6, 1.6))}


def seguro_base(sym: str) -> dict:
    try:
        return base_rango(sym)
    except Exception as e:
        return {"sym": sym, "error": str(e)}


# ------------------------------------------------------ etapa 2: gamma + muros
def con_gamma(r: dict, max_dte: int) -> dict:
    a = analizar(r["sym"], max_dte, ancho=0.15, max_flip=0.10)
    d = a["d"]
    c, p = d[d["Lado"] == "CALL"]["Valor"].sum(), d[d["Lado"] == "PUT"]["Valor"].sum()
    gex = float((c - p) / (c + p)) if (c + p) > 0 else 0.0         # mismo GEX neto que tu ranking
    pct = r["pct"] * (1 - rv.GEX_STRENGTH * gex)
    try:
        alerta = rv.earnings_flag(yf.Ticker(r["sym"]))
    except Exception:
        alerta = ""
    out = dict(r)
    out.update(a=a, pct=pct, rango=pct * r["px"] / 100, gex=gex, alerta=alerta, vs_normal=pct / r["atr"] if r["atr"] else np.nan)
    return out


def lineas_vencimiento(d: pd.DataFrame, n: int):
    """Líneas 'MM-DD Día (DTE x): CALL k (v) | PUT k (v)' y los muros de cada vencimiento.
    por = [(dte, muro_call, muro_put, etiqueta 'MM-DD Día'), ...]"""
    lines, por = [], []
    for exp, g in d.groupby("Vence"):
        dte, dia = int(g["DTE"].iloc[0]), g["Dia"].iloc[0]
        cw = pw = None
        parts = []
        c, p = g[g["Lado"] == "CALL"], g[g["Lado"] == "PUT"]
        if not c.empty:
            r = c.loc[c["Valor"].idxmax()]
            cw = (float(r["Strike"]), float(r["Valor"]))
            parts.append(f"CALL {cw[0]:g} ({cw[1]:,.0f})")
        if not p.empty:
            r = p.loc[p["Valor"].idxmax()]
            pw = (float(r["Strike"]), float(r["Valor"]))
            parts.append(f"PUT {pw[0]:g} ({pw[1]:,.0f})")
        lines.append(f"{exp[5:]} {dia} (DTE {dte}): " + " | ".join(parts))
        por.append((dte, cw, pw, f"{exp[5:]} {dia}"))
    return lines[:n], por


def objetivos(px, prev, rango, walls, por, pin):
    """Nivel más cercano por arriba y por abajo del precio (zona del día, muros y PIN)."""
    arriba, abajo = [(prev + rango, "techo zona")], [(prev - rango, "piso zona")]
    if "call" in walls:
        arriba.append((walls["call"][0], "Call Wall swing"))
    if "put" in walls:
        abajo.append((walls["put"][0], "Put Wall swing"))
    if por:
        dte, cw, pw, _ = por[0]
        if cw:
            arriba.append((cw[0], f"Call Wall {dte}DTE"))
        if pw:
            abajo.append((pw[0], f"Put Wall {dte}DTE"))
    if pin:
        (arriba if pin > px else abajo).append((pin, "PIN"))
    up = [x for x in arriba if x[0] > px]
    dn = [x for x in abajo if x[0] < px]
    return (min(up) if up else None), (max(dn) if dn else None)


def direccion(px: float, prev: float) -> str:
    ch = (px / prev - 1) * 100
    return "ALCISTA" if ch > UMBRAL_DIR else "BAJISTA" if ch < -UMBRAL_DIR else "NEUTRA"


def bloque_accion(x: dict, n: int) -> str:
    a = x["a"]
    d, niv, ratio = a["d"], a["niveles"], a.get("ratio")
    px, prev, rango = x["px"], x["prev"], x["rango"]
    walls = muros_agregados(d)
    lineas, por = lineas_vencimiento(d, n)
    up, dn = objetivos(px, prev, rango, walls, por, niv.get("PIN"))

    nq = (lambda v: f" [NQ ~ {v * ratio:,.0f}]") if ratio else (lambda v: "")
    fmt = lambda t: f"{t[0]:,.2f} ({t[1]}){nq(t[0])}" if t else "ninguno (el precio ya salió de la zona y de los muros)"
    wl = " | ".join(f"{k.upper()} {v[0]:g} ({v[1]:,.0f})" for k, v in walls.items())
    flip = f"Flip {niv['Gamma Flip']:,.2f}" if "Gamma Flip" in niv else "sin flip cercano"
    reg = "gamma NEG (amplifica)" if a["net_spot"] < 0 else "gamma POS (frena)"
    consumido = (px - prev) / rango * 100 if rango else 0

    out = [
        f"{x['sym']} ${px:,.2f} ({(px / prev - 1) * 100:+.1f}% hoy)  ±${rango:,.2f} ({x['pct']:.1f}%)  vs normal {x['vs_normal']:.1f}x"
        + (f"  {x['alerta']}" if x["alerta"] else ""),
        f"  Zona día: {prev - rango:,.2f} - {prev + rango:,.2f} | consumido {consumido:+.0f}%",
        f"  Muro swing: {wl}",
    ]
    out += [f"  {ln}" for ln in lineas]
    out += [
        f"  Objetivo arriba: {fmt(up)}",
        f"  Objetivo abajo : {fmt(dn)}",
        f"  PIN {niv.get('PIN', float('nan')):g} | {flip} | {reg}",
    ]
    out += lineas_max(x["sym"], walls, por, n)
    return "\n".join(out)


# --------------------------------------------------------- correlación con NQ
def correlacion(sym: str) -> dict:
    """Retornos de 15 min de la acción vs NQ (~30 días) y quién anticipa a quién."""
    a = yf.Ticker(sym).history(period="30d", interval="15m", prepost=True)["Close"].rename("a")
    b = yf.Ticker("NQ=F").history(period="30d", interval="15m")["Close"].rename("b")
    df = pd.concat([a, b], axis=1, join="inner").dropna()
    r = df.pct_change()
    r[df.index.to_series().diff() != pd.Timedelta(minutes=15)] = np.nan     # sin saltos entre sesiones
    r = r.dropna()
    if len(r) < 150:
        raise ValueError("pocos datos de 15m")
    c0 = float(r["a"].corr(r["b"]))
    accion_lidera = float(r["a"].corr(r["b"].shift(-1)))     # la acción de hoy vs NQ de la siguiente vela
    nq_lidera = float(r["b"].corr(r["a"].shift(-1)))         # NQ de hoy vs la acción de la siguiente vela
    if accion_lidera - nq_lidera > 0.03:
        lider = "la acción"
    elif nq_lidera - accion_lidera > 0.03:
        lider = "NQ"
    else:
        lider = "simultáneo"
    return {"corr": c0, "lider": lider, "n": len(r)}


def seguro_corr(sym: str):
    try:
        return correlacion(sym)
    except Exception as e:
        return {"error": str(e)}


def tabla_alineacion(nq, acciones, corrs) -> str:
    rows = []
    if nq:
        flip = nq["niveles"].get("Gamma Flip")
        rows.append(["NQ", f"{(nq['px'] / nq['prev'] - 1) * 100:+.2f}", direccion(nq["px"], nq["prev"]),
                     "n/d" if not flip else ("arriba" if nq["px"] > flip else "abajo"),
                     f"{(nq['px'] - nq['prev']) / nq['pts'] * 100:+.0f}%", "-", "-"])
    for x, c in zip(acciones, corrs):
        flip = x["a"]["niveles"].get("Gamma Flip")
        cr = "-" if x["sym"] == "QQQ" or "error" in c else f"{c['corr']:.2f}"
        li = "-" if x["sym"] == "QQQ" or "error" in c else c["lider"]
        rows.append([x["sym"], f"{(x['px'] / x['prev'] - 1) * 100:+.2f}", direccion(x["px"], x["prev"]),
                     "n/d" if not flip else ("arriba" if x["px"] > flip else "abajo"),
                     f"{(x['px'] - x['prev']) / x['rango'] * 100:+.0f}%", cr, li])
    df = pd.DataFrame(rows, columns=["Activo", "Hoy %", "Dirección", "vs Flip", "Consumido", "Corr 15m vs NQ", "Anticipa a"])
    txt = df.to_string(index=False)

    dirs = [direccion(x["px"], x["prev"]) for x in acciones if x["sym"] != "QQQ"]
    if dirs:
        resumen = f"Acciones: {dirs.count('ALCISTA')} alcistas, {dirs.count('BAJISTA')} bajistas, {dirs.count('NEUTRA')} neutras"
        if nq:
            dn = direccion(nq["px"], nq["prev"])
            igual = sum(1 for d in dirs if d == dn)
            resumen += f" | coinciden con NQ ({dn}): {igual} de {len(dirs)}"
        txt += "\n" + resumen
    return txt


# ----------------------------------------------------------------------- run
def run(tickers, max_dte, lineas, con_nq, send_tg, workers, reset_max=False, reconstruir=True):
    cargar_max(forzar_reset=reset_max)
    ses = sesion_actual()
    stamp = f"{ahora_et():%d/%m %H:%M} ET"
    print(f"Combo NQ | {stamp} | sesión: {ses} | analizando {', '.join(tickers)}...")

    nq = None
    if con_nq:
        try:
            nqs = ri.evaluar(["NQ"])
            nq = nqs[0] if nqs else None
        except Exception as e:
            print(f"[!] NQ: {e}")

    with ThreadPoolExecutor(max_workers=workers) as ex:
        bases = list(ex.map(seguro_base, tickers))
    for b in bases:
        if "error" in b:
            print(f"[!] {b['sym']}: {b['error']}")
    bases = [b for b in bases if "error" not in b]

    acciones = []
    for b in bases:
        try:
            acciones.append(con_gamma(b, max_dte))
        except Exception as e:
            print(f"[!] {b['sym']}: gamma no disponible ({e})")
    if not acciones and not nq:
        print("[!] Sin datos")
        return

    with ThreadPoolExecutor(max_workers=workers) as ex:
        corrs = list(ex.map(seguro_corr, [x["sym"] for x in acciones]))

    if reconstruir:                       # una sola vez por acción y por día
        hechos = ESTADO_MAX.setdefault("reconstruido", {})
        pend = [x["sym"] for x in acciones if x["sym"] not in hechos]
        if pend:
            print(f"Reconstruyendo máximos aproximados de hoy: {', '.join(pend)}...")
            with ThreadPoolExecutor(max_workers=workers) as ex:
                for sym, r in ex.map(lambda s_: seguro_reconstruir(s_, max_dte), pend):
                    if isinstance(r, str):
                        print(f"[!] {sym}: no se pudo reconstruir ({r})")
                    elif r:
                        hechos[sym] = f"{ahora_et():%H:%M}"

    bloques = []
    if nq:
        bloques.append("NQ (rango y niveles de QQQ en puntos de NQ)\n" + ri.bloque(nq))
    bloques += [bloque_accion(x, lineas) for x in acciones]
    guardar_max()
    alin = tabla_alineacion(nq, acciones, corrs)
    nota = ("Referencia de datos, no señal de entrada. Objetivos = nivel más cercano entre zona del día, muros y PIN. "
            "Corr 15m: 1.00 = se mueven idénticos, 0 = sin relación.")

    print("\n" + "\n\n".join(bloques))
    print("\n=== ALINEACIÓN Y CORRELACIÓN ===\n" + alin)
    print("\n" + nota)

    if send_tg:
        msgs = [f"<b>COMBO NQ</b> {stamp} | {ses} | gamma 0-{max_dte} DTE"]
        msgs += [f"<pre>{html.escape(b)}</pre>" for b in bloques]
        msgs.append(f"<b>Alineación y correlación</b>\n<pre>{html.escape(alin)}</pre>")
        msgs.append(html.escape(nota))
        rv.tg_send(msgs)


def main():
    argv = sys.argv[1:]
    send = "--no-telegram" not in argv
    con_nq = "--sin-nq" not in argv
    reset_max = "--reset-max" in argv
    reconstruir = "--sin-reconstruir" not in argv
    max_dte, lineas, loop, workers = 8, 4, None, 4
    for a in argv:
        if a.startswith("--dte="):
            max_dte = int(a.split("=")[1])
        elif a.startswith("--lineas="):
            lineas = int(a.split("=")[1])
        elif a.startswith("--workers="):
            workers = int(a.split("=")[1])
        elif a.startswith("--loop"):
            loop = float(a.split("=")[1]) if "=" in a else 15.0
    tickers = [a.upper() for a in argv if not a.startswith("-")] or DEFAULT

    while True:
        run(tickers, max_dte, lineas, con_nq, send, workers, reset_max, reconstruir)
        reset_max = False          # el reset manual solo aplica a la primera corrida
        if loop is None:
            break
        print(f"\n(siguiente corrida en {loop:g} min)")
        time.sleep(loop * 60)


if __name__ == "__main__":
    main()
