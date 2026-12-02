"""
RANGO ESPERADO DEL DÍA para índices y futuros: NQ, NDX, MES (ES) y SPX,
con los niveles de gamma wall en los puntos de cada instrumento.

Misma lógica de ranking_volatilidad.py (IV + ATR14 + overnight + GEX), pero para índices:
  * Rango esperado en PUNTOS y en DÓLARES POR CONTRATO (NQ = $20/pto, MES = $5/pto)
  * Zona del día = cierre previo (16:00 ET) ± rango, y cuánto del rango ya se consumió
  * Call Wall, Put Wall, PIN y Gamma Flip (calculados con las opciones de QQQ / SPY y
    convertidos a puntos de cada instrumento con el ratio en vivo)
  * Alerta: EXPANDIDO (vs normal >= 1.4x) o TRANQUILO (<= 0.8x)

Notas:
  * NQ y NDX son el mismo subyacente (futuro vs índice contado); MES y SPX igual (MES
    sigue al ES). Los números salen casi idénticos; cambia la base entre futuro e índice.
  * La IV es VXN para NQ/NDX y VIX para MES/SPX. El overnight se mide con el futuro.
  * Se puede usar en cualquier sesión (Asia, Londres, premarket, regular y after-hours): el
    rango y la zona son del día completo. Los niveles gamma se basan en el OI y la IV del
    último cierre regular, y fuera de horario se convierten a puntos con el futuro a las 16:00.

REQUIERE en la MISMA carpeta: ranking_volatilidad.py, gamma_wall_dia.py y gamma_wall_scanner.py.

USO:
  python rango_indices.py                  -> NQ, NDX, MES, SPX; envía a Telegram
  python rango_indices.py NQ MES           -> solo esos
  python rango_indices.py --no-telegram    -> solo consola
  python rango_indices.py --loop=30        -> repite cada 30 min; Ctrl+C para parar

pip install yfinance pandas numpy
"""
import html
import sys
import time
from datetime import datetime

import numpy as np
import pandas as pd
import yfinance as yf

import ranking_volatilidad as rv
from gamma_wall_dia import analizar
from gamma_wall_scanner import last_price, tg_send

# dato: símbolo de precio | iv: índice de vol implícita | etf: opciones para el gamma
# over: futuro con el que se mide el overnight | mult: $ por punto por contrato
INSTR = {
    "NQ":  {"dato": "NQ=F",  "iv": "^VXN", "etf": "QQQ", "over": "NQ=F", "mult": 20},
    "NDX": {"dato": "^NDX",  "iv": "^VXN", "etf": "QQQ", "over": "NQ=F", "mult": None},
    "MES": {"dato": "ES=F",  "iv": "^VIX", "etf": "SPY", "over": "ES=F", "mult": 5},
    "SPX": {"dato": "^GSPC", "iv": "^VIX", "etf": "SPY", "over": "ES=F", "mult": None},
}


def cierre_16h_futuro(sym: str):
    """Precio del futuro a las 16:00 ET (cierre de la barra horaria de las 15:00) más reciente ya terminada."""
    h = yf.Ticker(sym).history(period="10d", interval="1h").dropna().tz_convert("America/New_York")
    ahora = pd.Timestamp.now(tz="America/New_York")
    b = h[(h.index.hour == 15) & (h.index + pd.Timedelta(hours=1) <= ahora)]
    return float(b["Close"].iloc[-1]) if not b.empty else None


def cierre_previo(daily: pd.DataFrame, sym: str = "") -> float:
    """
    Cierre de referencia del día. Futuros: el de las 16:00 ET (el mismo momento al que se
    calculan los niveles gamma), tomado de las velas de 1 hora para no depender de cómo
    Yahoo etiqueta la vela diaria. Índices/acciones: la última vela diaria ya completa.
    """
    if sym.endswith("=F"):
        try:
            c = cierre_16h_futuro(sym)
            if c:
                return c
        except Exception:
            pass
    ahora = pd.Timestamp.now(tz="America/New_York")
    hoy_en_curso = daily.index[-1].date() == ahora.date() and ahora.hour < 16
    return float(daily["Close"].iloc[-2] if hoy_en_curso else daily["Close"].iloc[-1])


def evaluar(nombres):
    cache_iv, cache_on, cache_g = {}, {}, {}
    res = []

    for nombre in nombres:
        cfg = INSTR[nombre]
        try:
            t = yf.Ticker(cfg["dato"])
            daily = t.history(period="6mo", interval="1d").dropna()
            px = last_price(t)
            prev = cierre_previo(daily, cfg["dato"])
            atr = rv.atr_pct(daily)

            if cfg["iv"] not in cache_iv:
                try:
                    cache_iv[cfg["iv"]] = rv.implied_move_pct(cfg["iv"])
                except Exception as e:
                    print(f"[!] IV {cfg['iv']} no disponible ({e}) -> uso solo ATR")
                    cache_iv[cfg["iv"]] = np.nan
            iv = cache_iv[cfg["iv"]]

            if cfg["over"] not in cache_on:
                try:
                    h = yf.Ticker(cfg["over"]).history(period="60d", interval="1h").dropna()
                    cache_on[cfg["over"]] = rv.overnight_ratio(h, "fut")[0]
                except Exception as e:
                    print(f"[!] overnight {cfg['over']} no disponible ({e}) -> neutro")
                    cache_on[cfg["over"]] = 1.0
            on = cache_on[cfg["over"]]

            if cfg["etf"] not in cache_g:
                try:
                    a = analizar(cfg["etf"], 1)
                    d = a["d"]
                    c, p = d[d["Lado"] == "CALL"]["Valor"].sum(), d[d["Lado"] == "PUT"]["Valor"].sum()
                    cache_g[cfg["etf"]] = (a, float((c - p) / (c + p)) if (c + p) > 0 else 0.0)
                except Exception as e:
                    print(f"[!] gamma {cfg['etf']} no disponible ({e}) -> sin niveles")
                    cache_g[cfg["etf"]] = (None, 0.0)
            a, gex = cache_g[cfg["etf"]]

            base = float(np.mean([x for x in (iv, atr) if not np.isnan(x)]))
            pct = base * float(np.clip(on, 0.6, 1.6)) * (1 - rv.GEX_STRENGTH * gex)
            pts = pct * px / 100

            niveles, factor, net_spot = {}, None, None
            if a is not None:
                # puntos del instrumento por cada $1 del ETF (futuros: ratio consistente también fuera de horario)
                factor = a["ratio"] if (cfg["dato"].endswith("=F") and a.get("ratio")) else px / a["spot"]
                niveles = {k: v * factor for k, v in a["niveles"].items()}
                net_spot = a["net_spot"]

            res.append(
                {
                    "sym": nombre, "px": px, "prev": prev, "pct": pct, "pts": pts,
                    "usd": pts * cfg["mult"] if cfg["mult"] else None, "mult": cfg["mult"],
                    "vs_normal": pct / atr if atr else np.nan, "niveles": niveles, "net_spot": net_spot,
                    "etf": cfg["etf"],
                }
            )
        except Exception as e:
            print(f"[!] {nombre}: {e}")
    return res


# ------------------------------------------------------------------- reporte
def alerta(x) -> str:
    if x["vs_normal"] >= 1.4:
        return "EXPANDIDO"
    if x["vs_normal"] <= 0.8:
        return "TRANQUILO"
    return "-"


def celda_nivel(nivel, px, prev, pts):
    if nivel is None:
        return "-"
    dist = (nivel / px - 1) * 100
    veces = abs(nivel - prev) / pts if pts else float("nan")
    fuera = "*" if abs(nivel - prev) > pts else ""
    return f"{nivel:,.0f} ({dist:+.1f}%, {veces:.1f}x){fuera}"


def regimen(x) -> str:
    if x["net_spot"] is None:
        return "n/d"
    return "gamma NEG (amplifica)" if x["net_spot"] < 0 else "gamma POS (frena)"


def bloque(x) -> str:
    px, prev, pts, niv = x["px"], x["prev"], x["pts"], x["niveles"]
    consumido = (px - prev) / pts * 100 if pts else 0
    usd = f" = ±${x['usd']:,.0f}/contrato" if x["usd"] else ""
    lines = [
        f"{x['sym']:<4} {px:,.2f}  ±{pts:,.0f} pts ({x['pct']:.2f}%){usd}  vs normal {x['vs_normal']:.2f}x",
        f"  Cierre previo (ref. 16:00 ET): {prev:,.2f}",
        f"  Zona día: {prev - pts:,.0f} - {prev + pts:,.0f} | consumido {consumido:+.0f}%",
    ]
    if niv:
        lines.append(f"  Target arriba: Call Wall {celda_nivel(niv.get('Call Wall'), px, prev, pts)}")
        lines.append(f"  Target abajo : Put Wall  {celda_nivel(niv.get('Put Wall'), px, prev, pts)}")
        flip = f"{niv['Gamma Flip']:,.0f}" if "Gamma Flip" in niv else "sin flip cercano"
        lines.append(f"  PIN {niv['PIN']:,.0f} | Flip {flip} | {regimen(x)}  (gamma de {x['etf']})")
    if alerta(x) != "-":
        lines.append(f"  !! día {alerta(x)}")
    return "\n".join(lines)


def tabla(res) -> pd.DataFrame:
    rows = []
    for x in res:
        px, prev, pts = x["px"], x["prev"], x["pts"]
        rows.append(
            {
                "Instrumento": x["sym"],
                "Precio": f"{px:,.2f}",
                "Mov %": f"{x['pct']:.2f}",
                "Rango ±pts": f"{pts:,.0f}",
                "±$/contrato": f"{x['usd']:,.0f}" if x["usd"] else "-",
                "Zona día": f"{prev - pts:,.0f}-{prev + pts:,.0f}",
                "Consumido": f"{(px - prev) / pts * 100:+.0f}%",
                "vs normal": f"{x['vs_normal']:.2f}x",
                "Régimen": regimen(x),
                "Alerta": alerta(x),
            }
        )
    return pd.DataFrame(rows)


def run(nombres, send_tg):
    res = evaluar(nombres)
    if not res:
        print("[!] Sin datos")
        return
    res = sorted(res, key=lambda x: x["pct"], reverse=True)

    print("\n=== RANGO ESPERADO DEL DÍA (heurístico) ===")
    print(tabla(res).to_string(index=False))
    print("(Nx = distancia al muro en rangos esperados desde el cierre previo; * = fuera de la zona del día)")
    print("\n" + "\n\n".join(bloque(x) for x in res))

    if send_tg:
        tg_send(
            [
                f"<b>RANGO ESPERADO DEL DÍA</b> {datetime.now():%d/%m %H:%M}",
                "<pre>" + html.escape("\n\n".join(bloque(x) for x in res)) + "</pre>",
                "Nx = distancia al muro en rangos esperados (cierre previo); * = muro fuera de la zona del día",
            ]
        )


def main():
    argv = sys.argv[1:]
    send = "--no-telegram" not in argv
    loop = None
    for a in argv:
        if a.startswith("--loop"):
            loop = float(a.split("=")[1]) if "=" in a else 30.0
    nombres = [a.upper() for a in argv if not a.startswith("-")] or list(INSTR)
    malos = [n for n in nombres if n not in INSTR]
    if malos:
        sys.exit(f"Instrumento no soportado: {', '.join(malos)}. Opciones: {', '.join(INSTR)}")

    while True:
        run(nombres, send)
        if loop is None:
            break
        print(f"\n(siguiente corrida en {loop:g} min)")
        time.sleep(loop * 60)


if __name__ == "__main__":
    main()
