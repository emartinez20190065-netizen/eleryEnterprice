from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pandas as pd
import streamlit as st

import scanner_anomalia_niveles as san

st.set_page_config(page_title="Anomalías", layout="wide")
st.title("Anomalías de nivel")
st.caption("Acciones donde el máximo de CALL y de PUT coinciden en el mismo strike y el precio reaccionó.")


@st.cache_data(ttl=900, show_spinner="Escaneando acciones (puede tardar)...")
def escanear(tickers: tuple, dte: int, tol: float, toque: float, reaccion: float):
    a = SimpleNamespace(dte=dte, tol=tol, toque=toque, reaccion=reaccion, rango=0.25)
    with ThreadPoolExecutor(max_workers=4) as ex:
        salida = list(ex.map(lambda s: san.seguro(s, a), tickers))
    hits, errores = [], []
    for s, r in salida:
        if isinstance(r, str):
            errores.append(f"{s}: {r}")
        else:
            hits += r
    return hits, errores


txt = st.text_area("Tickers", " ".join(dict.fromkeys(san.UNIVERSO)), height=90)
a1, a2, a3, a4 = st.columns(4)
dte = a1.slider("Vencimientos hasta (días)", 1, 15, 8)
tol = a2.slider("Tolerancia (strikes)", 0, 3, 0)
reaccion = a3.slider("Reacción mínima (%)", 0.3, 3.0, 1.0, 0.1)
minimo = a4.slider("Líneas que deben coincidir", 1, 4, 2)
solo_reac = st.checkbox("Solo los que ya reaccionaron", value=False)

if st.button("Escanear", type="primary"):
    tickers = tuple(dict.fromkeys(t.upper() for t in txt.replace(",", " ").split()))
    st.session_state["anom"] = escanear(tickers, dte, float(tol), 0.4, float(reaccion))

if "anom" in st.session_state:
    hits, errores = st.session_state["anom"]
    hits = [h for h in hits if len(h["miembros"]) >= minimo]
    if solo_reac:
        hits = [h for h in hits if h["reac"]["estado"] == "REACCIONÓ"]
    hits.sort(key=lambda h: (san.RANGO_ESTADO[h["reac"]["estado"]], -len(h["miembros"]), -h["reac"].get("mag", 0)))
    if not hits:
        st.info("Sin coincidencias con esos filtros.")
    else:
        filas = [{
            "Ticker": h["sym"], "Nivel": round(h["nivel"], 2), "Precio": round(h["spot"], 2),
            "Líneas": " + ".join(m["etq"] for m in h["miembros"]), "Estado": h["reac"]["estado"],
            "Reacción %": round(h["reac"].get("signo", 0), 1) if h["reac"]["estado"] == "REACCIONÓ" else None,
        } for h in hits]
        st.dataframe(pd.DataFrame(filas), use_container_width=True, hide_index=True)
        for h in hits:
            with st.expander(f"{h['sym']} nivel {h['nivel']:g}: {h['reac']['estado']}"):
                st.code(san.texto_hit(h), language=None)
    if errores:
        with st.expander(f"{len(errores)} tickers con error"):
            st.write("\n".join(errores))
