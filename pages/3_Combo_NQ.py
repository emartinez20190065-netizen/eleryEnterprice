import contextlib
import io

import streamlit as st

st.set_page_config(page_title="Combo NQ", layout="wide")
st.title("Combo NQ")

try:
    import combo_nq
except Exception as e:
    st.error("Falta un archivo para esta sección. Sube al repositorio: ranking_volatilidad.py, rango_indices.py y gamma_wall_dia.py.")
    st.code(str(e), language=None)
    st.stop()


@st.cache_data(ttl=600, show_spinner="Calculando combo (puede tardar un par de minutos)...")
def correr(tickers: tuple, dte: int, lineas: int, con_nq: bool) -> str:
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        combo_nq.run(list(tickers), dte, lineas, con_nq, False, 4, False, True)
    return buf.getvalue()


c1, c2, c3, c4 = st.columns([3, 2, 2, 1])
tickers = tuple(c1.text_input("Tickers", "NVDA AMD MU QQQ").upper().split())
dte = c2.slider("Vencimientos hasta (días)", 1, 15, 8)
lineas = c3.slider("Líneas por acción", 1, 8, 4)
con_nq = c4.checkbox("Con NQ", value=True)

if st.button("Correr combo", type="primary") and tickers:
    st.session_state["combo"] = correr(tickers, dte, lineas, con_nq)
if st.button("Limpiar caché"):
    st.cache_data.clear()
if "combo" in st.session_state:
    st.code(st.session_state["combo"], language=None)
