import contextlib
import io

import streamlit as st

st.set_page_config(page_title="Ranking", layout="wide")
st.title("Ranking y rango esperado")
tab_rank, tab_rango = st.tabs(["Ranking de volatilidad", "Rango de índices"])

with tab_rank:
    try:
        import ranking_volatilidad as rv
    except Exception as e:
        st.error("No se pudo cargar ranking_volatilidad.py")
        st.code(str(e), language=None)
    else:
        @st.cache_data(ttl=600, show_spinner="Calculando ranking...")
        def correr_ranking(tickers: tuple) -> str:
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rv.run(list(tickers), False)
            return buf.getvalue()

        st.caption("Vacío = futuros ES, NQ, YM, GC con liquidez de la Fed. O escribe acciones: TSLA NVDA AAPL")
        txt = st.text_input("Tickers (opcional)", "")
        if st.button("Calcular ranking", type="primary"):
            st.session_state["rank"] = correr_ranking(tuple(txt.upper().split()))
        if "rank" in st.session_state:
            st.code(st.session_state["rank"], language=None)

with tab_rango:
    try:
        import rango_indices as ri
    except Exception as e:
        st.error("Esta sección necesita gamma_wall_dia.py en el repositorio.")
        st.code(str(e), language=None)
    else:
        @st.cache_data(ttl=600, show_spinner="Calculando rango esperado...")
        def correr_rango(nombres: tuple) -> str:
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                ri.run(list(nombres), False)
            return buf.getvalue()

        sel = st.multiselect("Instrumentos", list(ri.INSTR), default=list(ri.INSTR))
        if st.button("Calcular rango", type="primary") and sel:
            st.session_state["rango"] = correr_rango(tuple(sel))
        if "rango" in st.session_state:
            st.code(st.session_state["rango"], language=None)
