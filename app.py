import streamlit as st

st.set_page_config(page_title="Gamma panel", layout="wide")
st.title("Gamma panel")
st.write("Elige una sección en el menú de la izquierda.")
st.markdown(
    "- **Niveles**: velas de 5 min con los muros de gamma swing y la tabla de contratos.\n"
    "- **Anomalías**: acciones donde CALL y PUT coinciden en el mismo strike y el precio reaccionó.\n"
    "- **Combo NQ**: el reporte de combo_nq (rango esperado, muros, objetivos, máximos de sesión).\n"
    "- **Insiders**: radar de compras y ventas grandes, y niveles por ticker."
)
st.caption("Referencia de datos (yfinance y EDGAR), no señal de entrada.")
