import datetime as dt
import traceback

import streamlit as st
import yfinance as yf

st.set_page_config(page_title="Diagnóstico")
st.title("Diagnóstico")
st.write("Versión de yfinance:", yf.__version__)
st.write("Hora del servidor (UTC):", dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%M"))
st.write("datetime.now() que ven tus scripts:", dt.datetime.now().strftime("%Y-%m-%d %H:%M"))

sym = st.text_input("Ticker", "QQQ").upper().strip()
if st.button("Probar", type="primary") and sym:
    t = yf.Ticker(sym)
    try:
        h = t.history(period="5d")
        st.write("Velas diarias recibidas:", len(h))
    except Exception:
        st.code(traceback.format_exc(), language=None)
    try:
        ops = t.options
        st.write("Vencimientos recibidos:", len(ops), list(ops)[:6])
        if ops:
            ch = t.option_chain(ops[0])
            st.write(f"Cadena de {ops[0]}: {len(ch.calls)} calls, {len(ch.puts)} puts")
    except Exception:
        st.code(traceback.format_exc(), language=None)
