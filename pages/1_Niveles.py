import plotly.graph_objects as go
import streamlit as st
import yfinance as yf

import gamma_wall_scanner as gws

st.set_page_config(page_title="Niveles", layout="wide")
st.title("Niveles de gamma")


@st.cache_data(ttl=600, show_spinner="Calculando niveles...")
def cargar_niveles(sym: str, max_dte: int):
    spot, d = gws.scan(sym, 0, max_dte)
    px = yf.Ticker(sym).history(period="5d", interval="5m", prepost=True)
    px.index = px.index.tz_convert("America/New_York")
    px = px[px.index.date == px.index[-1].date()]
    return spot, d, px


c1, c2, c3 = st.columns([2, 3, 1])
sym = c1.text_input("Ticker", "PLTR").upper().strip()
max_dte = c2.slider("Vencimientos hasta (días)", 1, 30, 8)
c3.write("")
if c3.button("Actualizar"):
    st.cache_data.clear()

if sym:
    try:
        spot, d, px = cargar_niveles(sym, max_dte)
    except Exception as e:
        st.error(f"No se pudo calcular {sym}: {e}")
        st.stop()
    walls = gws.muros_agregados(d)
    m1, m2, m3 = st.columns(3)
    m1.metric("Precio", f"{spot:,.2f}")
    if "call" in walls:
        m2.metric("Call wall swing", f"{walls['call'][0]:g}")
    if "put" in walls:
        m3.metric("Put wall swing", f"{walls['put'][0]:g}")

    fig = go.Figure(go.Candlestick(x=px.index, open=px["Open"], high=px["High"], low=px["Low"], close=px["Close"], name=sym))
    if "call" in walls:
        fig.add_hline(y=walls["call"][0], line_dash="dash", line_color="green", annotation_text=f"Call wall {walls['call'][0]:g}")
    if "put" in walls:
        fig.add_hline(y=walls["put"][0], line_dash="dash", line_color="red", annotation_text=f"Put wall {walls['put'][0]:g}")
    fig.update_layout(height=520, xaxis_rangeslider_visible=False, margin=dict(l=10, r=10, t=10, b=10))
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Top contratos por gamma wall")
    st.dataframe(gws.tabla_top(d, 10), use_container_width=True, hide_index=True)
    st.subheader("Muro principal por vencimiento")
    st.code("\n".join(gws.muros_por_vencimiento(d, sym)), language=None)
