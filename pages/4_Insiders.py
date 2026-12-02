import xml.etree.ElementTree as ET
from datetime import date, datetime, timedelta
from types import SimpleNamespace

import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st
import yfinance as yf

import radar_insiders as rad
from insider_monitor import get, recent_filings, ticker_to_cik
from niveles_insiders import agrupar_zonas, parse_144, parse_form4, ya_confirmado

st.set_page_config(page_title="Insiders", layout="wide")
st.title("Insiders")
tab_radar, tab_niv = st.tabs(["Radar (todo el mercado)", "Niveles por ticker"])


@st.cache_data(ttl=86400, show_spinner=False)
def mapa_cik() -> dict:
    return ticker_to_cik()


@st.cache_data(ttl=300, show_spinner="Leyendo EDGAR...")
def radar(dias: int, paginas: int, solo144: bool, min_valor: float, min_compra: float):
    args = SimpleNamespace(dias=dias, paginas=paginas, solo_144=solo144,
                           min_valor=min_valor, min_compra=min_compra, min_shares=0)
    cik_ticker = {c: t for t, c in mapa_cik().items()}
    return rad.escanear(args, cik_ticker, set())


@st.cache_data(ttl=1800, show_spinner="Leyendo Form 4 y 144 de EDGAR...")
def calcular_niveles(tk: str, days: int, min_shares: float, zona: float, sin144: bool):
    cik = mapa_cik().get(tk)
    if not cik:
        raise ValueError(f"{tk} no se encontró en EDGAR (los ETFs no tienen insiders)")
    since = (date.today() - timedelta(days=days)).isoformat()
    f4, f144 = [], []
    for f in recent_filings(cik, since):
        fdate = datetime.strptime(f["date"], "%Y-%m-%d").date()
        try:
            contenido = get(f["xml_url"]).content
            if f["form"] == "144":
                if not sin144:
                    f144 += parse_144(contenido, fdate)
            else:
                f4 += parse_form4(contenido, fdate)
        except (requests.RequestException, ET.ParseError):
            continue
    f4 = [e for e in f4 if e["shares"] >= min_shares]
    f144 = [e for e in f144 if e["shares"] >= min_shares]
    pend = [e for e in f144 if not ya_confirmado(e, f4)]
    usados = sorted(f4 + pend, key=lambda e: e["date"], reverse=True)
    return usados, agrupar_zonas(usados, zona)


with tab_radar:
    st.caption("Ventas y compras grandes de insiders (Form 144 y Form 4) en todo el mercado.")
    r1, r2, r3, r4 = st.columns(4)
    modo = r1.selectbox("Modo", ["En vivo", "Últimos 1 día", "Últimos 3 días"])
    min_valor = r2.number_input("Ventas desde (USD)", value=5_000_000, step=1_000_000)
    min_compra = r3.number_input("Compras desde (USD)", value=100_000, step=50_000)
    solo144 = r4.checkbox("Solo avisos 144 (más rápido)", value=False)
    dias = {"En vivo": 0, "Últimos 1 día": 1, "Últimos 3 días": 3}[modo]
    if st.button("Buscar", type="primary", key="b_radar"):
        try:
            st.session_state["radar"] = radar(dias, 2, solo144, float(min_valor), float(min_compra))
        except Exception as e:
            st.error(f"No se pudo leer EDGAR: {e}")
    evs = st.session_state.get("radar")
    if evs is not None:
        if not evs:
            st.info("Sin operaciones grandes con esos filtros.")
        else:
            df = pd.DataFrame([{
                "Fecha": e["date"], "Ticker": e["ticker"], "Tipo": e["side"], "Fuente": e["fuente"],
                "Acciones": round(e["shares"]), "Nivel": round(e["price"], 2), "Valor USD": round(e["value"]),
                "Insider": e["owner"], "Plan 10b5-1": "sí" if e["plan"] else "",
            } for e in evs])
            res = df.pivot_table(index="Ticker", columns="Tipo", values="Valor USD", aggfunc="sum", fill_value=0)
            st.subheader("Resumen por ticker")
            st.dataframe(res, use_container_width=True)
            st.subheader("Operaciones")
            st.dataframe(df, use_container_width=True, hide_index=True)
            st.caption("Nivel de un Form 144 = aproximado (valor de mercado declarado / acciones).")

with tab_niv:
    n1, n2, n3, n4 = st.columns(4)
    tk = n1.text_input("Ticker", "PLTR").upper().strip()
    days = n2.slider("Días hacia atrás", 30, 365, 90, 15)
    min_shares = n3.number_input("Acciones mínimas", value=10000, step=5000)
    zona = n4.slider("Agrupar niveles dentro de (%)", 0.5, 5.0, 1.0, 0.5)
    sin144 = st.checkbox("Solo Form 4 (precios reales)", value=False)
    if st.button("Calcular niveles", type="primary", key="b_niv") and tk:
        try:
            st.session_state["niv"] = (tk, calcular_niveles(tk, days, float(min_shares), zona, sin144), days)
        except Exception as e:
            st.error(str(e))
    if "niv" in st.session_state:
        tk_, (usados, zonas), dias_ = st.session_state["niv"]
        if not usados:
            st.info("No hay operaciones que cumplan el mínimo de acciones en ese período.")
        else:
            px = yf.Ticker(tk_).history(period="1y" if dias_ > 180 else "6mo")["Close"]
            fig = go.Figure(go.Scatter(x=px.index, y=px.values, mode="lines", name=tk_))
            for z in zonas:
                fig.add_hline(y=z["avg"], line_dash="dash", line_color="red" if z["side"] == "VENTA" else "green",
                              annotation_text=f"{z['side']} {z['shares']:,.0f} acc")
            fig.update_layout(height=480, margin=dict(l=10, r=10, t=10, b=10))
            st.plotly_chart(fig, use_container_width=True)
            st.subheader("Zonas")
            st.dataframe(pd.DataFrame([{
                "Lado": z["side"], "Nivel medio": round(z["avg"], 2), "Mín": round(z["lo"], 2), "Máx": round(z["hi"], 2),
                "Acciones": round(z["shares"]), "Valor USD": round(z["value"]), "Ops": z["n"],
                "Última": z["ultima"], "Aprox (144)": "sí" if z["aprox"] else "",
            } for z in zonas]), use_container_width=True, hide_index=True)
            st.subheader("Operaciones")
            st.dataframe(pd.DataFrame([{
                "Fecha": e["date"], "Tipo": e["side"], "Fuente": e["fuente"], "Acciones": round(e["shares"]),
                "Nivel": round(e["price"], 2), "Valor USD": round(e["value"]), "Insider": e["owner"],
            } for e in usados]), use_container_width=True, hide_index=True)
