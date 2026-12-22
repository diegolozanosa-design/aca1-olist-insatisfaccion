"""App Streamlit · Predicción de clientes insatisfechos (Olist) · ACA 1 Aprendizaje Automático · CUN · Grupo 9"""
import json
from pathlib import Path

import altair as alt
import joblib
import numpy as np
import pandas as pd
import streamlit as st

BASE = Path(__file__).parent
st.set_page_config(page_title="Riesgo de cliente insatisfecho · Olist", page_icon="📦", layout="wide")


@st.cache_resource
def cargar():
    meta = json.loads((BASE / "models" / "metadata.json").read_text(encoding="utf-8"))
    modelos = {n: joblib.load(BASE / "models" / f) for n, f in meta["archivos"].items()}
    return meta, modelos


meta, modelos = cargar()
NUM, CAT, MED = meta["num"], meta["cat"], meta["mediana"]
MET = meta["metricas_prueba"]
COLORES = {"Regresión logística": "#7f8c8d", "LightGBM": "#27ae60", "Red neuronal MLP": "#8e44ad"}
nombre_cat = lambda s: s.replace("_", " ").capitalize()


def fila_pedido(v: dict) -> pd.DataFrame:
    """Convierte las entradas del formulario en las 31 variables que esperan los pipelines."""
    f = dict(MED)
    f.update(v)
    f["pay_total"] = v["price_total"] + v["freight_total"]
    f["freight_ratio"] = v["freight_total"] / max(v["price_total"], 0.01)
    f["delay_days"] = v["delivery_days"] - v["estimated_days"]
    f["is_late"] = int(f["delay_days"] > 0)
    f["same_state"] = int(v["customer_state"] == v["seller_state"])
    f["n_products"] = v["n_items"]
    f["seller_bad_rate"] = (v["seller_bad_pct"] / 100 * v["seller_hist_reviews"] + 0.13 * 10) / (v["seller_hist_reviews"] + 10)
    return pd.DataFrame([f])[NUM + CAT]


def predecir(df: pd.DataFrame, nombres) -> pd.DataFrame:
    return pd.DataFrame({n: modelos[n].predict_proba(df[NUM + CAT])[:, 1] for n in nombres}, index=df.index)


# ------------------------------------------------------------------ encabezado
st.title("📦 ¿Este cliente va a quedar insatisfecho?")
st.caption("Predicción, en el momento de la entrega, de la probabilidad de una reseña de 1–2 estrellas · "
           "Olist (8 tablas, 96 470 pedidos) · Grupo 9 – Especialización en IA, CUN")

with st.sidebar:
    st.header("⚙️ Modelos")
    elegidos = st.multiselect("Modelos a comparar", list(modelos), default=list(modelos))
    if not elegidos:
        st.warning("Elige al menos un modelo.")
        st.stop()
    st.markdown("**Umbral de alerta** (fijado en validación para maximizar F1):")
    for n in elegidos:
        st.markdown(f"- {n}: **{MET[n]['Umbral']:.2f}**")
    st.divider()
    st.markdown("**Equipo:** Juan Nicolás Guevara Gracia · Diego Fernando Lozano Sandoval · Álvaro Andrés Ochoa Ponce")
    st.markdown("**Docente:** Hamilton Rivera Flor")

tab1, tab2, tab3, tab4 = st.tabs(["🔮 Simulador de pedido", "📊 Comparativa de modelos", "📋 Priorizar un lote", "ℹ️ Acerca del proyecto"])

# ------------------------------------------------------------------ simulador
with tab1:
    st.subheader("Describe el pedido que se acaba de entregar")
    c1, c2, c3 = st.columns(3)
    cats = meta["categorias"]
    with c1:
        st.markdown("**🛍️ Producto y pago**")
        category = st.selectbox("Categoría", cats["category"], index=cats["category"].index("bed_bath_table"), format_func=nombre_cat)
        price = st.number_input("Precio de los productos (R$)", 1.0, 10000.0, 120.0, step=10.0)
        freight = st.number_input("Valor del flete (R$)", 0.0, 1000.0, 20.0, step=1.0)
        n_items = st.slider("Ítems en el pedido", 1, 10, 1)
        n_sellers = st.slider("Vendedores distintos", 1, 4, 1)
        payment = st.selectbox("Medio de pago", cats["payment_type"], format_func=nombre_cat)
        installments = st.slider("Cuotas", 1, 24, 2)
    with c2:
        st.markdown("**🚚 Logística**")
        estimated = st.slider("Días de entrega prometidos", 3, 60, 22)
        delivery = st.slider("Días reales hasta la entrega", 1, 90, 30)
        carrier = st.slider("Días hasta entregar a la transportadora", 0, 30, 3)
        weight = st.number_input("Peso total (g)", 50, 50000, 1500, step=100)
        retraso = delivery - estimated
        if retraso > 0:
            st.error(f"Llegó **{retraso} días tarde** frente a lo prometido")
        else:
            st.success(f"Llegó **{-retraso} días antes** de lo prometido")
    with c3:
        st.markdown("**🗺️ Geografía e historial**")
        cstate = st.selectbox("Estado del cliente", cats["customer_state"], index=cats["customer_state"].index("RJ"))
        sstate = st.selectbox("Estado del vendedor", cats["seller_state"], index=cats["seller_state"].index("SP"))
        hist = st.slider("Reseñas previas del vendedor", 0, 1000, 60)
        bad = st.slider("% de reseñas malas del vendedor", 0, 100, 12)
        prev = st.slider("Compras previas del cliente", 0, 10, 0)

    v = dict(category=category, price_total=price, freight_total=freight, n_items=n_items, n_sellers=n_sellers,
             payment_type=payment, installments=installments, estimated_days=estimated, delivery_days=delivery,
             carrier_days=carrier, weight_g=weight, customer_state=cstate, seller_state=sstate,
             seller_hist_reviews=hist, seller_bad_pct=bad, customer_prev_orders=prev, n_pay_methods=1)
    X1 = fila_pedido(v)
    p = predecir(X1, elegidos).iloc[0]

    st.divider()
    st.subheader("Resultado")
    cols = st.columns(len(elegidos))
    for col, n in zip(cols, elegidos):
        alerta = p[n] >= MET[n]["Umbral"]
        col.metric(n, f"{p[n] * 100:.1f} %", "🔴 ALERTA: contactar" if alerta else "🟢 sin alerta",
                   delta_color="inverse" if alerta else "normal")
    tasa = meta["tasa_base_prueba"]
    mejor = meta["mejor_modelo"] if meta["mejor_modelo"] in elegidos else elegidos[0]
    veces = p[mejor] / tasa
    st.info(f"Con **{mejor}**, el riesgo de este pedido es **{veces:.1f} veces** la tasa promedio de insatisfacción "
            f"({tasa * 100:.1f} %). " + ("Recomendación: contactar al cliente de forma proactiva (disculpa, seguimiento o cupón)."
                                          if p[mejor] >= MET[mejor]["Umbral"] else "Recomendación: seguimiento estándar."))

    st.markdown("**¿Qué pasa si el pedido se demora más o menos?** (todo lo demás igual)")
    rango = list(range(1, 61, 1))
    sim = pd.concat([fila_pedido({**v, "delivery_days": d}) for d in rango], ignore_index=True)
    curvas = predecir(sim, elegidos)
    curvas["Días reales de entrega"] = rango
    larga = curvas.melt("Días reales de entrega", var_name="Modelo", value_name="Probabilidad")
    linea = alt.Chart(larga).mark_line(strokeWidth=3).encode(
        x="Días reales de entrega:Q", y=alt.Y("Probabilidad:Q", axis=alt.Axis(format="%")),
        color=alt.Color("Modelo:N", scale=alt.Scale(domain=list(COLORES), range=list(COLORES.values()))))
    regla = alt.Chart(pd.DataFrame({"x": [estimated]})).mark_rule(strokeDash=[6, 4], color="red").encode(x="x:Q")
    st.altair_chart((linea + regla).properties(height=300), width="stretch")
    st.caption("La línea roja punteada marca la fecha de entrega prometida.")

# ------------------------------------------------------------------ comparativa
with tab2:
    st.subheader("Desempeño en el periodo de prueba (may–ago 2018, nunca visto en el entrenamiento)")
    tabla = pd.DataFrame(MET).T[["ROC-AUC", "PR-AUC", "Precisión", "Recall", "F1", "Captura top 10 %", "Brier", "Umbral", "ms/pedido"]]
    st.dataframe(tabla.style.format("{:.3f}").highlight_max(subset=["ROC-AUC", "PR-AUC", "F1", "Captura top 10 %"], color="#d5f5e3"),
                 width="stretch")
    st.markdown(f"- Tasa base de insatisfacción en prueba: **{tasa * 100:.1f} %** (un modelo al azar tendría PR-AUC ≈ {tasa:.2f}).\n"
                f"- **Captura top 10 %:** de todos los clientes insatisfechos, qué fracción se alcanza contactando solo al 10 % de pedidos con mayor riesgo (al azar sería 10 %).\n"
                f"- Mejor modelo por PR-AUC: **{meta['mejor_modelo']}**.")
    for img, cap in [("comparativa.png", "Curvas ROC y Precisión–Recall"), ("matrices.png", "Matrices de confusión con el umbral de validación"),
                     ("importancia.png", "Variables más importantes del mejor modelo"), ("eda.png", "Análisis exploratorio")]:
        ruta = BASE / "figs" / img
        if ruta.exists():
            st.image(str(ruta), caption=cap, width="stretch")

# ------------------------------------------------------------------ lote
with tab3:
    st.subheader("Prioriza los contactos de CRM para un lote de pedidos")
    st.markdown("Sube un CSV con las mismas columnas del archivo de ejemplo, o usa 200 pedidos reales del periodo de prueba.")
    archivo = st.file_uploader("CSV de pedidos", type="csv")
    df = pd.read_csv(archivo) if archivo else pd.read_csv(BASE / "data" / "pedidos_ejemplo.csv")
    faltan = [c for c in NUM + CAT if c not in df.columns]
    if faltan:
        st.error(f"Faltan columnas: {', '.join(faltan)}")
    else:
        modelo_lote = st.selectbox("Modelo para ordenar", elegidos, index=elegidos.index(mejor) if mejor in elegidos else 0)
        pct = st.slider("% de pedidos que el equipo puede contactar", 5, 50, 10)
        df["riesgo"] = predecir(df, [modelo_lote])[modelo_lote]
        df = df.sort_values("riesgo", ascending=False)
        k = max(1, int(len(df) * pct / 100))
        st.metric("Pedidos a contactar", k, f"riesgo promedio {df.riesgo.head(k).mean() * 100:.1f} % vs {df.riesgo.mean() * 100:.1f} % del lote")
        vista = df.head(k)[["order_id", "riesgo", "category", "delay_days", "delivery_days", "seller_bad_rate", "price_total"]].copy()
        vista["category"] = vista.category.fillna("desconocido").map(nombre_cat)
        st.dataframe(vista.style.format({"riesgo": "{:.1%}", "delay_days": "{:.1f}", "delivery_days": "{:.1f}",
                                         "seller_bad_rate": "{:.1%}", "price_total": "R$ {:.2f}"}), width="stretch")
        st.download_button("⬇️ Descargar lista priorizada", df.to_csv(index=False).encode("utf-8"), "pedidos_priorizados.csv", "text/csv")

# ------------------------------------------------------------------ acerca
with tab4:
    st.subheader("Arquitectura de datos y flujo del proyecto")
    st.markdown("""
**Problema:** la reseña negativa llega después de la entrega. El modelo estima el riesgo **en el momento de la entrega** para que el
equipo de CRM actúe primero.

**Datos:** *Brazilian E-Commerce Public Dataset by Olist* — 8 tablas integradas por pedido:
`orders` + `order_reviews` + `order_items` + `products` + `category_translation` + `sellers` + `order_payments` + `customers`.

**Flujo:** EDA → limpieza (lector robusto de reseñas, imputación, log1p, escalado, one-hot) → 31 variables sin fuga de información
→ 3 modelos (regresión logística, LightGBM, red neuronal MLP 128-64) → validación temporal (entrenamiento hasta feb-2018,
validación mar–abr, prueba may–ago 2018) → esta app.

**Variable objetivo:** `review_score ≤ 2` (13 % de los pedidos entregados).
""")
    st.caption(f"Versiones de entrenamiento: {meta['versiones']}")
