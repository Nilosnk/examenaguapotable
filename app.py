import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import plotly.graph_objects as go

# ========================================
# 🔹 Cargar modelo y preprocesador
# ========================================
model = joblib.load("modelo_potabilidad.pkl")   # tu modelo entrenado
scaler = joblib.load("scaler.pkl")            # tu scaler guardado

# ========================================
# 🔹 Configuración de la página
# ========================================
st.set_page_config(page_title="Predicción de Potabilidad del Agua", page_icon="💧")
st.title("💧 Predicción de Calidad del Agua")
st.markdown("""
Esta aplicación predice si una muestra de agua es **potable (1)** o **no potable (0)** 
en función de sus características químicas principales.
""")

# ========================================
# 🔹 Entradas del usuario
# ========================================
st.header("🔬 Ingrese los valores de la muestra")

col1, col2, col3 = st.columns(3)

with col1:
    ph = st.number_input("pH", min_value=0.0, max_value=14.0, value=7.0)
    hardness = st.number_input("Hardness", min_value=0.0, value=150.0)
    solids = st.number_input("Solids", min_value=0.0, value=20000.0)

with col2:
    chloramines = st.number_input("Chloramines", min_value=0.0, value=7.0)
    sulfate = st.number_input("Sulfate", min_value=0.0, value=300.0)
    conductivity = st.number_input("Conductivity", min_value=0.0, value=400.0)

with col3:
    organic_carbon = st.number_input("Organic_carbon", min_value=0.0, value=10.0)
    trihalomethanes = st.number_input("Trihalomethanes", min_value=0.0, value=60.0)
    turbidity = st.number_input("Turbidity", min_value=0.0, value=3.0)

# ========================================
# 🔹 Preparar datos para predicción
# ========================================
columns = ["ph", "Hardness", "Solids", "Chloramines", "Sulfate",
           "Conductivity", "Organic_carbon", "Trihalomethanes", "Turbidity"]

input_df = pd.DataFrame([[ph, hardness, solids, chloramines, sulfate, conductivity,
                          organic_carbon, trihalomethanes, turbidity]], columns=columns)

# ========================================
# 🔹 Mostrar resultado al presionar botón
# ========================================
st.header("📊 Resultado de la predicción")

if st.button("Predecir"):
    # Escalar y predecir dentro del botón
    scaled_data = scaler.transform(input_df)
    prediction = model.predict(scaled_data)[0]

    # Si el modelo tiene predict_proba, obtenemos la confianza
    if hasattr(model, "predict_proba"):
        prob = model.predict_proba(scaled_data)[0][prediction] * 100
    else:
        prob = None

    # ==========================
    # ✅ Mostrar resultado texto
    # ==========================
    if prediction == 1:
        st.success("✅ El agua es **POTABLE**.")
    else:
        st.error("⚠️ El agua **NO es potable**.")

    if prob:
        st.info(f"**Confianza del modelo:** {prob:.2f}%")

    # ==========================
    # 📊 Gráfica 1: Barras de valores ingresados
    # ==========================
    st.subheader("📈 Valores de los parámetros ingresados")
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.barh(columns, input_df.iloc[0], color='skyblue')
    ax.set_xlabel("Valor")
    ax.set_title("Parámetros químicos de la muestra de agua")
    st.pyplot(fig)

    # ==========================
    # 📟 Gráfica 2: Medidor de confianza (gauge)
    # ==========================
    if prob:
        fig_gauge = go.Figure(go.Indicator(
            mode="gauge+number",
            value=prob,
            title={'text': "Nivel de confianza del modelo"},
            gauge={'axis': {'range': [0, 100]},
                   'bar': {'color': "green" if prediction == 1 else "red"},
                   'steps': [
                       {'range': [0, 50], 'color': '#f5b7b1'},
                       {'range': [50, 100], 'color': '#abebc6'}
                   ]}))
        st.plotly_chart(fig_gauge)

# ========================================
# 🔹 Pie de página
# ========================================
st.markdown("""
---
📘 *Desarrollado por:* **Tu Nombre Aquí**  
💡 *Modelo entrenado con datos químicos para evaluar la potabilidad del agua.*
""")
