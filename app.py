import streamlit as st
import pandas as pd
import joblib

# ====================================
# 1. Cargar modelo entrenado
# ====================================
modelo = joblib.load("modelo_ocupacion.pkl")

# ====================================
# 2. Interfaz Streamlit
# ====================================
st.title("Predicción de Ocupación de Vuelos ✈️")

df_final = pd.read_csv("df_final.csv")

# Suponiendo que df_final ya existe con los valores únicos
# Si no, podés definir listas con las opciones manualmente
# Ejemplo:
# rutas = ["AEP-COR", "EZE-MDZ", "COR-SLA"]
# dia_semana_list = ["Lunes", "Martes", "Miércoles", "Jueves", "Viernes", "Sábado", "Domingo"]
# ...

Min = round(df_final['tarifa_promedio'].min(),0)
Max = round(df_final['tarifa_promedio'].max(),0)

ruta = st.selectbox("Ruta", df_final['ruta'].tolist())
dia_semana = st.selectbox("Dia de semana", df_final['dia_semana'].tolist())
hora_salida = st.selectbox("Hora de salida", df_final['hora_salida'].tolist())
aircraft_code = st.selectbox("Aircraft Code", df_final['aircraft_code'].tolist())
tarifa_promedio = st.number_input(
    "Tarifa promedio (USD)",
    min_value=int(Min),
    max_value=int(Max),
    value=int(Min),   # valor inicial = mínimo del dataset
    step=1000
)
cantidad_asientos = st.selectbox("Cantidad Asientos", df_final['Cantidad_asientos'].tolist())

# ====================================
# 3. Crear dataframe con los inputs
# ====================================
nuevos_datos = pd.DataFrame({
    "ruta": [ruta],
    "dia_semana": [dia_semana],
    "hora_salida": [hora_salida],
    "aircraft_code": [aircraft_code],
    "tarifa_promedio": [tarifa_promedio],
    "Cantidad_asientos": [cantidad_asientos]
})

# OneHotEncoding de las entradas nuevas
nuevos_datos_encoded = pd.get_dummies(nuevos_datos)

# saco las columnas que se usadas para el entrenamiento
X = df_final[[
    'dia_semana',       # categórica
    'hora_salida',      # categórica
    'ruta',             # categórica
    'aircraft_code',    # categórica
    'Cantidad_asientos',# numérica
    'tarifa_promedio'   # numérica
]]
columnas_entrenamiento = X.columns.tolist()

# Alinear columnas con las usadas en el entrenamiento
for col in columnas_entrenamiento:
    if col not in nuevos_datos_encoded.columns:
        nuevos_datos_encoded[col] = 0
nuevos_datos_encoded = nuevos_datos_encoded[columnas_entrenamiento]

# Botón de predicción
if st.button("Predecir Ocupación"):
    prediccion = modelo.predict(nuevos_datos_encoded)[0]
    st.success(f"La ocupación estimada es de **{prediccion:.0f} pasajeros**")

