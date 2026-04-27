import joblib
import pandas as pd
import plotly.express as px
import streamlit as st

# =========================
# Configuración
# =========================
st.set_page_config(
    page_title="Predicción de precio de autos",
    page_icon="🚗",
    layout="wide"
)

st.title("🚗 Predicción de precio de autos usados")
st.write("Modelo de regresión lineal regularizada para estimar precios.")

# =========================
# Cargar modelo y datos
# =========================
@st.cache_resource
def cargar_modelo():
    return joblib.load("modelo_precio_autos.pkl")


@st.cache_data
def cargar_datos():
    df = pd.read_excel("vehicles_us.xlsx")
    df["is_4wd"] = df["is_4wd"].fillna(0)
    return df


modelo = cargar_modelo()
df = cargar_datos()

features = ["model_year", "odometer", "cylinders", "is_4wd", "days_listed"]

# =========================
# Sidebar - Predicción
# =========================
st.sidebar.header("Datos del vehículo")

model_year = st.sidebar.slider("Año del modelo", 1990, 2025, 2018)

odometer = st.sidebar.number_input(
    "Odómetro / millas",
    min_value=0,
    max_value=500000,
    value=60000,
    step=5000
)

cylinders = st.sidebar.selectbox(
    "Cilindros",
    options=[3, 4, 5, 6, 8, 10, 12],
    index=3
)

is_4wd = st.sidebar.selectbox("¿Es 4x4?", ["No", "Sí"])

days_listed = st.sidebar.slider(
    "Días publicado",
    min_value=0,
    max_value=300,
    value=30
)

is_4wd_num = 1 if is_4wd == "Sí" else 0

nuevo_auto = pd.DataFrame([{
    "model_year": model_year,
    "odometer": odometer,
    "cylinders": cylinders,
    "is_4wd": is_4wd_num,
    "days_listed": days_listed
}])

nuevo_auto = nuevo_auto[features]

# =========================
# Predicción
# =========================
st.header("Predicción")

st.subheader("Datos ingresados")
st.dataframe(nuevo_auto, use_container_width=True)

if st.button("Predecir precio"):
    prediccion = modelo.predict(nuevo_auto)[0]
    prediccion = max(prediccion, 0)

    st.success(f"Precio estimado: ${prediccion:,.2f} USD")

# =========================
# Resultados del modelo
# =========================
st.header("Evaluación del modelo")

df_modelo = df[features + ["price"]].dropna()

X = df_modelo[features]
y = df_modelo["price"]

df_resultados = df_modelo.copy()
df_resultados["predicho"] = modelo.predict(X)
df_resultados["error"] = df_resultados["price"] - df_resultados["predicho"]
df_resultados["error_pct"] = df_resultados["error"] / df_resultados["price"]

st.subheader("Muestra de resultados")
st.dataframe(
    df_resultados[
        ["price", "predicho", "error", "error_pct"]
    ].head(10),
    use_container_width=True
)

# =========================
# Selector de gráfico
# =========================
st.header("Visualización")

tipo_grafico = st.radio(
    "Selecciona el gráfico:",
    ["Histograma de errores", "Boxplot de errores", "Dispersión odómetro vs precio"]
)

if tipo_grafico == "Histograma de errores":

    fig = px.histogram(
        df_resultados,
        x="error",
        nbins=50,
        title="Distribución del error: real - predicho"
    )

    fig.add_vline(
        x=0,
        line_dash="dash",
        annotation_text="Error = 0",
        annotation_position="top"
    )

    fig.update_layout(
        xaxis_title="Error",
        yaxis_title="Frecuencia"
    )

    st.plotly_chart(fig, use_container_width=True)

elif tipo_grafico == "Boxplot de errores":

    fig = px.box(
        df_resultados,
        y="error",
        points="outliers",
        title="Boxplot del error: real - predicho"
    )

    fig.add_hline(
        y=0,
        line_dash="dash",
        annotation_text="Error = 0",
        annotation_position="top left"
    )

    fig.update_layout(
        yaxis_title="Error"
    )

    st.plotly_chart(fig, use_container_width=True)

elif tipo_grafico == "Dispersión odómetro vs precio":

    fig = px.scatter(
        df_resultados,
        x="odometer",
        y="price",
        color="cylinders",
        hover_data=["model_year", "is_4wd", "days_listed", "predicho"],
        title="Odómetro vs precio"
    )

    fig.update_layout(
        xaxis_title="Odómetro / millas",
        yaxis_title="Precio real"
    )

    st.plotly_chart(fig, use_container_width=True)

# =========================
# Importancia de variables
# =========================
st.header("Importancia de variables")

try:
    if hasattr(modelo, "feature_importances_"):
        importancia_df = pd.DataFrame({
            "Variable": features,
            "Importancia": modelo.feature_importances_
        }).sort_values(by="Importancia", ascending=False)

        st.dataframe(importancia_df, use_container_width=True)

        fig_imp = px.bar(
            importancia_df,
            x="Variable",
            y="Importancia",
            title="Importancia de variables - Random Forest"
        )

        st.plotly_chart(fig_imp, use_container_width=True)

    else:
        st.warning("El modelo cargado no tiene importancia de variables.")

except Exception as e:
    st.error(f"Error al mostrar importancia: {e}")