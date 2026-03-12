"""
Aplicación Web de Modelado de Temperatura del Agua
====================================================
Versión Streamlit — ejecutable en el navegador y desplegable en la nube.

Librerías:
- streamlit : interfaz web interactiva
- pandas    : carga y limpieza de datos del Excel
- numpy     : operaciones numéricas
- matplotlib: gráficas
- scikit-learn: modelos de regresión
- reportlab : exportación del informe en PDF
"""

import io
from datetime import datetime

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st

from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (
    HRFlowable,
    Image,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)


# ─────────────────────────────────────────────────────────────────────────────
# CONFIGURACIÓN DE PÁGINA
# ─────────────────────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="Modelado de Temperatura del Agua",
    page_icon="🌡️",
    layout="wide",
)


# ─────────────────────────────────────────────────────────────────────────────
# FUNCIONES DE UTILIDAD
# ─────────────────────────────────────────────────────────────────────────────

def convertir_tiempo_a_segundos(valor):
    """
    Convierte un valor de tiempo a segundos.
    Acepta 'mm:ss' o un número (ya en segundos). Retorna NaN si es inválido.
    """
    if pd.isna(valor):
        return np.nan
    s = str(valor).strip()
    if ":" in s:
        partes = s.split(":")
        try:
            return int(partes[0]) * 60 + int(partes[1])
        except (ValueError, IndexError):
            return np.nan
    try:
        return float(s)
    except ValueError:
        return np.nan


def limpiar_datos(df, col_tiempo, col_temp):
    """
    Convierte el tiempo a segundos y elimina filas con NaN.
    Retorna arrays (X, y) listos para entrenar.
    """
    df = df.copy()
    df[col_tiempo] = df[col_tiempo].apply(convertir_tiempo_a_segundos)
    df = df[[col_tiempo, col_temp]].dropna()
    return df[col_tiempo].values.reshape(-1, 1), df[col_temp].values


def entrenar_modelo(X, y, algoritmo, grado=2):
    """
    Entrena el modelo según el algoritmo elegido.
    Retorna (modelo, ecuacion_str).
    """
    if algoritmo == "Regresión Lineal":
        modelo = LinearRegression()
        modelo.fit(X, y)
        ecuacion = f"T = {modelo.coef_[0]:.4f} × t  +  {modelo.intercept_:.4f}"

    elif algoritmo == "Regresión Polinómica":
        modelo = Pipeline([
            ("poly", PolynomialFeatures(degree=grado, include_bias=False)),
            ("reg", LinearRegression()),
        ])
        modelo.fit(X, y)
        coef = modelo.named_steps["reg"].coef_
        intercepto = modelo.named_steps["reg"].intercept_
        terminos = [f"{c:.4f}×t^{i+1}" for i, c in enumerate(coef)]
        ecuacion = f"T = {intercepto:.4f}  +  " + "  +  ".join(terminos)

    elif algoritmo == "KNN":
        k = min(5, len(X))
        modelo = KNeighborsRegressor(n_neighbors=k)
        modelo.fit(X, y)
        ecuacion = f"KNN con k={k} vecinos (no genera ecuación explícita)"

    return modelo, ecuacion


def crear_grafica(X, y, modelo, titulo):
    """
    Genera y retorna una figura matplotlib con los datos reales y la curva del modelo.
    """
    fig, ax = plt.subplots(figsize=(9, 4.5))

    ax.scatter(X, y, color="#2196F3", s=30, zorder=5, label="Datos reales")

    X_linea = np.linspace(X.min(), X.max(), 300).reshape(-1, 1)
    ax.plot(X_linea, modelo.predict(X_linea), color="#E53935", linewidth=2, label="Modelo")

    ax.set_title(titulo)
    ax.set_xlabel("Tiempo (segundos)")
    ax.set_ylabel("Temperatura (°C)")
    ax.legend()
    ax.grid(True, linestyle="--", alpha=0.4)
    fig.tight_layout()
    return fig


# ─────────────────────────────────────────────────────────────────────────────
# GENERACIÓN DEL PDF
# ─────────────────────────────────────────────────────────────────────────────

def generar_pdf(X, y, modelo, ecuacion, rmse, r2, algoritmo_str, nombre_columna, fig, predicciones):
    """
    Construye el informe PDF en memoria y retorna los bytes del archivo.
    Usa reportlab Platypus para el layout del documento.
    """
    buffer_pdf = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer_pdf, pagesize=A4,
        rightMargin=2 * cm, leftMargin=2 * cm,
        topMargin=2 * cm, bottomMargin=2 * cm,
    )

    estilos = getSampleStyleSheet()

    estilo_titulo = ParagraphStyle(
        "titulo", parent=estilos["Title"],
        fontSize=17, textColor=colors.HexColor("#1565C0"),
        alignment=TA_CENTER, spaceAfter=4,
    )
    estilo_subtitulo = ParagraphStyle(
        "subtitulo", parent=estilos["Normal"],
        fontSize=10, textColor=colors.HexColor("#455A64"),
        alignment=TA_CENTER, spaceAfter=3,
    )
    estilo_seccion = ParagraphStyle(
        "seccion", parent=estilos["Heading2"],
        fontSize=12, textColor=colors.HexColor("#1565C0"),
        spaceBefore=12, spaceAfter=5,
    )
    estilo_codigo = ParagraphStyle(
        "codigo", parent=estilos["Code"],
        fontSize=8, backColor=colors.HexColor("#F5F5F5"), borderPad=5,
    )
    estilo_pie = ParagraphStyle(
        "pie", parent=estilos["Normal"],
        fontSize=8, textColor=colors.HexColor("#90A4AE"), alignment=TA_CENTER,
    )

    nombres_llama = {
        "Llama_Baja": "Llama Baja",
        "Llama_Media": "Llama Media",
        "Llama_Alta": "Llama Alta",
    }
    nombre_llama = nombres_llama.get(nombre_columna, nombre_columna)
    fecha_hora = datetime.now().strftime("%d/%m/%Y  %H:%M:%S")

    contenido = []

    # Portada
    contenido.append(Paragraph("Informe de Modelado de Temperatura del Agua", estilo_titulo))
    contenido.append(Paragraph("Proyecto Universitario — Modelado de Datos Experimentales", estilo_subtitulo))
    contenido.append(Paragraph(f"Generado el: {fecha_hora}", estilo_subtitulo))
    contenido.append(HRFlowable(width="100%", thickness=1, color=colors.HexColor("#1565C0")))
    contenido.append(Spacer(1, 0.3 * cm))

    # Parámetros
    contenido.append(Paragraph("Parámetros del experimento", estilo_seccion))
    tabla_params = Table([
        ["Parámetro", "Valor"],
        ["Tipo de llama", nombre_llama],
        ["Algoritmo utilizado", algoritmo_str],
        ["Muestras utilizadas", str(len(X))],
        ["Rango de tiempo", f"{X.min():.0f} s  —  {X.max():.0f} s"],
        ["Rango de temperatura", f"{y.min():.2f} °C  —  {y.max():.2f} °C"],
    ], colWidths=[7 * cm, 9 * cm])
    tabla_params.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1565C0")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 9),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#E3F2FD")]),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#B0BEC5")),
        ("PADDING", (0, 0), (-1, -1), 5),
    ]))
    contenido.append(tabla_params)

    # Métricas
    contenido.append(Paragraph("Métricas del modelo", estilo_seccion))
    tabla_metricas = Table([
        ["Métrica", "Valor", "Interpretación"],
        ["RMSE (Error cuadrático medio)", f"{rmse:.4f} °C", "Menor es mejor. Error promedio en °C."],
        ["R² (Coeficiente de determinación)", f"{r2:.4f}", "Más cercano a 1.0 indica mejor ajuste."],
    ], colWidths=[6 * cm, 3.5 * cm, 7.5 * cm])
    tabla_metricas.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1565C0")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 9),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#E3F2FD")]),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#B0BEC5")),
        ("ALIGN", (1, 0), (1, -1), "CENTER"),
        ("PADDING", (0, 0), (-1, -1), 5),
    ]))
    contenido.append(tabla_metricas)

    # Ecuación
    contenido.append(Paragraph("Ecuación del modelo", estilo_seccion))
    contenido.append(Paragraph(ecuacion, estilo_codigo))
    contenido.append(Spacer(1, 0.2 * cm))

    # Gráfica — guardar la figura en un buffer PNG
    contenido.append(Paragraph("Gráfica: Temperatura vs Tiempo", estilo_seccion))
    buf_img = io.BytesIO()
    fig.savefig(buf_img, format="PNG", dpi=120, bbox_inches="tight")
    buf_img.seek(0)
    contenido.append(Image(buf_img, width=15 * cm, height=8.5 * cm))
    contenido.append(Spacer(1, 0.3 * cm))

    # Tabla de datos (máx 50 filas)
    contenido.append(Paragraph("Datos de entrenamiento", estilo_seccion))
    MAX = 50
    filas = [[str(i + 1), f"{float(X[i][0]):.1f}", f"{float(y[i]):.2f}"] for i in range(min(len(X), MAX))]
    tabla_datos = Table([["#", "Tiempo (s)", "Temperatura (°C)"]] + filas, colWidths=[2 * cm, 5 * cm, 5 * cm])
    tabla_datos.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1565C0")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 8),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#E3F2FD")]),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#B0BEC5")),
        ("ALIGN", (0, 0), (-1, -1), "CENTER"),
        ("PADDING", (0, 0), (-1, -1), 4),
    ]))
    contenido.append(tabla_datos)
    if len(X) > MAX:
        contenido.append(Spacer(1, 0.2 * cm))
        contenido.append(Paragraph(
            f"Nota: se muestran las primeras {MAX} filas de {len(X)} registros totales.",
            estilos["Normal"],
        ))

    # Predicciones
    if predicciones:
        contenido.append(Paragraph("Predicciones realizadas", estilo_seccion))
        filas_p = [[str(i + 1), f"{t:.1f}", f"{tp:.2f}"] for i, (t, tp) in enumerate(predicciones)]
        tabla_pred = Table(
            [["#", "Tiempo ingresado (s)", "Temperatura predicha (°C)"]] + filas_p,
            colWidths=[2 * cm, 6 * cm, 6 * cm],
        )
        tabla_pred.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1565C0")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("FONTSIZE", (0, 0), (-1, -1), 8),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#E3F2FD")]),
            ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#B0BEC5")),
            ("ALIGN", (0, 0), (-1, -1), "CENTER"),
            ("PADDING", (0, 0), (-1, -1), 4),
        ]))
        contenido.append(tabla_pred)

    # Pie
    contenido.append(Spacer(1, 0.6 * cm))
    contenido.append(HRFlowable(width="100%", thickness=0.5, color=colors.HexColor("#B0BEC5")))
    contenido.append(Paragraph(
        "Informe generado automáticamente — Aplicación de Modelado de Temperatura del Agua.",
        estilo_pie,
    ))

    doc.build(contenido)
    buffer_pdf.seek(0)
    return buffer_pdf.getvalue()


# ─────────────────────────────────────────────────────────────────────────────
# INTERFAZ STREAMLIT
# ─────────────────────────────────────────────────────────────────────────────

st.title("🌡️ Modelado de Temperatura del Agua")
st.caption("Proyecto universitario — Modelado de datos experimentales")
st.divider()

# ── Sidebar: controles ────────────────────────────────────────────────────────
with st.sidebar:
    st.header("⚙️ Configuración")

    # 1. Cargar archivo
    st.subheader("1. Archivo Excel")
    archivo = st.file_uploader(
        "Selecciona el archivo .xlsx",
        type=["xlsx", "xls"],
        help="El archivo debe tener columnas: Tiempo, Llama_Baja, Llama_Media, Llama_Alta",
    )

    # 2. Tipo de llama
    st.subheader("2. Tipo de llama")
    opciones_llama = {"Llama Baja": "Llama_Baja", "Llama Media": "Llama_Media", "Llama Alta": "Llama_Alta"}
    llama_label = st.radio("Selecciona el nivel de llama", list(opciones_llama.keys()))
    col_temp = opciones_llama[llama_label]

    # 3. Algoritmo
    st.subheader("3. Algoritmo")
    algoritmo = st.radio(
        "Selecciona el modelo",
        ["Regresión Lineal", "Regresión Polinómica", "KNN"],
    )

    # 4. Grado (solo para polinómica)
    grado = 2
    if algoritmo == "Regresión Polinómica":
        grado = st.slider("Grado del polinomio", min_value=2, max_value=10, value=2)

    # 5. Botón entrenar
    st.subheader("4. Entrenar")
    btn_entrenar = st.button("▶ Entrenar modelo", type="primary", use_container_width=True)


# ── Estado de sesión — guarda el modelo entre interacciones ───────────────────
if "modelo" not in st.session_state:
    st.session_state.modelo = None
    st.session_state.X = None
    st.session_state.y = None
    st.session_state.ecuacion = ""
    st.session_state.rmse = None
    st.session_state.r2 = None
    st.session_state.fig = None
    st.session_state.col_temp = ""
    st.session_state.algoritmo_str = ""
    st.session_state.predicciones = []


# ── Entrenamiento ─────────────────────────────────────────────────────────────
if btn_entrenar:
    if archivo is None:
        st.sidebar.error("Primero carga un archivo Excel.")
    else:
        try:
            df = pd.read_excel(archivo)
        except Exception as e:
            st.error(f"No se pudo leer el archivo: {e}")
            st.stop()

        if "Tiempo" not in df.columns:
            st.error("No se encontró la columna 'Tiempo' en el archivo.")
            st.stop()
        if col_temp not in df.columns:
            st.error(f"No se encontró la columna '{col_temp}' en el archivo.")
            st.stop()

        try:
            X, y = limpiar_datos(df, "Tiempo", col_temp)
        except Exception as e:
            st.error(f"Error al limpiar los datos: {e}")
            st.stop()

        if len(X) < 2:
            st.error("No hay suficientes datos válidos para entrenar.")
            st.stop()

        algoritmo_str = algoritmo
        if algoritmo == "Regresión Polinómica":
            algoritmo_str = f"Regresión Polinómica (grado {grado})"

        modelo, ecuacion = entrenar_modelo(X, y, algoritmo, grado)
        y_pred = modelo.predict(X)
        rmse = float(np.sqrt(mean_squared_error(y, y_pred)))
        r2 = float(r2_score(y, y_pred))
        fig = crear_grafica(X, y, modelo, f"Temperatura vs Tiempo — {llama_label}")

        # Guardar en sesión
        st.session_state.modelo = modelo
        st.session_state.X = X
        st.session_state.y = y
        st.session_state.ecuacion = ecuacion
        st.session_state.rmse = rmse
        st.session_state.r2 = r2
        st.session_state.fig = fig
        st.session_state.col_temp = col_temp
        st.session_state.algoritmo_str = algoritmo_str
        st.session_state.predicciones = []   # resetear predicciones
        st.sidebar.success("Modelo entrenado correctamente.")


# ── Contenido principal: resultados ───────────────────────────────────────────
if st.session_state.modelo is not None:
    col_izq, col_der = st.columns([1, 1.8])

    with col_izq:
        st.subheader("📊 Resultados")

        st.metric("RMSE", f"{st.session_state.rmse:.4f} °C",
                  help="Error cuadrático medio. Menor es mejor.")
        st.metric("R²", f"{st.session_state.r2:.4f}",
                  help="Coeficiente de determinación. Más cercano a 1.0 es mejor.")

        st.markdown("**Ecuación del modelo:**")
        st.code(st.session_state.ecuacion, language=None)

        st.divider()

        # Predicción
        st.subheader("🔮 Predicción")
        tiempo_pred = st.number_input(
            "Ingresa un tiempo en segundos:",
            min_value=0.0, step=1.0, format="%.1f",
        )
        if st.button("Predecir temperatura", use_container_width=True):
            X_nuevo = np.array([[tiempo_pred]])
            temp_pred = float(st.session_state.modelo.predict(X_nuevo)[0])
            st.success(f"A t = {tiempo_pred:.1f} s  →  **{temp_pred:.2f} °C**")
            st.session_state.predicciones.append((tiempo_pred, temp_pred))

        # Historial de predicciones
        if st.session_state.predicciones:
            st.markdown("**Predicciones de esta sesión:**")
            df_preds = pd.DataFrame(
                st.session_state.predicciones,
                columns=["Tiempo (s)", "Temperatura predicha (°C)"],
            )
            st.dataframe(df_preds, use_container_width=True, hide_index=True)

        st.divider()

        # Exportar PDF
        st.subheader("📄 Exportar informe")
        pdf_bytes = generar_pdf(
            st.session_state.X,
            st.session_state.y,
            st.session_state.modelo,
            st.session_state.ecuacion,
            st.session_state.rmse,
            st.session_state.r2,
            st.session_state.algoritmo_str,
            st.session_state.col_temp,
            st.session_state.fig,
            st.session_state.predicciones,
        )
        st.download_button(
            label="⬇️ Descargar informe PDF",
            data=pdf_bytes,
            file_name="informe_temperatura.pdf",
            mime="application/pdf",
            use_container_width=True,
        )

    with col_der:
        st.subheader("📈 Gráfica del modelo")
        st.pyplot(st.session_state.fig, use_container_width=True)

        # Vista previa de los datos cargados
        with st.expander("Ver datos de entrenamiento"):
            df_vista = pd.DataFrame({
                "Tiempo (s)": st.session_state.X.flatten(),
                "Temperatura (°C)": st.session_state.y,
            })
            st.dataframe(df_vista, use_container_width=True, hide_index=True)

else:
    # Estado inicial — instrucciones
    st.info(
        "**Cómo usar esta aplicación:**\n\n"
        "1. Carga tu archivo Excel desde el panel izquierdo.\n"
        "2. Elige el tipo de llama y el algoritmo de modelado.\n"
        "3. Haz clic en **▶ Entrenar modelo**.\n"
        "4. Explora los resultados, haz predicciones y descarga el informe PDF.",
        icon="ℹ️",
    )

    st.markdown("""
    **Formato esperado del archivo Excel:**

    | Tiempo | Llama_Baja | Llama_Media | Llama_Alta |
    |--------|-----------|-------------|-----------|
    | 0      | 20.0      | 20.0        | 20.0      |
    | 10     | 21.5      | 22.0        | 23.5      |
    | 20     | 22.8      |             | 27.1      |
    | ...    | ...       | ...         | ...       |

    > Las celdas vacías son aceptadas — la aplicación las maneja automáticamente.
    """)
