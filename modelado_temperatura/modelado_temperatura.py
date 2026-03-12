"""
Aplicación de Modelado de Temperatura del Agua
================================================
Modela la temperatura del agua calentándose en una estufa en función del tiempo.

Librerías utilizadas:
- pandas: carga y limpieza de datos del Excel
- numpy: operaciones numéricas y creación de arrays
- matplotlib: generación de gráficas
- scikit-learn: modelos de regresión (lineal, polinómica, KNN)
- reportlab: generación del informe en PDF
- tkinter: interfaz gráfica de usuario

Autor: Proyecto Universitario de Modelado de Datos Experimentales
"""

import io
import os
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from datetime import datetime

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.neighbors import KNeighborsRegressor
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.pipeline import Pipeline

from reportlab.lib.pagesizes import A4
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import cm
from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer, Table,
                                TableStyle, Image, HRFlowable)
from reportlab.lib.enums import TA_CENTER, TA_LEFT

# ─────────────────────────────────────────────────────────────────────────────
# FUNCIONES DE UTILIDAD
# ─────────────────────────────────────────────────────────────────────────────


def convertir_tiempo_a_segundos(valor):
    """
    Convierte un valor de tiempo al formato de segundos.
    Acepta:
      - Cadenas en formato "mm:ss" (ej. "1:30" → 90)
      - Números enteros o flotantes (ya en segundos)
      - Si el valor es NaN o nulo, retorna NaN
    """
    if pd.isna(valor):
        return np.nan
    valor_str = str(valor).strip()
    if ":" in valor_str:
        partes = valor_str.split(":")
        try:
            minutos = int(partes[0])
            segundos = int(partes[1])
            return minutos * 60 + segundos
        except (ValueError, IndexError):
            return np.nan
    try:
        return float(valor_str)
    except ValueError:
        return np.nan


def limpiar_datos(df, columna_tiempo, columna_temp):
    """
    Limpia el DataFrame:
      - Convierte la columna de tiempo a segundos
      - Elimina filas con valores NaN en tiempo o temperatura
      - Retorna arrays numpy de X (tiempo) e y (temperatura) listos para entrenar
    """
    df = df.copy()
    df[columna_tiempo] = df[columna_tiempo].apply(convertir_tiempo_a_segundos)
    df_limpio = df[[columna_tiempo, columna_temp]].copy()
    df_limpio.dropna(inplace=True)

    X = df_limpio[columna_tiempo].values.reshape(-1, 1)
    y = df_limpio[columna_temp].values

    return X, y


# ─────────────────────────────────────────────────────────────────────────────
# CLASE PRINCIPAL DE LA APLICACIÓN
# ─────────────────────────────────────────────────────────────────────────────


class AplicacionModelado:
    """
    Clase principal que encapsula toda la lógica de la interfaz gráfica
    y el entrenamiento de modelos de regresión.
    """

    def __init__(self, raiz):
        self.raiz = raiz
        self.raiz.title("Modelado de Temperatura del Agua")
        self.raiz.resizable(True, True)

        # Variables de estado de la interfaz
        self.ruta_archivo = tk.StringVar()
        self.tipo_llama = tk.StringVar(value="Llama_Baja")
        self.algoritmo = tk.StringVar(value="Lineal")
        self.grado_polinomio = tk.IntVar(value=2)
        self.tiempo_prediccion = tk.StringVar()

        # Datos del modelo (None hasta que se entrene)
        self.modelo = None
        self.X_datos = None
        self.y_datos = None
        self.ecuacion = ""
        self.rmse = None
        self.r2 = None
        self.nombre_columna = ""
        self.predicciones_realizadas = []  # lista de (tiempo, temp_predicha)

        self.canvas_grafica = None

        self._construir_interfaz()

    # ─────────────────────────────────────────────────────────────────────
    # CONSTRUCCIÓN DE LA INTERFAZ
    # ─────────────────────────────────────────────────────────────────────

    def _construir_interfaz(self):
        """Construye todos los widgets de la interfaz gráfica."""

        panel_controles = ttk.Frame(self.raiz, padding=10)
        panel_controles.grid(row=0, column=0, sticky="nsew")

        panel_grafica = ttk.Frame(self.raiz, padding=10)
        panel_grafica.grid(row=0, column=1, sticky="nsew")

        self.raiz.columnconfigure(1, weight=1)
        self.raiz.rowconfigure(0, weight=1)

        # ── 1. Cargar archivo ─────────────────────────────────────────────
        ttk.Label(panel_controles,
                  text="1. Archivo Excel",
                  font=("Arial", 11, "bold")).pack(anchor="w", pady=(0, 4))

        frame_archivo = ttk.Frame(panel_controles)
        frame_archivo.pack(fill="x", pady=(0, 12))

        ttk.Entry(frame_archivo,
                  textvariable=self.ruta_archivo,
                  width=30,
                  state="readonly").pack(side="left", fill="x", expand=True)
        ttk.Button(frame_archivo,
                   text="Examinar…",
                   command=self._seleccionar_archivo).pack(side="left",
                                                           padx=(6, 0))

        # ── 2. Tipo de llama ──────────────────────────────────────────────
        ttk.Label(panel_controles,
                  text="2. Tipo de llama",
                  font=("Arial", 11, "bold")).pack(anchor="w", pady=(0, 4))

        for texto, valor in [("Llama Baja", "Llama_Baja"),
                             ("Llama Media", "Llama_Media"),
                             ("Llama Alta", "Llama_Alta")]:
            ttk.Radiobutton(panel_controles,
                            text=texto,
                            variable=self.tipo_llama,
                            value=valor).pack(anchor="w")

        ttk.Separator(panel_controles, orient="horizontal").pack(fill="x",
                                                                 pady=10)

        # ── 3. Algoritmo ──────────────────────────────────────────────────
        ttk.Label(panel_controles,
                  text="3. Algoritmo de modelado",
                  font=("Arial", 11, "bold")).pack(anchor="w", pady=(0, 4))

        for texto, valor in [("Regresión Lineal", "Lineal"),
                             ("Regresión Polinómica", "Polinomica"),
                             ("KNN", "KNN")]:
            ttk.Radiobutton(panel_controles,
                            text=texto,
                            variable=self.algoritmo,
                            value=valor,
                            command=self._toggle_grado).pack(anchor="w")

        # ── 4. Grado del polinomio ────────────────────────────────────────
        self.frame_grado = ttk.Frame(panel_controles)
        self.frame_grado.pack(anchor="w", pady=(6, 0))
        ttk.Label(self.frame_grado,
                  text="  Grado del polinomio:").pack(side="left")
        ttk.Spinbox(self.frame_grado,
                    from_=2,
                    to=10,
                    textvariable=self.grado_polinomio,
                    width=5).pack(side="left", padx=6)
        self.frame_grado.pack_forget()

        ttk.Separator(panel_controles, orient="horizontal").pack(fill="x",
                                                                 pady=10)

        # ── 5. Entrenar ───────────────────────────────────────────────────
        ttk.Label(panel_controles,
                  text="4. Entrenamiento",
                  font=("Arial", 11, "bold")).pack(anchor="w", pady=(0, 4))
        ttk.Button(panel_controles,
                   text="Entrenar Modelo",
                   command=self._entrenar_modelo).pack(fill="x", pady=(0, 4))

        ttk.Separator(panel_controles, orient="horizontal").pack(fill="x",
                                                                 pady=10)

        # ── 6. Resultados ─────────────────────────────────────────────────
        ttk.Label(panel_controles,
                  text="5. Resultados",
                  font=("Arial", 11, "bold")).pack(anchor="w", pady=(0, 4))

        self.texto_resultados = tk.Text(panel_controles,
                                        height=7,
                                        width=38,
                                        state="disabled",
                                        font=("Courier", 9),
                                        bg="#f4f4f4",
                                        relief="flat")
        self.texto_resultados.pack(fill="x", pady=(0, 8))

        ttk.Separator(panel_controles, orient="horizontal").pack(fill="x",
                                                                 pady=10)

        # ── 7. Predicción ─────────────────────────────────────────────────
        ttk.Label(panel_controles,
                  text="6. Predicción",
                  font=("Arial", 11, "bold")).pack(anchor="w", pady=(0, 4))

        frame_pred = ttk.Frame(panel_controles)
        frame_pred.pack(fill="x")
        ttk.Label(frame_pred, text="Tiempo (segundos):").pack(side="left")
        ttk.Entry(frame_pred, textvariable=self.tiempo_prediccion,
                  width=10).pack(side="left", padx=6)
        ttk.Button(frame_pred, text="Predecir",
                   command=self._predecir).pack(side="left")

        self.etiqueta_prediccion = ttk.Label(panel_controles,
                                             text="",
                                             font=("Arial", 10, "bold"),
                                             foreground="#1a6e1a")
        self.etiqueta_prediccion.pack(anchor="w", pady=(6, 0))

        ttk.Separator(panel_controles, orient="horizontal").pack(fill="x",
                                                                 pady=10)

        # ── 8. Exportar PDF ───────────────────────────────────────────────
        ttk.Label(panel_controles,
                  text="7. Exportar informe",
                  font=("Arial", 11, "bold")).pack(anchor="w", pady=(0, 4))
        ttk.Button(panel_controles,
                   text="Exportar informe PDF",
                   command=self._exportar_pdf).pack(fill="x")

        # ── Área de gráfica ───────────────────────────────────────────────
        ttk.Label(panel_grafica,
                  text="Gráfica del modelo",
                  font=("Arial", 11, "bold")).pack(anchor="w")

        self.figura = plt.Figure(figsize=(6, 4), dpi=100)
        self.ax = self.figura.add_subplot(111)
        self.ax.set_title("Entrena el modelo para ver la gráfica")
        self.ax.set_xlabel("Tiempo (segundos)")
        self.ax.set_ylabel("Temperatura (°C)")

        self.canvas_grafica = FigureCanvasTkAgg(self.figura,
                                                master=panel_grafica)
        self.canvas_grafica.get_tk_widget().pack(fill="both", expand=True)

    # ─────────────────────────────────────────────────────────────────────
    # CALLBACKS
    # ─────────────────────────────────────────────────────────────────────

    def _toggle_grado(self):
        """Muestra u oculta el selector de grado según el algoritmo elegido."""
        if self.algoritmo.get() == "Polinomica":
            self.frame_grado.pack(anchor="w", pady=(6, 0))
        else:
            self.frame_grado.pack_forget()

    def _seleccionar_archivo(self):
        """Abre un cuadro de diálogo para seleccionar el archivo Excel."""
        ruta = filedialog.askopenfilename(title="Seleccionar archivo Excel",
                                          filetypes=[("Archivos Excel",
                                                      "*.xlsx *.xls")])
        if ruta:
            self.ruta_archivo.set(ruta)

    def _entrenar_modelo(self):
        """
        Lee el Excel, limpia los datos y entrena el modelo elegido.
        Calcula RMSE y R², muestra la ecuación y la gráfica.
        """
        ruta = self.ruta_archivo.get()
        if not ruta:
            messagebox.showerror(
                "Error", "Por favor, selecciona un archivo Excel primero.")
            return

        try:
            df = pd.read_excel(ruta)
        except Exception as e:
            messagebox.showerror("Error al leer el archivo", str(e))
            return

        col_tiempo = "Tiempo"
        col_temp = self.tipo_llama.get()

        if col_tiempo not in df.columns:
            messagebox.showerror("Columna no encontrada",
                                 f"No se encontró la columna '{col_tiempo}'.")
            return
        if col_temp not in df.columns:
            messagebox.showerror("Columna no encontrada",
                                 f"No se encontró la columna '{col_temp}'.")
            return

        try:
            X, y = limpiar_datos(df, col_tiempo, col_temp)
        except Exception as e:
            messagebox.showerror("Error al limpiar datos", str(e))
            return

        if len(X) < 2:
            messagebox.showerror(
                "Datos insuficientes",
                "No hay suficientes datos válidos para entrenar el modelo.")
            return

        algoritmo = self.algoritmo.get()

        # ── Entrenar ──────────────────────────────────────────────────────
        if algoritmo == "Lineal":
            modelo = LinearRegression()
            modelo.fit(X, y)
            ecuacion = f"T = {modelo.coef_[0]:.4f} × t  +  {modelo.intercept_:.4f}"

        elif algoritmo == "Polinomica":
            grado = self.grado_polinomio.get()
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

        # ── Métricas ──────────────────────────────────────────────────────
        y_pred = modelo.predict(X)
        rmse = np.sqrt(mean_squared_error(y, y_pred))
        r2 = r2_score(y, y_pred)

        # Guardar estado para exportar PDF
        self.modelo = modelo
        self.X_datos = X
        self.y_datos = y
        self.ecuacion = ecuacion
        self.rmse = rmse
        self.r2 = r2
        self.nombre_columna = col_temp
        self.predicciones_realizadas = [
        ]  # resetear predicciones al re-entrenar

        # ── Cuadro de resultados ──────────────────────────────────────────
        self.texto_resultados.config(state="normal")
        self.texto_resultados.delete("1.0", tk.END)
        self.texto_resultados.insert(tk.END, f"Algoritmo : {algoritmo}\n")
        self.texto_resultados.insert(tk.END, f"Columna   : {col_temp}\n")
        self.texto_resultados.insert(tk.END, f"Muestras  : {len(X)}\n")
        self.texto_resultados.insert(tk.END, f"RMSE      : {rmse:.4f} °C\n")
        self.texto_resultados.insert(tk.END, f"R²        : {r2:.4f}\n\n")
        self.texto_resultados.insert(tk.END, f"Ecuación:\n{ecuacion}")
        self.texto_resultados.config(state="disabled")

        self.etiqueta_prediccion.config(text="")
        self._dibujar_grafica(col_temp)

    def _dibujar_grafica(self, nombre_columna):
        """Dibuja datos reales y la curva del modelo en el panel de gráfica."""
        self.ax.clear()

        self.ax.scatter(self.X_datos,
                        self.y_datos,
                        color="#2196F3",
                        label="Datos reales",
                        zorder=5,
                        s=30)

        X_linea = np.linspace(self.X_datos.min(), self.X_datos.max(),
                              300).reshape(-1, 1)
        y_linea = self.modelo.predict(X_linea)

        self.ax.plot(X_linea,
                     y_linea,
                     color="#E53935",
                     linewidth=2,
                     label="Modelo")

        self.ax.set_title(f"Temperatura vs Tiempo — {nombre_columna}")
        self.ax.set_xlabel("Tiempo (segundos)")
        self.ax.set_ylabel("Temperatura (°C)")
        self.ax.legend()
        self.ax.grid(True, linestyle="--", alpha=0.5)

        self.figura.tight_layout()
        self.canvas_grafica.draw()

    def _predecir(self):
        """
        Predice la temperatura para el tiempo ingresado.
        Guarda el resultado para incluirlo en el informe PDF.
        """
        if self.modelo is None:
            messagebox.showwarning(
                "Modelo no entrenado",
                "Primero debes entrenar el modelo antes de hacer predicciones."
            )
            return

        entrada = self.tiempo_prediccion.get().strip()
        if not entrada:
            messagebox.showwarning("Entrada vacía",
                                   "Escribe un tiempo en segundos.")
            return

        try:
            tiempo = float(entrada)
        except ValueError:
            messagebox.showerror("Valor inválido",
                                 "El tiempo debe ser un número en segundos.")
            return

        X_nuevo = np.array([[tiempo]])
        temp_predicha = self.modelo.predict(X_nuevo)[0]

        self.etiqueta_prediccion.config(
            text=
            f"Temperatura predicha a t={tiempo:.1f}s:  {temp_predicha:.2f} °C")

        # Guardar para el informe
        self.predicciones_realizadas.append((tiempo, temp_predicha))

        # Marcar en la gráfica
        self.ax.scatter([tiempo], [temp_predicha],
                        color="#FF9800",
                        s=100,
                        zorder=10,
                        marker="*",
                        label=f"Pred. {temp_predicha:.2f}°C")
        self.ax.legend()
        self.canvas_grafica.draw()

    # ─────────────────────────────────────────────────────────────────────
    # EXPORTAR INFORME PDF
    # ─────────────────────────────────────────────────────────────────────

    def _exportar_pdf(self):
        """
        Genera un informe en PDF con:
          - Portada con título, fecha y parámetros del experimento
          - Tabla de métricas (algoritmo, muestras, RMSE, R²)
          - Ecuación del modelo
          - Gráfica embebida como imagen
          - Tabla con los datos usados para el entrenamiento
          - Tabla con las predicciones realizadas (si las hay)
        Usa reportlab para construir el documento.
        """
        if self.modelo is None:
            messagebox.showwarning(
                "Sin modelo",
                "Entrena un modelo antes de exportar el informe.")
            return

        # Pedir al usuario dónde guardar el PDF
        ruta_pdf = filedialog.asksaveasfilename(
            title="Guardar informe PDF",
            defaultextension=".pdf",
            filetypes=[("PDF", "*.pdf")],
            initialfile="informe_temperatura.pdf")
        if not ruta_pdf:
            return

        try:
            self._generar_pdf(ruta_pdf)
            messagebox.showinfo("PDF generado",
                                f"Informe guardado en:\n{ruta_pdf}")
        except Exception as e:
            messagebox.showerror("Error al generar PDF", str(e))

    def _generar_pdf(self, ruta_pdf):
        """
        Construye el documento PDF usando reportlab Platypus.
        Platypus es el motor de flujo de texto y objetos de reportlab.
        """
        doc = SimpleDocTemplate(ruta_pdf,
                                pagesize=A4,
                                rightMargin=2 * cm,
                                leftMargin=2 * cm,
                                topMargin=2 * cm,
                                bottomMargin=2 * cm)

        estilos = getSampleStyleSheet()

        # ── Estilos personalizados ────────────────────────────────────────
        estilo_titulo = ParagraphStyle("titulo",
                                       parent=estilos["Title"],
                                       fontSize=18,
                                       textColor=colors.HexColor("#1565C0"),
                                       alignment=TA_CENTER,
                                       spaceAfter=6)
        estilo_subtitulo = ParagraphStyle("subtitulo",
                                          parent=estilos["Normal"],
                                          fontSize=11,
                                          textColor=colors.HexColor("#455A64"),
                                          alignment=TA_CENTER,
                                          spaceAfter=4)
        estilo_seccion = ParagraphStyle("seccion",
                                        parent=estilos["Heading2"],
                                        fontSize=13,
                                        textColor=colors.HexColor("#1565C0"),
                                        spaceBefore=14,
                                        spaceAfter=6)
        estilo_normal = estilos["Normal"]
        estilo_codigo = ParagraphStyle("codigo",
                                       parent=estilos["Code"],
                                       fontSize=9,
                                       backColor=colors.HexColor("#F5F5F5"),
                                       borderPad=6)

        # ── Nombre legible del tipo de llama ──────────────────────────────
        nombres_llama = {
            "Llama_Baja": "Llama Baja",
            "Llama_Media": "Llama Media",
            "Llama_Alta": "Llama Alta",
        }
        nombre_llama = nombres_llama.get(self.nombre_columna,
                                         self.nombre_columna)

        # ── Nombre legible del algoritmo ──────────────────────────────────
        algoritmo_str = self.algoritmo.get()
        if algoritmo_str == "Polinomica":
            algoritmo_str = f"Regresión Polinómica (grado {self.grado_polinomio.get()})"
        elif algoritmo_str == "Lineal":
            algoritmo_str = "Regresión Lineal"

        fecha_hora = datetime.now().strftime("%d/%m/%Y  %H:%M:%S")

        # ── Construir contenido ───────────────────────────────────────────
        contenido = []

        # Portada
        contenido.append(
            Paragraph("Informe de Modelado de Temperatura del Agua",
                      estilo_titulo))
        contenido.append(
            Paragraph(
                "Proyecto Universitario — Modelado de Datos Experimentales",
                estilo_subtitulo))
        contenido.append(
            Paragraph(f"Generado el: {fecha_hora}", estilo_subtitulo))
        contenido.append(
            HRFlowable(width="100%",
                       thickness=1,
                       color=colors.HexColor("#1565C0")))
        contenido.append(Spacer(1, 0.4 * cm))

        # ── Sección: Parámetros del experimento ───────────────────────────
        contenido.append(
            Paragraph("Parámetros del experimento", estilo_seccion))

        datos_parametros = [
            ["Parámetro", "Valor"],
            ["Tipo de llama", nombre_llama],
            ["Algoritmo utilizado", algoritmo_str],
            ["Muestras utilizadas",
             str(len(self.X_datos))],
            [
                "Rango de tiempo",
                f"{self.X_datos.min():.0f} s  —  {self.X_datos.max():.0f} s"
            ],
            [
                "Rango de temperatura",
                f"{self.y_datos.min():.2f} °C  —  {self.y_datos.max():.2f} °C"
            ],
        ]

        tabla_params = Table(datos_parametros, colWidths=[7 * cm, 9 * cm])
        tabla_params.setStyle(
            TableStyle([
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1565C0")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 10),
                ("BACKGROUND", (0, 1), (-1, -1), colors.HexColor("#F5F5F5")),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1),
                 [colors.white, colors.HexColor("#E3F2FD")]),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#B0BEC5")),
                ("ALIGN", (0, 0), (-1, -1), "LEFT"),
                ("PADDING", (0, 0), (-1, -1), 6),
            ]))
        contenido.append(tabla_params)

        # ── Sección: Métricas del modelo ──────────────────────────────────
        contenido.append(Paragraph("Métricas del modelo", estilo_seccion))

        datos_metricas = [
            ["Métrica", "Valor", "Interpretación"],
            [
                "RMSE (Error cuadrático medio)", f"{self.rmse:.4f} °C",
                "Menor es mejor. Error promedio en °C."
            ],
            [
                "R² (Coeficiente de determinación)", f"{self.r2:.4f}",
                "Más cercano a 1.0 indica mejor ajuste."
            ],
        ]

        tabla_metricas = Table(datos_metricas,
                               colWidths=[6 * cm, 3.5 * cm, 7.5 * cm])
        tabla_metricas.setStyle(
            TableStyle([
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1565C0")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 9),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1),
                 [colors.white, colors.HexColor("#E3F2FD")]),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#B0BEC5")),
                ("ALIGN", (1, 0), (1, -1), "CENTER"),
                ("PADDING", (0, 0), (-1, -1), 6),
            ]))
        contenido.append(tabla_metricas)

        # ── Sección: Ecuación del modelo ──────────────────────────────────
        contenido.append(Paragraph("Ecuación del modelo", estilo_seccion))
        contenido.append(Paragraph(self.ecuacion, estilo_codigo))
        contenido.append(Spacer(1, 0.3 * cm))

        # ── Sección: Gráfica ──────────────────────────────────────────────
        contenido.append(
            Paragraph("Gráfica: Temperatura vs Tiempo", estilo_seccion))

        # Guardar la figura actual como imagen PNG en memoria (buffer)
        buffer_imagen = io.BytesIO()
        self.figura.savefig(buffer_imagen,
                            format="PNG",
                            dpi=120,
                            bbox_inches="tight")
        buffer_imagen.seek(0)

        img = Image(buffer_imagen, width=15 * cm, height=9 * cm)
        contenido.append(img)
        contenido.append(Spacer(1, 0.4 * cm))

        # ── Sección: Tabla de datos ───────────────────────────────────────
        contenido.append(
            Paragraph("Datos utilizados para el entrenamiento",
                      estilo_seccion))

        encabezado_datos = [["#", "Tiempo (s)", "Temperatura (°C)"]]
        filas_datos = [[
            str(i + 1), f"{float(self.X_datos[i][0]):.1f}",
            f"{float(self.y_datos[i]):.2f}"
        ] for i in range(len(self.X_datos))]

        # Mostrar máximo 50 filas para no hacer el PDF demasiado largo
        MAX_FILAS = 50
        if len(filas_datos) > MAX_FILAS:
            filas_datos = filas_datos[:MAX_FILAS]
            nota_recorte = True
        else:
            nota_recorte = False

        tabla_datos = Table(encabezado_datos + filas_datos,
                            colWidths=[2 * cm, 5 * cm, 5 * cm])
        tabla_datos.setStyle(
            TableStyle([
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1565C0")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 9),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1),
                 [colors.white, colors.HexColor("#E3F2FD")]),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#B0BEC5")),
                ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                ("PADDING", (0, 0), (-1, -1), 5),
            ]))
        contenido.append(tabla_datos)

        if nota_recorte:
            contenido.append(Spacer(1, 0.2 * cm))
            contenido.append(
                Paragraph(
                    f"Nota: se muestran las primeras {MAX_FILAS} filas de {len(self.X_datos)} registros totales.",
                    estilo_normal))

        # ── Sección: Predicciones realizadas ─────────────────────────────
        if self.predicciones_realizadas:
            contenido.append(
                Paragraph("Predicciones realizadas", estilo_seccion))

            encabezado_pred = [[
                "#", "Tiempo ingresado (s)", "Temperatura predicha (°C)"
            ]]
            filas_pred = [[
                str(i + 1), f"{t:.1f}", f"{tp:.2f}"
            ] for i, (t, tp) in enumerate(self.predicciones_realizadas)]

            tabla_pred = Table(encabezado_pred + filas_pred,
                               colWidths=[2 * cm, 6 * cm, 6 * cm])
            tabla_pred.setStyle(
                TableStyle([
                    ("BACKGROUND", (0, 0), (-1, 0),
                     colors.HexColor("#1565C0")),
                    ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                    ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                    ("FONTSIZE", (0, 0), (-1, -1), 9),
                    ("ROWBACKGROUNDS", (0, 1), (-1, -1),
                     [colors.white, colors.HexColor("#E3F2FD")]),
                    ("GRID", (0, 0), (-1, -1), 0.5,
                     colors.HexColor("#B0BEC5")),
                    ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                    ("PADDING", (0, 0), (-1, -1), 5),
                ]))
            contenido.append(tabla_pred)

        # ── Pie de página ─────────────────────────────────────────────────
        contenido.append(Spacer(1, 0.8 * cm))
        contenido.append(
            HRFlowable(width="100%",
                       thickness=0.5,
                       color=colors.HexColor("#B0BEC5")))
        contenido.append(
            Paragraph(
                "Informe generado automáticamente por la Aplicación de Modelado de Temperatura del Agua.",
                ParagraphStyle("pie",
                               parent=estilos["Normal"],
                               fontSize=8,
                               textColor=colors.HexColor("#90A4AE"),
                               alignment=TA_CENTER)))

        # ── Construir el PDF ──────────────────────────────────────────────
        doc.build(contenido)


# ─────────────────────────────────────────────────────────────────────────────
# PUNTO DE ENTRADA
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    raiz = tk.Tk()
    app = AplicacionModelado(raiz)
    raiz.mainloop()
