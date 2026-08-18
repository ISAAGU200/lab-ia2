"""
=============================================================================
GENERADOR DE DATASET SIMULADO
Dataset: "Data for: An IoT-Based Multi-Sensor Monitoring System with LoRaWAN
          for Landslide Early Detection in Risk-Prone Areas"
DOI: 10.17632/9w43sg73bt.1

Este script genera un dataset sintético con la misma estructura del dataset
original de Mendeley, para uso académico en el taller de SVM.
Las relaciones físicas entre variables se mantienen consistentes con el
comportamiento real de un talud monitorizado con nodos ESP32 fijos.
=============================================================================
"""

import numpy as np
import pandas as pd

# Semilla para reproducibilidad
np.random.seed(42)

N = 1500  # número de muestras (aprox. datos horarios de ~62 días)

# --- Variables temporales ---
timestamps = pd.date_range(start="2024-01-01", periods=N, freq="1h")

# --- Temperatura ambiental (°C) ---
# Ciclo diurno + variación estacional leve
hora = np.arange(N) % 24
temperatura = (
    22
    + 6 * np.sin(2 * np.pi * hora / 24 - np.pi / 2)
    + np.random.normal(0, 0.8, N)
)

# --- Humedad ambiental (%) ---
# Inversamente correlacionada con temperatura, más alta en la noche/mañana
humedad_amb = (
    65
    - 0.8 * (temperatura - 22)
    + np.random.normal(0, 3, N)
)
humedad_amb = np.clip(humedad_amb, 30, 99)

# --- Lluvia simulada ---
# Eventos de lluvia aleatorios (Bernoulli + intensidad)
lluvia_eventos = np.random.binomial(1, 0.15, N)
lluvia_intensidad = np.random.exponential(3, N) * lluvia_eventos
lluvia_mm = np.clip(lluvia_intensidad, 0, 50)

# --- Efecto acumulativo de la lluvia en el suelo ---
# Ventana de 12 horas para lluvia acumulada
lluvia_acum = pd.Series(lluvia_mm).rolling(window=12, min_periods=1).sum().values

# --- Humedad del suelo a 20 cm (%) ---
# Respuesta rápida a lluvia + ciclo diurno
humedad_20 = (
    38
    + 0.35 * lluvia_acum
    + 0.05 * humedad_amb
    - 2 * np.sin(2 * np.pi * hora / 24)
    + np.random.normal(0, 1.2, N)
)
humedad_20 = np.clip(humedad_20, 20, 85)

# --- Humedad del suelo a 40 cm (%) ---
# Respuesta más lenta y amortiguada, retrasada respecto a 20 cm
lluvia_acum_lenta = pd.Series(lluvia_mm).rolling(window=24, min_periods=1).sum().values
humedad_40 = (
    32
    + 0.6 * humedad_20
    + 0.2 * lluvia_acum_lenta
    + np.random.normal(0, 1.0, N)
)
humedad_40 = np.clip(humedad_40, 20, 90)

# --- Humedad del suelo a 60 cm (%) [TARGET de regresión] ---
# Respuesta muy lenta, fuertemente correlacionada con 20 y 40 cm
# Representa saturación profunda → variable crítica para deslizamientos
lluvia_acum_muy_lenta = pd.Series(lluvia_mm).rolling(window=48, min_periods=1).sum().values
humedad_60 = (
    28
    + 0.45 * humedad_40
    + 0.30 * humedad_20
    + 0.15 * lluvia_acum_muy_lenta
    + np.random.normal(0, 0.9, N)
)
humedad_60 = np.clip(humedad_60, 20, 95)

# --- Vibraciones (mg = mili-g) ---
# Normalmente bajo ruido; picos durante lluvia intensa o movimiento
vibracion_base = np.abs(np.random.normal(0.5, 0.3, N))
vibracion_evento = (lluvia_mm > 8) * np.random.exponential(2.0, N)
vibracion = vibracion_base + vibracion_evento
vibracion = np.clip(vibracion, 0, 15)

# --- Inclinación (grados) ---
# Pequeñas variaciones; aumenta cuando hay saturación alta + vibraciones
inclinacion = (
    1.5
    + 0.008 * humedad_60
    + 0.05 * vibracion
    + np.random.normal(0, 0.3, N)
)
inclinacion = np.clip(inclinacion, 0, 8)

# ============================================================
# ETIQUETA DE CLASIFICACIÓN (niveles de alerta del talud)
# Justificación física:
#   BAJA   → condiciones normales, sin riesgo
#   MEDIA  → humedad profunda moderada-alta o inclinación notable
#   ALTA   → saturación crítica + inclinación significativa + vibraciones
#
# Índice compuesto de riesgo:
#   I_riesgo = 0.4*(h60/95) + 0.3*(incl/8) + 0.2*(vibr/15) + 0.1*(h20/85)
# ============================================================
indice_riesgo = (
    0.40 * (humedad_60 / 95)
    + 0.30 * (inclinacion / 8)
    + 0.20 * (vibracion / 15)
    + 0.10 * (humedad_20 / 85)
)

# Umbrales calibrados para balance de clases (aprox. 50%/30%/20%)
# Se usan percentiles del indice para garantizar clases balanceadas
p1 = np.percentile(indice_riesgo, 50)  # 50% BAJA
p2 = np.percentile(indice_riesgo, 80)  # 30% MEDIA, 20% ALTA
nivel_alerta = pd.cut(
    indice_riesgo,
    bins=[-np.inf, p1, p2, np.inf],
    labels=["BAJA", "MEDIA", "ALTA"]
)

# ============================================================
# ENSAMBLAR DATAFRAME
# ============================================================
df = pd.DataFrame({
    "timestamp":        timestamps,
    "temperatura_C":    np.round(temperatura, 2),
    "humedad_ambiental_pct": np.round(humedad_amb, 2),
    "lluvia_mm":        np.round(lluvia_mm, 2),
    "humedad_suelo_20cm_pct": np.round(humedad_20, 2),
    "humedad_suelo_40cm_pct": np.round(humedad_40, 2),
    "humedad_suelo_60cm_pct": np.round(humedad_60, 2),  # TARGET regresión
    "vibracion_mg":     np.round(vibracion, 3),
    "inclinacion_deg":  np.round(inclinacion, 3),
    "nivel_alerta":     nivel_alerta.astype(str)         # TARGET clasificación
})

# Introducir valores faltantes (~2%) para simular dataset real
mask = np.random.random(df.shape) < 0.02
for col in ["temperatura_C", "humedad_ambiental_pct", "lluvia_mm",
            "vibracion_mg", "inclinacion_deg"]:
    idx = np.where(mask[:, df.columns.get_loc(col)])[0]
    df.loc[idx, col] = np.nan

print(f"Dataset generado: {df.shape[0]} filas × {df.shape[1]} columnas")
print(f"\nDistribución de niveles de alerta:")
print(df["nivel_alerta"].value_counts())
print(f"\nEstadísticas descriptivas:")
print(df.describe().round(2))
print(f"\nValores faltantes por columna:")
print(df.isnull().sum())

df.to_csv("dataset_landslide_iot.csv", index=False)
print("\nDataset guardado como 'dataset_landslide_iot.csv'")
