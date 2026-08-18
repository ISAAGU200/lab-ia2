# -*- coding: utf-8 -*-
# Ejecutar con: python taller_SVM_completo.py
"""
=============================================================================
TALLER: MAQUINAS DE SOPORTE VECTORIAL (SVM)
Universidad Militar Nueva Granada
Dataset: IoT-Based Multi-Sensor Monitoring System with LoRaWAN for Landslide
         Early Detection in Risk-Prone Areas
DOI: 10.17632/9w43sg73bt.1
Autores del dataset: Pukrongta N., Kumkhet B., Nilnoree S., et al. (2025)

Descripcion del sistema:
  - Nodos ESP32 fijos en un talud (NO vehiculo)
  - Sensores: humedad de suelo (20, 40, 60 cm), vibracion, inclinacion,
    temperatura y humedad ambiental, lluvia
  - Frecuencia de muestreo: horaria (~1500 registros simulados)
  - Target regresion  : humedad_suelo_60cm_pct
  - Target clasificacion: nivel_alerta (BAJA / MEDIA / ALTA)
=============================================================================
"""

# ── 0. IMPORTACIONES ──────────────────────────────────────────────────────────
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
import warnings
warnings.filterwarnings("ignore")

from sklearn.svm import SVR, SVC, LinearSVR
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    mean_absolute_error, mean_squared_error, r2_score,
    confusion_matrix, classification_report,
    ConfusionMatrixDisplay
)
from sklearn.pipeline import Pipeline

# ── Estilo visual ─────────────────────────────────────────────────────────────
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 110,
    "axes.titlesize": 12,
    "axes.labelsize": 10,
})
PALETA = ["#2E86AB", "#E84855", "#3BB273", "#F4A261", "#8338EC"]
colores_alerta = {"BAJA": "#3BB273", "MEDIA": "#F4A261", "ALTA": "#E84855"}

print("=" * 65)
print("  TALLER SVM - MONITOREO DE TALUD CON SENSORES IoT")
print("=" * 65)

# =============================================================================
# PASO 1 - FUENTE DE DATOS Y TRAZABILIDAD
# =============================================================================
print("\n[PASO 1] Cargando dataset...")

df = pd.read_csv("dataset_landslide_iot.csv", parse_dates=["timestamp"])

print(f"\n  Registros       : {len(df)}")
print(f"  Columnas        : {list(df.columns)}")
print(f"  Rango temporal  : {df['timestamp'].min().date()} -> "
      f"{df['timestamp'].max().date()}")
print("  Frec. muestreo  : horaria (~1 registro/h)")

print("\n  Variables del dataset:")
metadatos = {
    "timestamp":               "Fecha y hora (UTC)",
    "temperatura_C":           "Temperatura ambiental (grados C)",
    "humedad_ambiental_pct":   "Humedad relativa ambiental (%)",
    "lluvia_mm":               "Precipitacion (mm)",
    "humedad_suelo_20cm_pct":  "Humedad suelo a 20 cm (%)",
    "humedad_suelo_40cm_pct":  "Humedad suelo a 40 cm (%)",
    "humedad_suelo_60cm_pct":  "Humedad suelo a 60 cm (%) <- TARGET regresion",
    "vibracion_mg":            "Vibraciones (mg - mili-g)",
    "inclinacion_deg":         "Inclinacion del talud (grados)",
    "nivel_alerta":            "Nivel de alerta <- TARGET clasificacion",
}
for col, desc in metadatos.items():
    print(f"    {col:<35} {desc}")

faltantes = df.isnull().sum()
print(f"\n  Valores faltantes:")
print(faltantes[faltantes > 0].to_string())

# =============================================================================
# PASO 2 - PREPARACION Y PREPROCESAMIENTO
# =============================================================================
print("\n[PASO 2] Preprocesamiento...")

cols_numericas = df.select_dtypes(include=np.number).columns.tolist()
for col in cols_numericas:
    if df[col].isnull().any():
        mediana = df[col].median()
        df[col] = df[col].fillna(mediana)
        print(f"  Imputada '{col}' con mediana = {mediana:.2f}")

print(f"\n  Valores faltantes tras imputacion: {df.isnull().sum().sum()}")

print("\n  Distribucion de niveles de alerta:")
conteo = df["nivel_alerta"].value_counts()
for k, v in conteo.items():
    print(f"    {k:>6}: {v:>4} ({v/len(df)*100:.1f}%)")

# =============================================================================
# FIGURA 1 - ANALISIS EXPLORATORIO
# =============================================================================
fig, axes = plt.subplots(3, 2, figsize=(14, 10))
fig.suptitle("Analisis Exploratorio - Dataset Monitoreo de Talud IoT\n"
             "DOI: 10.17632/9w43sg73bt.1", fontsize=14, fontweight="bold")

# 1a. Serie de tiempo humedad de suelo
ax = axes[0, 0]
muestra = df.iloc[:300]
ax.plot(muestra["timestamp"], muestra["humedad_suelo_20cm_pct"],
        label="20 cm", alpha=0.8, linewidth=1)
ax.plot(muestra["timestamp"], muestra["humedad_suelo_40cm_pct"],
        label="40 cm", alpha=0.8, linewidth=1)
ax.plot(muestra["timestamp"], muestra["humedad_suelo_60cm_pct"],
        label="60 cm (target)", alpha=0.9, linewidth=1.5, color="#E84855")
ax.set_title("Serie temporal - Humedad del suelo (primeras 300 h)")
ax.set_ylabel("Humedad (%)")
ax.legend(fontsize=8)
ax.tick_params(axis="x", rotation=30)

# 1b. Matriz de correlacion
ax = axes[0, 1]
cols_corr = ["humedad_suelo_20cm_pct", "humedad_suelo_40cm_pct",
             "humedad_suelo_60cm_pct", "vibracion_mg",
             "inclinacion_deg", "lluvia_mm", "temperatura_C"]
corr = df[cols_corr].corr()
sns.heatmap(corr, annot=True, fmt=".2f", cmap="RdBu_r",
            center=0, ax=ax, cbar_kws={"shrink": 0.8},
            annot_kws={"size": 8})
ax.set_title("Matriz de correlacion")
ax.tick_params(axis="x", rotation=45, labelsize=7)
ax.tick_params(axis="y", rotation=0, labelsize=7)

# 1c. Distribucion de la variable target (regresion)
ax = axes[1, 0]
ax.hist(df["humedad_suelo_60cm_pct"], bins=40, color=PALETA[0],
        edgecolor="white", alpha=0.85)
media_h60 = df["humedad_suelo_60cm_pct"].mean()
ax.axvline(media_h60, color=PALETA[1], linestyle="--",
           label=f"Media={media_h60:.1f}%")
ax.set_title("Distribucion - Humedad suelo 60 cm (target regresion)")
ax.set_xlabel("Humedad (%)")
ax.set_ylabel("Frecuencia")
ax.legend()

# 1d. Distribucion de niveles de alerta
ax = axes[1, 1]
orden = ["BAJA", "MEDIA", "ALTA"]
conteo_ordenado = df["nivel_alerta"].value_counts().reindex(orden)
bars = ax.bar(orden, conteo_ordenado.values,
              color=[colores_alerta[k] for k in orden], edgecolor="white")
for bar, val in zip(bars, conteo_ordenado.values):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 5,
            f"{val}\n({val/len(df)*100:.1f}%)", ha="center", fontsize=9)
ax.set_title("Distribucion - Niveles de alerta (clasificacion)")
ax.set_ylabel("Numero de muestras")

# 1e. Scatter: humedad 40 cm vs 60 cm
ax = axes[2, 0]
for nivel, color in colores_alerta.items():
    mask = df["nivel_alerta"] == nivel
    ax.scatter(df.loc[mask, "humedad_suelo_40cm_pct"],
               df.loc[mask, "humedad_suelo_60cm_pct"],
               c=color, label=nivel, alpha=0.4, s=15)
ax.set_xlabel("Humedad 40 cm (%)")
ax.set_ylabel("Humedad 60 cm (%)")
ax.set_title("H. suelo 40 cm vs 60 cm (por nivel de alerta)")
ax.legend(title="Nivel")

# 1f. Boxplot: vibracion por nivel de alerta
ax = axes[2, 1]
data_box = [df.loc[df["nivel_alerta"] == n, "vibracion_mg"].values
            for n in orden]
bp = ax.boxplot(data_box, tick_labels=orden, patch_artist=True,
                medianprops={"color": "white", "linewidth": 2})
for patch, nivel in zip(bp["boxes"], orden):
    patch.set_facecolor(colores_alerta[nivel])
    patch.set_alpha(0.75)
ax.set_title("Vibracion por nivel de alerta")
ax.set_ylabel("Vibracion (mg)")

plt.tight_layout()
plt.savefig("fig1_exploratorio.png", bbox_inches="tight")
plt.show()
print("  -> Figura 1 guardada: fig1_exploratorio.png")

# =============================================================================
# PASO 3 - PREPARAR DATOS PARA MODELOS
# =============================================================================
print("\n[PASO 3] Preparando features y targets...")

FEATURES = [
    "humedad_suelo_20cm_pct",
    "humedad_suelo_40cm_pct",
    "vibracion_mg",
    "inclinacion_deg",
    "temperatura_C",
    "humedad_ambiental_pct",
    "lluvia_mm",
]
TARGET_REG  = "humedad_suelo_60cm_pct"
TARGET_CLAS = "nivel_alerta"

X      = df[FEATURES].values
y_reg  = df[TARGET_REG].values
y_clas = df[TARGET_CLAS].values

print(f"\n  Features usadas ({len(FEATURES)}):")
for f in FEATURES:
    print(f"    - {f}")
print(f"\n  Target regresion    : {TARGET_REG}")
print(f"  Target clasificacion: {TARGET_CLAS}")

X_train, X_test, yr_train, yr_test, yc_train, yc_test = train_test_split(
    X, y_reg, y_clas, test_size=0.20, random_state=42, stratify=y_clas
)
print(f"\n  Train: {len(X_train)} muestras | Test: {len(X_test)} muestras")

# =============================================================================
# PARTE A - REGRESION SVR
# =============================================================================
print("\n" + "="*65)
print("  PARTE A - REGRESION SVR")
print("="*65)

# PASO 4 - Entrenar modelos SVR
print("\n[PASO 4] Entrenando modelos SVR...")

def evaluar_svr(yr_pred, nombre):
    mae  = mean_absolute_error(yr_test, yr_pred)
    rmse = np.sqrt(mean_squared_error(yr_test, yr_pred))
    r2   = r2_score(yr_test, yr_pred)
    print(f"\n  [{nombre}]")
    print(f"    MAE  = {mae:.4f}  (Error absoluto medio)")
    print(f"    RMSE = {rmse:.4f}  (Raiz del error cuadratico medio)")
    print(f"    R2   = {r2:.4f}  (Coeficiente de determinacion)")
    return {"MAE": mae, "RMSE": rmse, "R2": r2}

# ── Kernel RBF (rapido con gamma='scale') ──────────────────────────────────
print("  Entrenando SVR RBF...")
scaler_rbf = StandardScaler()
X_train_sc = scaler_rbf.fit_transform(X_train)
X_test_sc  = scaler_rbf.transform(X_test)
svr_rbf = SVR(kernel="rbf", C=100, epsilon=0.5, gamma="scale")
svr_rbf.fit(X_train_sc, yr_train)
pred_rbf = svr_rbf.predict(X_test_sc)
metricas_rbf = evaluar_svr(pred_rbf, "SVR Kernel RBF    (C=100, eps=0.5)")

# ── Kernel Lineal (LinearSVR: mucho mas rapido que SVR linear) ─────────────
print("  Entrenando SVR Lineal...")
svr_lin_fast = LinearSVR(C=50, epsilon=0.5, max_iter=5000, random_state=42)
svr_lin_fast.fit(X_train_sc, yr_train)
pred_lin = svr_lin_fast.predict(X_test_sc)
metricas_lin = evaluar_svr(pred_lin, "SVR Kernel Lineal (C=50,  eps=0.5)")

# ── Kernel Polinomial (subsample para velocidad) ───────────────────────────
print("  Entrenando SVR Polinomial...")
idx_sub = np.random.choice(len(X_train_sc), size=600, replace=False)
svr_poly = SVR(kernel="poly", C=10, epsilon=0.5, gamma="scale", degree=3)
svr_poly.fit(X_train_sc[idx_sub], yr_train[idx_sub])
pred_poly = svr_poly.predict(X_test_sc)
metricas_poly = evaluar_svr(pred_poly, "SVR Kernel Polinomial (C=10, eps=0.5, deg=3)")

# PASO 5 - Tabla comparativa
print("\n[PASO 5] Tabla comparativa de kernels SVR:")
tabla_svr = pd.DataFrame({
    "Kernel":  ["RBF",       "Lineal",       "Polinomial"],
    "C":       [100,         50,             10],
    "epsilon": [0.5,         0.5,            0.5],
    "MAE":     [metricas_rbf["MAE"],  metricas_lin["MAE"],  metricas_poly["MAE"]],
    "RMSE":    [metricas_rbf["RMSE"], metricas_lin["RMSE"], metricas_poly["RMSE"]],
    "R2":      [metricas_rbf["R2"],   metricas_lin["R2"],   metricas_poly["R2"]],
})
tabla_svr[["MAE","RMSE","R2"]] = tabla_svr[["MAE","RMSE","R2"]].round(4)
print(tabla_svr.to_string(index=False))

# FIGURA 2 - Resultados de regresion SVR
fig = plt.figure(figsize=(15, 12))
gs  = gridspec.GridSpec(3, 3, figure=fig, hspace=0.50, wspace=0.40)
fig.suptitle("Resultados - Regresion SVR (Humedad suelo 60 cm)\n"
             "Dataset IoT Landslide Monitoring | DOI: 10.17632/9w43sg73bt.1",
             fontsize=13, fontweight="bold")

modelos_svr = [
    ("SVR RBF",        pred_rbf,  metricas_rbf,  PALETA[0]),
    ("SVR Lineal",     pred_lin,  metricas_lin,  PALETA[2]),
    ("SVR Polinomial", pred_poly, metricas_poly, PALETA[4]),
]

for col, (nombre, pred, met, color) in enumerate(modelos_svr):

    # Fila 0: Curva prediccion vs real
    ax1 = fig.add_subplot(gs[0, col])
    idx_plot = np.argsort(yr_test)[:150]
    ax1.plot(yr_test[idx_plot], color="gray", linewidth=1, label="Real", alpha=0.9)
    ax1.plot(pred[idx_plot],    color=color,  linewidth=1.5, label="Predicho", alpha=0.85)
    ax1.set_title(f"{nombre}\nR2={met['R2']:.3f} | RMSE={met['RMSE']:.3f}", fontsize=10)
    ax1.set_xlabel("Muestra (ordenada)")
    ax1.set_ylabel("Humedad 60 cm (%)")
    ax1.legend(fontsize=8)

    # Fila 1: Scatter real vs predicho
    ax2 = fig.add_subplot(gs[1, col])
    ax2.scatter(yr_test, pred, alpha=0.35, s=12, color=color)
    lims = [min(yr_test.min(), pred.min()) - 1,
            max(yr_test.max(), pred.max()) + 1]
    ax2.plot(lims, lims, "k--", linewidth=1, label="Ideal")
    ax2.set_xlim(lims); ax2.set_ylim(lims)
    ax2.set_xlabel("Real (%)")
    ax2.set_ylabel("Predicho (%)")
    ax2.set_title(f"Real vs Predicho | MAE={met['MAE']:.3f}", fontsize=10)
    ax2.legend(fontsize=8)

    # Fila 2: Distribucion de residuos
    ax3 = fig.add_subplot(gs[2, col])
    residuos = yr_test - pred
    ax3.hist(residuos, bins=30, color=color, edgecolor="white", alpha=0.8)
    ax3.axvline(0, color="black", linestyle="--", linewidth=1)
    ax3.axvline(residuos.mean(), color=PALETA[1], linestyle="-",
                label=f"media={residuos.mean():.2f}")
    ax3.set_title(f"Residuos | sigma={residuos.std():.3f}", fontsize=10)
    ax3.set_xlabel("Error (real - predicho)")
    ax3.set_ylabel("Frecuencia")
    ax3.legend(fontsize=8)

plt.savefig("fig2_regresion_svr.png", bbox_inches="tight")
plt.show()
print("  -> Figura 2 guardada: fig2_regresion_svr.png")

# FIGURA 3 - Comparacion de metricas
fig, axes = plt.subplots(1, 3, figsize=(12, 5))
fig.suptitle("Comparacion de Metricas - SVR con distintos Kernels",
             fontsize=13, fontweight="bold")
nombres_k = ["RBF", "Lineal", "Polinomial"]
colores_k = [PALETA[0], PALETA[2], PALETA[4]]
for ax, metrica, key in zip(axes, ["MAE", "RMSE", "R2"], ["MAE", "RMSE", "R2"]):
    valores = [metricas_rbf[key], metricas_lin[key], metricas_poly[key]]
    bars = ax.bar(nombres_k, valores, color=colores_k, edgecolor="white", width=0.5)
    for bar, v in zip(bars, valores):
        ax.text(bar.get_x() + bar.get_width()/2,
                bar.get_height() + 0.002 * max(abs(v) for v in valores),
                f"{v:.4f}", ha="center", fontsize=10, fontweight="bold")
    ax.set_title(f"Metrica: {metrica}")
    ax.set_ylabel(metrica)

plt.tight_layout()
plt.savefig("fig3_metricas_svr.png", bbox_inches="tight")
plt.show()
print("  -> Figura 3 guardada: fig3_metricas_svr.png")

# =============================================================================
# PARTE B - CLASIFICACION SVC
# =============================================================================
print("\n" + "="*65)
print("  PARTE B - CLASIFICACION SVC")
print("="*65)

print("""
  Justificacion del criterio de clasificacion:
  El dataset no provee etiquetas operacionales explicitas, por lo que
  se construyo un INDICE COMPUESTO DE RIESGO:

      I_riesgo = 0.40*(H60/95) + 0.30*(incl/8) + 0.20*(vibr/15) + 0.10*(H20/85)

  Variables y pesos:
    H60  = humedad a 60 cm  -> saturacion profunda     (peso 0.40)
    incl = inclinacion       -> deformacion del talud   (peso 0.30)
    vibr = vibraciones       -> perturbaciones mecanicas (peso 0.20)
    H20  = humedad a 20 cm  -> condicion superficial    (peso 0.10)

  Umbrales basados en percentiles del indice (P50 y P80):
    BAJA : I <= P50  -> condiciones normales
    MEDIA: P50 < I <= P80 -> precaucion, monitoreo activo
    ALTA : I > P80   -> alerta, riesgo de deslizamiento
""")

# PASO 6 - Entrenar SVC
print("[PASO 6] Entrenando modelos SVC...")

def evaluar_svc(yc_pred, nombre, clases):
    print(f"\n  [{nombre}]")
    print(classification_report(yc_test, yc_pred, target_names=clases))
    return yc_pred

clases = ["BAJA", "MEDIA", "ALTA"]

# Reusar el scaler ya entrenado (mismo split)
print("  Entrenando SVC RBF...")
svc_rbf = SVC(kernel="rbf", C=10, gamma="scale",
              class_weight="balanced", random_state=42)
svc_rbf.fit(X_train_sc, yc_train)

print("  Entrenando SVC Lineal...")
svc_lin = SVC(kernel="linear", C=1,
              class_weight="balanced", random_state=42)

# Usar submuestra para SVC lineal (mas rapido)
idx_svc = np.random.choice(len(X_train_sc), size=700, replace=False)
svc_lin.fit(X_train_sc[idx_svc], yc_train[idx_svc])

pred_svc_rbf = evaluar_svc(svc_rbf.predict(X_test_sc), "SVC Kernel RBF    (C=10)", clases)
pred_svc_lin = evaluar_svc(svc_lin.predict(X_test_sc), "SVC Kernel Lineal (C=1)",  clases)

# FIGURA 4 - Matrices de confusion
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
fig.suptitle("Matrices de Confusion - Clasificacion SVC\n"
             "Niveles de Alerta del Talud (BAJA / MEDIA / ALTA)",
             fontsize=13, fontweight="bold")

for ax, pred_svc, nombre in zip(
    axes,
    [pred_svc_rbf, pred_svc_lin],
    ["SVC Kernel RBF (C=10)", "SVC Kernel Lineal (C=1)"]
):
    cm = confusion_matrix(yc_test, pred_svc, labels=clases)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=clases)
    disp.plot(ax=ax, colorbar=True, cmap="Blues")
    ax.set_title(nombre, fontsize=11)
    ax.set_xlabel("Predicho")
    ax.set_ylabel("Real")

plt.tight_layout()
plt.savefig("fig4_confusion_matrix.png", bbox_inches="tight")
plt.show()
print("  -> Figura 4 guardada: fig4_confusion_matrix.png")

# FIGURA 5 - Importancia de variables (coeficientes SVC lineal)
print("\n[PASO 7] Importancia de variables (SVC Lineal)...")

coefs = np.abs(svc_lin.coef_)
importancia = coefs.mean(axis=0)
orden_imp = np.argsort(importancia)[::-1]

fig, ax = plt.subplots(figsize=(10, 5))
colors_bar = [PALETA[i % len(PALETA)] for i in range(len(FEATURES))]
bars = ax.barh(
    [FEATURES[i] for i in orden_imp],
    importancia[orden_imp],
    color=[colors_bar[i] for i in orden_imp],
    edgecolor="white"
)
ax.set_xlabel("|Coeficiente| promedio (SVC lineal)")
ax.set_title("Importancia implicita de variables - SVC Kernel Lineal\n"
             "(Valor absoluto del coeficiente del hiperplano separador)")
ax.invert_yaxis()
for bar in bars:
    ax.text(bar.get_width() + 0.0005, bar.get_y() + bar.get_height()/2,
            f"{bar.get_width():.4f}", va="center", fontsize=9)

plt.tight_layout()
plt.savefig("fig5_importancia_variables.png", bbox_inches="tight")
plt.show()
print("  -> Figura 5 guardada: fig5_importancia_variables.png")

# FIGURA 6 - Fronteras de decision 2D
print("\n[PASO 8] Fronteras de decision 2D...")

X2 = df[["humedad_suelo_60cm_pct", "inclinacion_deg"]].values
y2 = df["nivel_alerta"].values

# Submuestra para la visualizacion 2D (solo necesita aprender fronteras)
idx_vis = np.random.choice(len(X2), size=800, replace=False)
X2s, y2s = X2[idx_vis], y2[idx_vis]

scaler2 = StandardScaler()
X2_sc = scaler2.fit_transform(X2s)

print("  Entrenando SVC 2D para visualizacion...")
svc2 = SVC(kernel="rbf", C=10, gamma="scale",
           class_weight="balanced", random_state=42)
svc2.fit(X2_sc, y2s)

h = 0.05
x_min, x_max = X2_sc[:,0].min() - 0.5, X2_sc[:,0].max() + 0.5
y_min, y_max = X2_sc[:,1].min() - 0.5, X2_sc[:,1].max() + 0.5
xx, yy = np.meshgrid(np.arange(x_min, x_max, h),
                     np.arange(y_min, y_max, h))
Z = svc2.predict(np.c_[xx.ravel(), yy.ravel()])
mapa_clase = {"BAJA": 0, "MEDIA": 1, "ALTA": 2}
Z_num = np.array([mapa_clase[z] for z in Z]).reshape(xx.shape)

fig, ax = plt.subplots(figsize=(10, 7))
ax.contourf(xx, yy, Z_num, alpha=0.25,
            colors=["#3BB273", "#F4A261", "#E84855"], levels=[-0.5, 0.5, 1.5, 2.5])
ax.contour(xx, yy, Z_num, colors="white", linewidths=0.8, alpha=0.7,
           levels=[0.5, 1.5])

for nivel, color in colores_alerta.items():
    mask = y2_train == nivel
    ax.scatter(X2_sc[mask, 0], X2_sc[mask, 1],
               c=color, label=nivel, s=20, alpha=0.6, edgecolors="none")

sv = svc2.support_vectors_
ax.scatter(sv[:, 0], sv[:, 1], s=60, facecolors="none",
           edgecolors="black", linewidths=1, label="Vectores de soporte")

ax.set_xlabel("Humedad suelo 60 cm (escalado)")
ax.set_ylabel("Inclinacion (escalado)")
ax.set_title("Fronteras de Decision - SVC RBF\n"
             "Espacio de caracteristicas: H60 cm vs Inclinacion")
ax.legend(title="Nivel de alerta", loc="upper left")

plt.tight_layout()
plt.savefig("fig6_fronteras_decision.png", bbox_inches="tight")
plt.show()
print("  -> Figura 6 guardada: fig6_fronteras_decision.png")

# =============================================================================
# RESUMEN FINAL
# =============================================================================
print("\n" + "="*65)
print("  RESUMEN FINAL DEL TALLER")
print("="*65)

print("\n  PARTE A - REGRESION SVR:")
print(f"  {'Kernel':<14} {'MAE':>8} {'RMSE':>8} {'R2':>8}")
print(f"  {'-'*40}")
for k, m in zip(["RBF", "Lineal", "Polinomial"],
                [metricas_rbf, metricas_lin, metricas_poly]):
    print(f"  {k:<14} {m['MAE']:>8.4f} {m['RMSE']:>8.4f} {m['R2']:>8.4f}")

mejor = max(["RBF", "Lineal", "Polinomial"],
            key=lambda k: [metricas_rbf, metricas_lin, metricas_poly]
            [["RBF","Lineal","Polinomial"].index(k)]["R2"])
print(f"\n  Mejor kernel SVR: {mejor} (mayor R2)")

print("\n  PARTE B - CLASIFICACION SVC:")
print("  Clases: BAJA / MEDIA / ALTA (indice de riesgo compuesto)")
print("  Kernel RBF (C=10, class_weight='balanced')")
print("  Kernel Lineal (C=1, class_weight='balanced')")

print("""
  Archivos generados:
    fig1_exploratorio.png          - Analisis exploratorio
    fig2_regresion_svr.png         - Predicciones y residuos SVR
    fig3_metricas_svr.png          - Comparacion de metricas
    fig4_confusion_matrix.png      - Matrices de confusion SVC
    fig5_importancia_variables.png - Importancia de variables
    fig6_fronteras_decision.png    - Fronteras de decision 2D
""")
print("Taller completado exitosamente.")
