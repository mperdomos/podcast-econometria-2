"""
Trabajo 2 - Econometría II: ¿El dinero hace más feliz a un país,
o pesan más el apoyo social y la corrupción?

Datos: World Happiness Report 2026 (Data for Figure 2.1), panel país-año.
Ejecutar desde la carpeta donde estén el Excel y este script:  python analisis_panel_felicidad.py
"""
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats
from linearmodels.panel import PanelOLS, RandomEffects, PooledOLS, compare

from pathlib import Path
CARPETA = Path(__file__).resolve().parent
os.chdir(CARPETA)
ARCHIVO = next(CARPETA.glob("WHR26*.xlsx"))
os.makedirs("salidas", exist_ok=True)

# ---------------------------------------------------------------
# PASO 1. Cargar y renombrar
# ---------------------------------------------------------------
df = pd.read_excel(ARCHIVO)
df = df.rename(columns={
    "Country name": "pais",
    "Year": "anio",
    "Life evaluation (3-year average)": "felicidad",
    "Explained by: Log GDP per capita": "pib",
    "Explained by: Social support": "apoyo",
    "Explained by: Healthy life expectancy": "salud",
    "Explained by: Freedom to make life choices": "libertad",
    "Explained by: Generosity": "generosidad",
    "Explained by: Perceptions of corruption": "corrupcion",
})

# ---------------------------------------------------------------
# PASO 2. Filtrar: los componentes solo existen de 2019 a 2025
# ---------------------------------------------------------------
vars_x = ["pib", "apoyo", "corrupcion"]                 # modelo principal
vars_x_full = vars_x + ["salud", "libertad", "generosidad"]  # robustez

d = df[["pais", "anio", "felicidad"] + vars_x_full].dropna().copy()

# Con efectos fijos, un país con una sola observación no aporta nada
n_obs = d.groupby("pais")["anio"].transform("count")
d = d[n_obs >= 2].copy()

print("Observaciones:", len(d), "| Países:", d["pais"].nunique(),
      "| Años:", d["anio"].min(), "-", d["anio"].max())
print("Obs. por país:\n", d.groupby("pais").size().value_counts().sort_index())

# Estructura de panel: índice (entidad, tiempo)
d = d.set_index(["pais", "anio"]).sort_index()

# ---------------------------------------------------------------
# PASO 3. Estadística descriptiva + descomposición between / within
# ---------------------------------------------------------------
print("\n--- Descriptivas ---")
print(d.describe().T.round(3))

print("\n--- Desviación estándar total / between / within ---")
filas = []
for v in ["felicidad"] + vars_x:
    total = d[v].std()
    between = d.groupby("pais")[v].mean().std()
    within = (d[v] - d.groupby("pais")[v].transform("mean")).std()
    filas.append([v, total, between, within])
tabla_var = pd.DataFrame(filas, columns=["variable", "total", "between", "within"]).round(3)
print(tabla_var)
tabla_var.to_csv("salidas/varianza_between_within.csv", index=False)
# Si 'within' es muy pequeña, los efectos fijos tendrán poca variación para identificar

# ---------------------------------------------------------------
# PASO 4. Gráficos descriptivos
# ---------------------------------------------------------------
medias = d.groupby("pais")[["felicidad"] + vars_x].mean()
fig, ejes = plt.subplots(1, 3, figsize=(15, 4.5))
for ax, v, t in zip(ejes, vars_x, ["PIB (contribución)", "Apoyo social (contribución)",
                                   "Percepción de corrupción (contribución)"]):
    ax.scatter(medias[v], medias["felicidad"], alpha=.6)
    m, b = np.polyfit(medias[v], medias["felicidad"], 1)
    xs = np.linspace(medias[v].min(), medias[v].max(), 50)
    ax.plot(xs, m * xs + b, color="red")
    ax.set_xlabel(t); ax.set_ylabel("Felicidad (0-10)")
plt.suptitle("Relación entre países (promedio 2019-2025)")
plt.tight_layout(); plt.savefig("salidas/fig_scatter_between.png", dpi=200); plt.close()

# ---------------------------------------------------------------
# PASO 5. Modelos
# ---------------------------------------------------------------
y = d["felicidad"]
X = d[vars_x]
from statsmodels.tools import add_constant
Xc = add_constant(X)

# 5a. MCO combinado (Pooled)
pooled = PooledOLS(y, Xc).fit(cov_type="clustered", cluster_entity=True)

# 5b. Efectos fijos de país
fe = PanelOLS(y, X, entity_effects=True).fit(cov_type="clustered", cluster_entity=True)

# 5c. Efectos fijos de país + año (controla shocks comunes, ej. COVID)
fe_t = PanelOLS(y, X, entity_effects=True, time_effects=True).fit(
    cov_type="clustered", cluster_entity=True)

# 5d. Efectos aleatorios
re = RandomEffects(y, Xc).fit(cov_type="clustered", cluster_entity=True)

# 5e. Robustez: FE + año con las 6 variables de la WHR
fe_full = PanelOLS(d["felicidad"], d[vars_x_full], entity_effects=True,
                   time_effects=True).fit(cov_type="clustered", cluster_entity=True)

print("\n", compare({"Pooled": pooled, "RE": re, "FE": fe, "FE+tiempo": fe_t,
                     "FE+tiempo (6 vars)": fe_full}, precision="std_errors"))
print(fe_t.summary)

# ---------------------------------------------------------------
# PASO 6. Pruebas de especificación
# ---------------------------------------------------------------
# 6a. ¿Hay efectos individuales? (F de significancia conjunta de efectos fijos)
print("\nF efectos fijos (H0: no hay efectos de país):", fe.f_pooled)

# 6b. Prueba tipo Hausman robusta (Mundlak): se agregan los promedios por país de
#     cada X a un modelo de efectos aleatorios. H0: los promedios no son significativos
#     (RE consistente). Rechazar H0 => preferir FE. Se usa porque el Hausman clásico
#     puede dar estadístico negativo (como ocurrió aquí) y no sería válido.
medias_x = d[vars_x].groupby(level="pais").transform("mean").add_suffix("_media")
Xm = add_constant(pd.concat([d[vars_x], medias_x], axis=1))
re_m = RandomEffects(y, Xm).fit(cov_type="clustered", cluster_entity=True)
cols_m = list(medias_x.columns)
b = re_m.params[cols_m]; V = re_m.cov.loc[cols_m, cols_m]
W = float(b.T @ np.linalg.inv(V) @ b)
print(f"Mundlak: chi2({len(cols_m)}) = {W:.3f}, p-valor = {1 - stats.chi2.cdf(W, len(cols_m)):.4f}")

# 6c. Autocorrelación serial (Wooldridge) y heterocedasticidad: por eso se usan SE
#     agrupados por país. Nota: la variable dependiente es un promedio móvil de 3 años,
#     lo que induce autocorrelación mecánica entre años consecutivos.

# 6d. Multicolinealidad (VIF)
from statsmodels.stats.outliers_influence import variance_inflation_factor
vif = pd.DataFrame({"variable": vars_x,
                    "VIF": [variance_inflation_factor(Xc.values, i + 1) for i in range(len(vars_x))]})
print("\nVIF:\n", vif.round(2))

# ---------------------------------------------------------------
# PASO 7. Tabla resumen para el PDF
# ---------------------------------------------------------------
def fila(res, nombre):
    out = {}
    for v in vars_x:
        out[v] = f"{res.params[v]:.3f}{'***' if res.pvalues[v]<.01 else '**' if res.pvalues[v]<.05 else '*' if res.pvalues[v]<.1 else ''} ({res.std_errors[v]:.3f})"
    out["N"] = int(res.nobs)
    return pd.Series(out, name=nombre)

resumen = pd.DataFrame([fila(pooled, "MCO combinado"), fila(re, "Efectos aleatorios"),
                        fila(fe, "EF país"), fila(fe_t, "EF país + año")])
print("\n", resumen.to_string())
resumen.to_csv("salidas/tabla_resumen.csv")

# ---------------------------------------------------------------
# PASO 8. Gráfico de coeficientes (útil para el PDF)
# ---------------------------------------------------------------
fig, ax = plt.subplots(figsize=(7, 4))
for i, (res, nom) in enumerate([(pooled, "MCO"), (re, "RE"), (fe_t, "EF país+año")]):
    for j, v in enumerate(vars_x):
        ax.errorbar(res.params[v], j + i * .2 - .2, xerr=1.96 * res.std_errors[v],
                    fmt="o", label=nom if j == 0 else None, color=f"C{i}")
ax.axvline(0, color="gray", ls="--")
ax.set_yticks(range(len(vars_x))); ax.set_yticklabels(vars_x)
ax.set_xlabel("Coeficiente (IC 95%)"); ax.legend(loc="lower right")
plt.tight_layout(); plt.savefig("salidas/fig_coeficientes.png", dpi=200); plt.close()
print("\nListo. Revisa la carpeta 'salidas'.")
