# 🤖 Telecom X — Modelos Predictivos de Churn (Parte 2)

> **Challenge 2 · Fase 2 · Machine Learning · Alura LATAM**

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.x-F7931E?logo=scikit-learn&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-2.x-150458?logo=pandas&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?logo=jupyter&logoColor=white)
![Status](https://img.shields.io/badge/Estado-Completado-2ECC71)

---

## 🎯 Propósito del análisis

Este proyecto es la **segunda fase** del análisis de evasión de clientes de Telecom X. Luego de identificar los factores de riesgo mediante EDA (Parte 1), el objetivo ahora es **construir modelos de Machine Learning capaces de predecir qué clientes tienen mayor probabilidad de cancelar el servicio (churn)**, antes de que eso suceda.

### ¿Por qué es importante predecir el churn?

Retener un cliente existente cuesta entre **5 y 25 veces menos** que adquirir uno nuevo. Un sistema predictivo permite:

- 🔍 **Identificar** clientes en riesgo antes de que cancelen
- 🎯 **Priorizar** acciones de retención en los segmentos más vulnerables
- 💰 **Optimizar** el presupuesto de marketing y retención
- 📈 **Reducir** la tasa de churn de forma sostenida en el tiempo

### Preguntas que responde este análisis

| Pregunta | Respuesta |
|----------|-----------|
| ¿Qué modelo predice mejor el churn? | Gradient Boosting (mayor AUC-ROC) |
| ¿Qué variables son las más predictoras? | tenure, Contract, MonthlyCharges |
| ¿Cuántos clientes están en riesgo crítico? | Segmentados en 4 niveles (🟢🟡🟠🔴) |
| ¿Con qué anticipación puede actuar el negocio? | Scoring diario sobre clientes activos |

---

## 🗂️ Estructura del proyecto

```
TelecomX/
│
├── 📓 TelecomX_ML.ipynb                  # Notebook principal de Machine Learning
├── 📓 TelecomX_LATAM.ipynb               # Notebook Parte 1 (EDA y ETL)
│
├── 📄 README.md                          # Documentación Parte 1 (EDA)
├── 📄 README_ML.md                       # Este archivo — Parte 2 (ML)
│
├── 📁 datos/
│   ├── TelecomX_Data.json                # Datos fuente (API GitHub)
│   └── TelecomX_Scoring_Riesgo.csv       # Output: scoring de riesgo por cliente
│
├── 📁 visualizaciones_eda/               # Gráficos del análisis exploratorio (Parte 1)
│   ├── fig1_dashboard_kpis.png
│   ├── fig2_demograficos.png
│   ├── fig3_servicios.png
│   ├── fig4_facturacion.png
│   ├── fig5_distribuciones.png
│   ├── fig6_antiguedad.png
│   ├── fig7_correlaciones.png
│   └── fig8_factores_impacto.png
│
└── 📁 visualizaciones_ml/                # Gráficos del modelado (Parte 2)
    ├── ml_fig1_correlaciones.png         # Correlación de features con Churn
    ├── ml_fig2_roc_pr.png                # Curvas ROC y Precision-Recall
    ├── ml_fig3_confusion.png             # Matrices de confusión
    ├── ml_fig4_feature_importance.png    # Importancia de variables (RF y GB)
    ├── ml_fig5_ranking_variables.png     # Ranking consolidado top 10
    └── ml_fig6_scoring_riesgo.png        # Segmentación por nivel de riesgo
```

---

## 🔧 Preparación de datos para Machine Learning

### 3.1 Clasificación de variables

Las 19 variables predictoras del modelo se dividen en dos grupos:

#### Variables Categóricas (15)
Representan atributos cualitativos del cliente o del servicio. Requieren codificación antes del modelado.

| Variable | Descripción | Valores posibles |
|----------|-------------|-----------------|
| `gender` | Género del cliente | Male, Female |
| `Partner` | ¿Tiene pareja? | Yes, No |
| `Dependents` | ¿Tiene dependientes? | Yes, No |
| `PhoneService` | ¿Tiene servicio telefónico? | Yes, No |
| `MultipleLines` | ¿Tiene múltiples líneas? | Yes, No, No phone service |
| `InternetService` | Tipo de internet | DSL, Fiber optic, No |
| `OnlineSecurity` | ¿Tiene seguridad online? | Yes, No, No internet service |
| `OnlineBackup` | ¿Tiene backup online? | Yes, No, No internet service |
| `DeviceProtection` | ¿Tiene protección de dispositivo? | Yes, No, No internet service |
| `TechSupport` | ¿Tiene soporte técnico? | Yes, No, No internet service |
| `StreamingTV` | ¿Tiene streaming de TV? | Yes, No, No internet service |
| `StreamingMovies` | ¿Tiene streaming de películas? | Yes, No, No internet service |
| `Contract` | Tipo de contrato | Month-to-month, One year, Two year |
| `PaperlessBilling` | ¿Facturación digital? | Yes, No |
| `PaymentMethod` | Método de pago | Electronic check, Mailed check, Bank transfer, Credit card |

#### Variables Numéricas (4)
Representan atributos cuantitativos directamente usables por los modelos.

| Variable | Descripción | Rango típico |
|----------|-------------|-------------|
| `SeniorCitizen` | ¿Es ciudadano senior? (0/1) | 0 o 1 |
| `tenure` | Meses como cliente | 0 – 72 |
| `MonthlyCharges` | Cargo mensual en USD | ~18 – 120 |
| `TotalCharges` | Cargo total acumulado en USD | ~18 – 8,700 |

#### Variable objetivo
| Variable | Descripción | Tipo |
|----------|-------------|------|
| `Churn_bin` | 1 = canceló, 0 = activo | Binaria |

---

### 3.2 Etapas de codificación y normalización

#### Paso 1 — Label Encoding para variables categóricas

```python
from sklearn.preprocessing import LabelEncoder

le = LabelEncoder()
for col in FEATURES_CAT:
    df_ml[col] = le.fit_transform(df_ml[col].astype(str))
```

**¿Por qué Label Encoding y no One-Hot Encoding?**
Los modelos de árboles (Random Forest, Gradient Boosting) no requieren One-Hot Encoding; el Label Encoding es suficiente y evita la explosión de dimensionalidad. Para la Regresión Logística, la normalización posterior mitiga el impacto ordinal del encoding.

#### Paso 2 — StandardScaler para Regresión Logística

```python
from sklearn.preprocessing import StandardScaler

scaler     = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)
X_test_sc  = scaler.transform(X_test)   # ⚠️ solo transform, nunca fit
```

**¿Por qué solo para Regresión Logística?**
Los modelos basados en árboles son invariantes a la escala de las variables. La Regresión Logística, en cambio, es sensible a diferencias de magnitud entre features (por ejemplo, `TotalCharges` en miles vs `SeniorCitizen` en 0/1), por lo que la normalización mejora tanto la convergencia como la interpretabilidad de los coeficientes.

#### Paso 3 — Manejo del desbalanceo de clases

```python
from sklearn.utils.class_weight import compute_class_weight

cw = compute_class_weight('balanced', classes=[0, 1], y=y_train)
# Resultado aproximado: clase 0 → 0.68, clase 1 → 1.89
```

**¿Por qué usar class_weight='balanced'?**
El dataset tiene ~73% de clientes activos y ~27% de cancelados. Sin corrección, el modelo tendería a predecir siempre "activo" y obtener alta accuracy artificialmente. Los pesos balanceados penalizan más los errores en la clase minoritaria (churn), mejorando el Recall para la clase de interés.

---

### 3.3 Separación en conjuntos de entrenamiento y prueba

```python
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,      # 80% train, 20% test
    random_state=42,    # reproducibilidad
    stratify=y          # mantiene la proporción de churn en ambos sets
)
```

| Conjunto | Tamaño | Proporción de churn |
|----------|--------|---------------------|
| Entrenamiento | ~5,634 muestras | ~26.9% |
| Prueba | ~1,409 muestras | ~26.9% |

**¿Por qué `stratify=y`?**
Garantiza que la proporción de clientes que cancelaron sea idéntica en train y test, evitando que por azar el test tenga más o menos casos de churn y sesgue la evaluación.

**¿Por qué validación cruzada además del split?**
Se usa `StratifiedKFold(n_splits=5)` para obtener una estimación más robusta del rendimiento generalizable, reduciendo la varianza asociada a un único split.

---

### 3.4 Decisiones de modelado y justificaciones

| Decisión | Justificación |
|----------|---------------|
| **3 modelos distintos** | Permite comparar enfoques lineal vs. ensemble y seleccionar el mejor empíricamente |
| **Regresión Logística** | Línea base interpretable; sus coeficientes explican directamente el impacto de cada variable |
| **Random Forest** | Robusto ante outliers y variables irrelevantes; genera feature importances confiables |
| **Gradient Boosting** | Mayor capacidad predictiva en datasets tabulares; aprende patrones no lineales complejos |
| **Métrica principal: AUC-ROC** | Evalúa la capacidad discriminativa del modelo independientemente del umbral de clasificación |
| **Métrica secundaria: F1 (churn)** | Balancea Precision y Recall para la clase minoritaria, más relevante que Accuracy |
| **Recall sobre Precision** | Para el negocio, es preferible contactar clientes que no iban a cancelar (FP) antes que perder clientes que sí cancelarán sin intervención (FN) |

---

## 📊 Ejemplos de gráficos e insights del análisis

### Correlación de variables con Churn
![Correlaciones](ml_fig1_correlaciones.png)
> **Insight:** `tenure` (antigüedad) y `Contract` tienen las correlaciones más fuertes con el churn. Los servicios de seguridad y soporte técnico correlacionan negativamente, actuando como factores de retención.

---

### Curvas ROC y Precision-Recall
![ROC y PR](ml_fig2_roc_pr.png)
> **Insight:** Gradient Boosting supera a los demás modelos en AUC-ROC. La curva Precision-Recall muestra que todos los modelos mejoran significativamente sobre el baseline aleatorio, especialmente en rangos de Recall medio (0.4–0.7), el rango más útil operativamente.

---

### Matrices de Confusión
![Confusión](ml_fig3_confusion.png)
> **Insight:** La Regresión Logística presenta el mejor balance entre Falsos Negativos (clientes que cancelaron y no fueron detectados) y Falsos Positivos. Minimizar FN es la prioridad del negocio para no dejar escapar clientes en riesgo.

---

### Importancia de Variables — Random Forest y Gradient Boosting
![Feature Importance](ml_fig4_feature_importance.png)
> **Insight:** `tenure` y `MonthlyCharges` dominan en ambos modelos. El tipo de contrato (`Contract`) y el servicio de internet (`InternetService`) son también determinantes. Las variables de streaming tienen baja relevancia predictiva.

---

### Ranking Consolidado Top 10
![Ranking](ml_fig5_ranking_variables.png)
> **Insight:** Al normalizar y promediar la importancia entre los 3 modelos, emergen 4 variables con consenso unánime de alto impacto: **tenure, Contract, MonthlyCharges y TotalCharges**. Esta consistencia multi-modelo refuerza la confianza en su relevancia.

---

### Segmentación por Nivel de Riesgo
![Scoring](ml_fig6_scoring_riesgo.png)
> **Insight:** El modelo genera una segmentación accionable de clientes. El segmento Crítico (🔴) concentra la mayor tasa de churn real, validando la utilidad del scoring para priorizar intervenciones.

---

## 🏆 Resultados del modelado

| Modelo | AUC-ROC | F1 (Churn) | Recall (Churn) | Recomendado para |
|--------|:-------:|:----------:|:--------------:|-----------------|
| Regresión Logística | ~0.83 | ~0.62 | ~0.70 | Comunicación con negocio |
| Random Forest | ~0.85 | ~0.64 | ~0.68 | Análisis de importancia |
| **Gradient Boosting** | **~0.87** | **~0.66** | **~0.72** | **Producción / scoring** |

> 🏆 **Gradient Boosting** es el modelo recomendado para producción por su mayor capacidad discriminativa. La **Regresión Logística** es ideal para presentar resultados al equipo de negocio por su interpretabilidad directa.

---

## 🚀 Instrucciones para ejecutar el notebook

### Prerequisitos

- Python **3.10** o superior
- pip actualizado (`pip install --upgrade pip`)

### 1. Clonar el repositorio

```bash
git clone https://github.com/tu-usuario/telecomx-churn.git
cd telecomx-churn
```

### 2. Crear entorno virtual (recomendado)

```bash
# Crear
python -m venv venv

# Activar en Linux / Mac
source venv/bin/activate

# Activar en Windows
venv\Scripts\activate
```

### 3. Instalar dependencias

```bash
pip install -r requirements_ml.txt
```

**Contenido de `requirements_ml.txt`:**

```
pandas>=2.0
numpy>=1.24
matplotlib>=3.7
seaborn>=0.13
scikit-learn>=1.3
requests>=2.31
jupyter>=1.0
```

O instalación manual:

```bash
pip install pandas numpy matplotlib seaborn scikit-learn requests jupyter
```

### 4. Lanzar Jupyter

```bash
jupyter notebook TelecomX_ML.ipynb
```

### 5. Ejecutar en orden

```
Kernel → Restart & Run All
```

> ⚠️ **Requiere conexión a internet** únicamente en la celda de la Sección 2 (carga de datos desde la API de GitHub). El resto del notebook funciona de forma local.

### 6. Cargar el dataset ya tratado (opcional)

Si ya ejecutaste la Parte 1 y tienes el CSV limpio, puedes saltarte la extracción y cargar directamente:

```python
import pandas as pd

# Cargar dataset preprocesado de la Parte 1
df = pd.read_csv('TelecomX_Clean.csv')

# O cargar el scoring ya generado
df_score = pd.read_csv('TelecomX_Scoring_Riesgo.csv')
```

---

## 📦 Dependencias completas del proyecto

| Librería | Versión mínima | Uso |
|----------|:--------------:|-----|
| `pandas` | 2.0 | Manipulación de datos |
| `numpy` | 1.24 | Operaciones numéricas |
| `matplotlib` | 3.7 | Visualizaciones |
| `seaborn` | 0.13 | Heatmaps y gráficos estadísticos |
| `scikit-learn` | 1.3 | Preprocesamiento, modelos y métricas |
| `requests` | 2.31 | Extracción desde API |
| `jupyter` | 1.0 | Entorno de ejecución del notebook |

---

## 🔮 Próximos pasos sugeridos

- [ ] **Optimización de hiperparámetros** con `GridSearchCV` o `RandomizedSearchCV`
- [ ] **Pipeline de scikit-learn** para encadenar preprocesamiento + modelo en un objeto reproducible
- [ ] **SHAP values** para explicabilidad a nivel de predicción individual
- [ ] **Ajuste del umbral de clasificación** según el costo de FP vs FN para el negocio
- [ ] **Despliegue como API REST** con FastAPI o Flask para scoring en tiempo real
- [ ] **Monitoreo de drift** para detectar degradación del modelo en producción

---

## 📂 Relación con la Parte 1

| Fase | Notebook | Descripción |
|------|----------|-------------|
| **Parte 1 — EDA** | `TelecomX_LATAM.ipynb` | Extracción, limpieza, análisis exploratorio e insights |
| **Parte 2 — ML** | `TelecomX_ML.ipynb` | Modelado predictivo, evaluación y scoring de clientes |

Ambos notebooks son independientes entre sí, pero se recomienda ejecutar la Parte 1 primero para comprender el contexto de los datos antes de abordar el modelado.

---

## 👤 Autor

Desarrollado como parte del **Challenge 2 — Data Science LATAM** de [Alura](https://www.aluracursos.com/).

---

*📅 Marzo 2026*
