# TFG — Análisis Predictivo de la Propensión a la Contratación de Depósitos Bancarios

Trabajo de Fin de Grado · Universidad de Santiago de Compostela · Junio 2026
Autor: Levi Daniel García León

---

## Qué resuelve

Un banco quiere priorizar a qué clientes llamar en una campaña de telemarketing de depósitos a plazo, **antes** de hacer ninguna llamada. Este proyecto entrena y compara 5 modelos de clasificación binaria sobre el dataset [Bank Marketing](https://archive.ics.uci.edu/dataset/222/bank+marketing) (UCI, 41.188 contactos de un banco portugués, 2008-2013) para producir un ranking de propensión a la contratación, y cuantifica de forma explícita el efecto de una variable con fuga de información (`duration`) que el propio dataset original advierte pero no mide.

## Resultados clave

- **ROC-AUC 0.818** con HistGradientBoosting en el escenario realista (sin `duration`) — mejor que los ~0.80 que reportan Moro et al. (2014) con sobremuestreo (SMOTE); aquí se alcanza sin sobremuestrear, solo con ponderación de clases.
- **Lift de 4.79x en el primer decil**: contactando únicamente al 10% de los clientes con mayor probabilidad estimada se captura el **47.95%** de todas las contrataciones reales del conjunto de test.
- Con solo el 20% de los clientes mejor puntuados se captura ya el 66.9% de las contrataciones.

<p align="center">
  <img src="reports/figures/interp_propensity_gains.png" alt="Curva de ganancias del modelo de propensión" width="600">
</p>

<p align="center">
  <img src="reports/figures/interp_permutation_importance_pre.png" alt="Importancia de variables por permutación — HistGradientBoosting" width="600">
</p>

## Diseño metodológico: dos escenarios, una fuga de información

La variable `duration` (duración de la llamada) es, con diferencia, el predictor más fuerte del dataset — y también el más engañoso: solo se conoce **después** de haber hecho la llamada, así que no puede usarse para decidir a quién llamar. Moro et al. (2014) ya avisaban de esto de forma cualitativa; este proyecto lo cuantifica entrenando **los mismos 5 modelos en dos escenarios idénticos salvo por esa columna**:

| Escenario | `duration` | Uso | ROC-AUC (HGB) |
|---|---|---|---|
| `pre_campaign` | excluida | Real: priorizar antes de llamar | **0.818** |
| `post_contact` | incluida | Solo para medir la fuga | 0.955 |

La diferencia de 0.14 en ROC-AUC entre ambos escenarios **es** la fuga de información, medida en lugar de solo advertida. El pipeline incluye una guarda explícita (`get_feature_columns`, con test dedicado) que lanza una excepción si `duration`, `y` o `target` llegan a las columnas de entrenamiento del escenario `pre_campaign` — ver [src/tfg_depositos/pipelines/modeling/nodes.py](src/tfg_depositos/pipelines/modeling/nodes.py).

Los 5 modelos comparados en ambos escenarios: `DummyClassifier` (baseline), `LogisticRegression`, `DecisionTree`, `RandomForest` y `HistGradientBoosting`, todos con `class_weight='balanced'` para compensar el desequilibrio de clases (11.27% positivos).

## Stack técnico

- **Python 3.11**
- **Kedro 0.19** — orquestación de 5 pipelines (`data_processing`, `modeling`, `interpretation`, `pca_svd`, `reporting`)
- **scikit-learn** — modelos, `ColumnTransformer`, PCA
- **pandas / numpy** — procesamiento de datos
- **matplotlib / seaborn** — visualización
- **pytest** — 101 tests automatizados (`tests/`)
- **Jupyter** — análisis exploratorio (`notebooks/`)

## Estructura del proyecto

```
├── conf/                    # Configuración de Kedro (catálogo, parámetros, logs)
├── data/                    # Datos del proyecto
│   └── 01_raw/              # Dataset crudo (bank-additional-full.csv, incluido)
├── docs/bibliography/       # Registro de referencias bibliográficas
├── notebooks/               # Análisis exploratorio (EDA en Jupyter)
├── reports/                 # Figuras y tablas generadas
├── src/tfg_depositos/       # Código fuente — pipelines de Kedro
└── tests/                   # 101 pruebas automáticas
```

> Los datos intermedios y los modelos entrenados (`data/02_intermediate/` a `data/06_models/`) no se incluyen por tamaño — se regeneran ejecutando el flujo de Kedro (ver más abajo). Las tablas de resultados finales (`data/08_reporting/*.csv`) sí se incluyen para que las cifras de este README sean verificables sin tener que re-ejecutar nada.

---

## Puesta en marcha

Funciona partiendo de un clon limpio del repositorio:

```bash
# 1. Crear y activar un entorno virtual con Python 3.11
py -3.11 -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # macOS/Linux

# 2. Instalar dependencias
python -m pip install -r requirements.txt

# 3. Instalar el paquete del proyecto en modo editable
python -m pip install -e .

# 4. Verificar el setup
python -m pytest tests/test_setup.py -v
```

**Python 3.11** es la versión con la que este proyecto se desarrolló y validó (fijada en `pyproject.toml`); no es un requisito impuesto por Kedro.

## Uso de Kedro

```bash
# Ver el catálogo de datasets disponibles
kedro catalog list

# Ejecutar el flujo completo (regenera datos, modelos, figuras y tablas;
# entrena 10 modelos sobre ~41k filas — tarda varios minutos)
kedro run

# Ejecutar un pipeline concreto
kedro run --pipeline data_processing
kedro run --pipeline modeling
```

## Pruebas

```bash
# Ejecutar las 101 pruebas
python -m pytest -v

# Con cobertura
python -m pytest --cov=tfg_depositos
```

---

## Memoria completa (PDF)

Para quien quiera profundizar más allá de este README: **[TFG_Levi_Daniel_Garcia_Leon.pdf](TFG_Levi_Daniel_Garcia_Leon.pdf)** — memoria completa del Trabajo de Fin de Grado (marco teórico, metodología detallada, resultados, discusión y limitaciones).

## Dataset y licencia

El código de este repositorio se distribuye bajo licencia MIT — ver [LICENSE](LICENSE).

El dataset incluido (`data/01_raw/bank-additional-full.csv`) es el **Bank Marketing Dataset** del UCI Machine Learning Repository, distribuido bajo licencia **CC BY 4.0**:

> S. Moro, P. Cortez y P. Rita. "A Data-Driven Approach to Predict the Success of Bank Telemarketing." *Decision Support Systems*, 62, 22–31, 2014.
