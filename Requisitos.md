# Requisitos

## Evaluación del proyecto vs. requisitos

### 1) ¿Qué quiere predecir?
**Sí es claro.** Se predice `median_house_value`.

**Código:**
- En [prediccion_casas.py](prediccion_casas.py), dentro de `train()` se define:
  - `X_train = X_train_full.drop("median_house_value", axis=1)`
  - `y_train = X_train_full["median_house_value"]`

---

### 2) Claridad del caso de estudio
**Sí cumple.** Dataset de viviendas de California (`housing.csv`) y una interfaz que lo presenta como predicción inmobiliaria.

**Código:**
- Carga de datos: [prediccion_casas.py](prediccion_casas.py)
- Título de la app: [prediccion_casas.py](prediccion_casas.py)

---

### 3) Variables utilizadas
**Sí están definidas.**
- Numéricas: detectadas automáticamente.
- Categórica: `ocean_proximity`.

**Código:**
- `num_attribs = list(X_train.select_dtypes(include=[np.number]).columns)`
- `cat_attribs = ["ocean_proximity"]`

---

### 4) “80% de las variables es obtener la información adecuada”
**Se cumple en preparación de datos.** Hay imputación, escalado y codificación.

**Código:**
- Imputación: `SimpleImputer(strategy="median")`
- Escalado: `StandardScaler()`
- One-hot: `OneHotEncoder(handle_unknown='ignore')`

---

### 5) Análisis exploratorio de datos / nulos / imputación
**Sí hay análisis de nulos e imputación.**

**Código:**
- Conteo nulos: `self.missing_counts = self.df_original.isna().sum()`
- Imputación: `SimpleImputer(strategy="median")`

---

### 6) ¿Se retiraron datos? ¿Criterio?
**No se eliminan filas.** Se imputa en lugar de descartar.

---

### 7) Método predictivo (no segmentación)
**Sí es predictivo.** Se usa un modelo de regresión (`MLPRegressor`).

**Código:**
- `self.model = MLPRegressor(hidden_layer_sizes=(100, 50), max_iter=5000, random_state=42)`

---

### 8) Parámetros del modelo
**Parámetros explícitos.**

**Código:**
- Capas ocultas: `(100, 50)`
- Iteraciones: `max_iter=5000`
- Semilla: `random_state=42`

---

### 9) Validación del modelo
**Sí hay evaluación.** Se reporta $R^2$ y RMSE.

**Código:**
- `self.r2 = r2_score(self.y_test, preds)`
- `self.rmse = np.sqrt(mean_squared_error(self.y_test, preds))`

---

### 10) KNN auxiliar (clasificación de zona)
Se usa KNN para inferir `ocean_proximity` a partir de lat/long.

**Código:**
- `self.ocean_model = KNeighborsClassifier(n_neighbors=3)`
- Accuracy calculada: `self.knn_accuracy = accuracy_score(...)`

---

## Comparación con otros .md

### Knowledge.md
- **Coincide** con: objetivo, variables, separación de datos, imputación, pipeline y métricas.
- **No contradice** Requisitos.md.

### README.md
- **Solo contiene instrucciones de ejecución**, no explica lógica ni requisitos. No hay contradicciones.

---

## Conclusión
El proyecto **sí cumple** con los requisitos solicitados y la información es **consistente** en [Knowledge.md](Knowledge.md) y [README.md](README.md). No se detectaron inconsistencias entre los archivos.
