# Knowledge

## 1) ¿Qué es el dataset?
Este proyecto usa el **California Housing Dataset** (archivo `housing.csv`). Cada fila **no es una casa individual**, sino un **bloque censal** (un área geográfica pequeña). Por eso hay variables que parecen “de zona” y no “de una propiedad”.

### Variables principales del dataset
- **longitude / latitude**: ubicación aproximada del bloque.
- **housing_median_age**: antigüedad mediana de viviendas en el bloque.
- **total_rooms**: cantidad total de habitaciones en el bloque.
- **total_bedrooms**: total de dormitorios en el bloque.
- **population**: personas que viven en el bloque.
- **households**: número de hogares en el bloque.
- **median_income**: ingreso mediano del bloque (escala en decenas de miles).
- **ocean_proximity**: categoría de cercanía al océano (ej. INLAND, NEAR OCEAN, etc.).
- **median_house_value**: objetivo a predecir (valor mediano de vivienda del bloque).

> Nota: “population” y “households” son **agregados del bloque censal**, por eso tienen valores grandes.

---

## 2) Flujo general del modelo (paso a paso)

### Paso 1: Cargar datos
Se lee el archivo `housing.csv` con `pandas` y se guarda en `df_original`.

### Paso 2: Modelo auxiliar de zona (clasificación)
Se entrena un **K-Nearest Neighbors** con `latitude` y `longitude` para predecir `ocean_proximity`. Esto permite inferir la zona cuando el usuario hace clic en el mapa.

### Paso 3: Separación de datos
El dataset se divide en entrenamiento y prueba:
- Se hace un corte inicial (10%) para dejar datos aparte.
- Luego se vuelve a dividir para obtener conjunto de entrenamiento y prueba final.

### Paso 4: Separar variables
- **X (features)**: todas las columnas menos `median_house_value`.
- **y (target)**: `median_house_value`.

### Paso 5: Pipeline de preparación
Se crea un `ColumnTransformer` para procesar:
- **Numéricas**: imputación de faltantes (mediana) + escalado (`StandardScaler`).
- **Categoría**: `OneHotEncoder` para `ocean_proximity`.

### Paso 6: Entrenamiento del modelo
Se entrena una **red neuronal MLPRegressor** con:
- `hidden_layer_sizes=(100, 50)`
- `max_iter=5000`
- `random_state=42`

### Paso 7: Evaluación rápida
Se calculan métricas:
- **$R^2$** (bondad de ajuste)
- **RMSE** (error cuadrático medio)

### Paso 8: Importancia de variables
Se calcula **permutation_importance** para mostrar las 5 variables con mayor influencia en la predicción.

---

## 3) Lógica de la interfaz (GUI)

### Panel izquierdo
- Entradas numéricas del bloque: edad, habitaciones, población, hogares, ingreso, etc.
- Zona detectada automáticamente al hacer clic en el mapa.
- Botón para calcular el valor.
- Gráfico de importancia de variables.

### Panel derecho (mapa)
- Dibuja puntos del dataset para simular el contorno de California.
- Al hacer clic:
  - se capturan lat/lon
  - se predice la zona (ocean_proximity)
  - se muestra un marcador rojo

---

## 4) Predicción final
Con los datos ingresados + lat/lon + zona:
1. Se arma un `DataFrame`.
2. Se transforma con el pipeline.
3. Se predice el valor con la red neuronal.

---

## 5) Limitaciones importantes
- Las variables representan **zonas** y **promedios** de un bloque censal, no una casa específica.
- El modelo predice el **valor mediano** de un bloque, no el precio exacto de una propiedad.
- Para datos “reales” de casas individuales se necesitaría otro dataset.
