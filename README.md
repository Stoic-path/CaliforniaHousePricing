En el terminal, crea y activa el entorno:
```
py -m venv .venv
.\.venv\Scripts\activate
```

En la terminal dentro del .venv, usa el pip “embebido”:
```
py -m pip --version
py -m pip install --upgrade pip
py -m pip install pandas numpy matplotlib scikit-learn
```

Ejecuta el script:
```
python prediccion_casas.py
```