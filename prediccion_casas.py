import pandas as pd
import numpy as np
import tkinter as tk
from tkinter import ttk, messagebox
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.neural_network import MLPRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.neighbors import KNeighborsClassifier, NearestNeighbors
from sklearn.inspection import permutation_importance
from sklearn.metrics import r2_score, mean_squared_error, accuracy_score

# --- 1. LÓGICA (BACKEND) ---
class HousingModel:
    def __init__(self):
        self.model_nn = None
        self.model_rf = None # Nuevo modelo Random Forest
        self.ocean_model = None
        self.geo_validator = None # Validador de ubicación
        self.pipeline = None
        self.X_test = None
        self.y_test = None
        self.feature_names = None
        self.df_original = None
        
        # Métricas
        self.metrics = {"nn": {}, "rf": {}}
        self.missing_counts = None
        self.split_sizes = None
        self.num_attribs = None
        self.cat_attribs = None

    def train(self):
        try:
            print("Cargando datos...")
            self.df_original = pd.read_csv('housing.csv')
            self.missing_counts = self.df_original.isna().sum().sort_values(ascending=False)

            # --- 1. Validador Geográfico (Restricción Estricta) ---
            # Memoriza dónde hay casas. Si te alejas mucho, es inválido.
            self.geo_validator = NearestNeighbors(n_neighbors=1)
            self.geo_validator.fit(self.df_original[['latitude', 'longitude']])

            # --- 2. Clasificador de Zona (Océano) ---
            self.ocean_model = KNeighborsClassifier(n_neighbors=3)
            X_geo = self.df_original[['latitude', 'longitude']]
            y_geo = self.df_original['ocean_proximity']
            self.ocean_model.fit(X_geo, y_geo)
            self.metrics["knn_acc"] = accuracy_score(y_geo, self.ocean_model.predict(X_geo))

            # --- 3. Preparación de Datos ---
            data_work, _ = train_test_split(self.df_original, test_size=0.10, random_state=42)
            X_train_full, X_test_full = train_test_split(data_work, test_size=2/9, random_state=42)
            
            self.split_sizes = {
                "train": len(X_train_full), "test": len(X_test_full), 
                "held_out": len(self.df_original) - len(data_work)
            }

            X_train = X_train_full.drop("median_house_value", axis=1)
            y_train = X_train_full["median_house_value"]
            self.X_test = X_test_full.drop("median_house_value", axis=1)
            self.y_test = X_test_full["median_house_value"]

            # Pipeline
            self.num_attribs = list(X_train.select_dtypes(include=[np.number]).columns)
            self.cat_attribs = ["ocean_proximity"]

            num_pipeline = Pipeline([
                ('imputer', SimpleImputer(strategy="median")),
                ('std_scaler', StandardScaler()),
            ])

            self.pipeline = ColumnTransformer([
                ("num", num_pipeline, self.num_attribs),
                ("cat", OneHotEncoder(handle_unknown='ignore'), self.cat_attribs),
            ])

            X_train_prepared = self.pipeline.fit_transform(X_train)
            
            # --- 4. Entrenar MODELO 1: Red Neuronal ---
            print("Entrenando Red Neuronal (MLP)...")
            self.model_nn = MLPRegressor(hidden_layer_sizes=(100, 50), max_iter=2000, random_state=42)
            self.model_nn.fit(X_train_prepared, y_train)

            # --- 5. Entrenar MODELO 2: Random Forest (Alternativo) ---
            print("Entrenando Random Forest...")
            self.model_rf = RandomForestRegressor(n_estimators=50, random_state=42)
            self.model_rf.fit(X_train_prepared, y_train)
            
            # Guardar nombres de features
            cat_encoder = self.pipeline.named_transformers_["cat"]
            cat_one_hot = list(cat_encoder.get_feature_names_out(self.cat_attribs))
            clean_cat = [name.replace("ocean_proximity_", "") for name in cat_one_hot]
            self.feature_names = self.num_attribs + clean_cat

            # Calcular Métricas para ambos
            X_test_prepared = self.pipeline.transform(self.X_test)
            
            # NN Metrics
            preds_nn = self.model_nn.predict(X_test_prepared)
            self.metrics["nn"]["r2"] = r2_score(self.y_test, preds_nn)
            self.metrics["nn"]["rmse"] = np.sqrt(mean_squared_error(self.y_test, preds_nn))
            
            # RF Metrics
            preds_rf = self.model_rf.predict(X_test_prepared)
            self.metrics["rf"]["r2"] = r2_score(self.y_test, preds_rf)
            self.metrics["rf"]["rmse"] = np.sqrt(mean_squared_error(self.y_test, preds_rf))

            return True

        except Exception as e:
            messagebox.showerror("Error de Entrenamiento", str(e))
            return False

    def validate_location(self, lat, lon):
        # Verifica si la coordenada está cerca de datos reales (< 0.15 grados aprox 15km)
        dist, _ = self.geo_validator.kneighbors([[lat, lon]])
        return dist[0][0] < 0.15

    def predict_ocean(self, lat, lon):
        return self.ocean_model.predict([[lat, lon]])[0]

    def predict_price(self, input_data, model_type="nn"):
        input_df = pd.DataFrame([input_data])
        input_prepared = self.pipeline.transform(input_df)
        if model_type == "rf":
            return self.model_rf.predict(input_prepared)[0]
        else:
            return self.model_nn.predict(input_prepared)[0]

    def get_importance(self, model_type="nn"):
        X_test_prepared = self.pipeline.transform(self.X_test)
        model = self.model_rf if model_type == "rf" else self.model_nn
        result = permutation_importance(model, X_test_prepared, self.y_test, n_repeats=5, random_state=42)
        return result.importances_mean

# --- 2. INTERFAZ GRÁFICA (FRONTEND) ---
class App(tk.Tk):
    def __init__(self, logic):
        super().__init__()
        self.logic = logic
        self.title("Sistema de Valuación Inmobiliaria (Comparativo AI)")
        self.geometry("1200x850")
        
        # Iniciar entrenamiento
        self.logic.train()

        # Notebook (Pestañas)
        self.notebook = ttk.Notebook(self)
        self.notebook.pack(fill=tk.BOTH, expand=True)

        # Crear Pestaña 1: Red Neuronal
        self.tab_nn = ttk.Frame(self.notebook)
        self.notebook.add(self.tab_nn, text="🤖 Red Neuronal (Principal)")
        self.crear_interfaz_prediccion(self.tab_nn, model_type="nn", title="Predicción con Red Neuronal")

        # Crear Pestaña 2: Random Forest
        self.tab_rf = ttk.Frame(self.notebook)
        self.notebook.add(self.tab_rf, text="🌲 Random Forest (Alternativo)")
        self.crear_interfaz_prediccion(self.tab_rf, model_type="rf", title="Predicción con Random Forest")

        # Crear Pestaña 3: Resultados detallados
        self.tab_results = ttk.Frame(self.notebook)
        self.notebook.add(self.tab_results, text="📊 Análisis de Datos")
        self.setup_results_page(self.tab_results)

    def crear_interfaz_prediccion(self, parent, model_type, title):
        """Crea una interfaz completa de predicción (Formulario + Mapa)"""
        
        # Layout dividido
        left_panel = ttk.Frame(parent, padding=15, width=450)
        left_panel.pack_propagate(False)
        left_panel.pack(side=tk.LEFT, fill=tk.BOTH, expand=False)
        
        right_panel = ttk.Frame(parent, padding=5)
        right_panel.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)

        # --- PANEL IZQUIERDO ---
        ttk.Label(left_panel, text=title, font=("Helvetica", 14, "bold")).pack(pady=(0, 5))
        
        # Métricas específicas de este modelo
        r2 = self.logic.metrics[model_type]["r2"]
        rmse = self.logic.metrics[model_type]["rmse"]
        color = "green" if r2 > 0.7 else "#555"
        ttk.Label(left_panel, text=f"Precisión Global (R²): {r2:.1%} | Error (RMSE): ${rmse:,.0f}", foreground=color).pack()

        # Formulario
        input_frame = ttk.LabelFrame(left_panel, text="Parámetros", padding=10)
        input_frame.pack(fill=tk.X, pady=10)

        # Diccionario para guardar referencias a los inputs de ESTA pestaña
        inputs = {}
        fields = [
            ("Antigüedad", "housing_median_age", 15),
            ("Habitaciones", "total_rooms", 2500),
            ("Dormitorios", "total_bedrooms", 450),
            ("Población", "population", 1200),
            ("Hogares", "households", 400),
            ("Ingreso (x10k)", "median_income", 4.5)
        ]
        
        for i, (txt, col, val) in enumerate(fields):
            ttk.Label(input_frame, text=txt).grid(row=i, column=0, sticky="w", pady=2)
            entry = ttk.Entry(input_frame, width=10)
            entry.insert(0, str(val))
            entry.grid(row=i, column=1, sticky="e", pady=2)
            inputs[col] = entry

        # Ubicación
        loc_frame = ttk.LabelFrame(left_panel, text="Geolocalización", padding=10)
        loc_frame.pack(fill=tk.X, pady=5)
        
        lat_var = tk.StringVar(value="---")
        lon_var = tk.StringVar(value="---")
        zone_var = tk.StringVar(value="Seleccione en mapa")
        
        ttk.Label(loc_frame, text="Lat:").grid(row=0, column=0)
        ttk.Label(loc_frame, textvariable=lat_var, font=("Arial", 9, "bold")).grid(row=0, column=1, padx=5)
        ttk.Label(loc_frame, text="Lon:").grid(row=0, column=2)
        ttk.Label(loc_frame, textvariable=lon_var, font=("Arial", 9, "bold")).grid(row=0, column=3, padx=5)
        ttk.Label(loc_frame, text="Zona:").grid(row=1, column=0, pady=5)
        lbl_zone = ttk.Label(loc_frame, textvariable=zone_var, foreground="blue", font=("Arial", 9, "bold"))
        lbl_zone.grid(row=1, column=1, columnspan=3, sticky="w")

        # Resultado
        lbl_result = ttk.Label(left_panel, text="$ 0.00", font=("Helvetica", 22, "bold"), foreground="#333")
        
        # Botón Predecir
        # Usamos lambda para capturar las variables locales de esta función
        btn_cmd = lambda: self.ejecutar_prediccion(inputs, lat_var, lon_var, zone_var, lbl_result, model_type)
        btn = ttk.Button(left_panel, text="CALCULAR VALOR", command=btn_cmd)
        btn.pack(fill=tk.X, pady=10)
        
        lbl_result.pack(pady=5)

        # Gráfico Importancia
        ttk.Separator(left_panel, orient='horizontal').pack(fill='x', pady=10)
        ttk.Label(left_panel, text="Variables más influyentes", font=("Arial", 9, "bold")).pack()
        self.setup_mini_importance(left_panel, model_type)

        # --- PANEL DERECHO (Mapa) ---
        self.setup_map(right_panel, lat_var, lon_var, zone_var, lbl_zone)

    def setup_mini_importance(self, parent, model_type):
        imps = self.logic.get_importance(model_type)
        names = np.array(self.logic.feature_names)
        indices = np.argsort(imps)[-5:] 
        
        fig, ax = plt.subplots(figsize=(4, 2), dpi=100)
        color = '#66c2a5' if model_type == "nn" else '#fc8d62'
        ax.barh(names[indices], imps[indices], color=color)
        ax.tick_params(labelsize=7)
        fig.tight_layout()

        canvas = FigureCanvasTkAgg(fig, master=parent)
        canvas.draw()
        canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

    def setup_map(self, parent, lat_var, lon_var, zone_var, lbl_zone):
        fig, ax = plt.subplots(figsize=(6, 8))
        ax.set_facecolor('#a6cee3') # Océano
        
        # Mapa base
        ax.scatter(self.logic.df_original['longitude'], self.logic.df_original['latitude'], 
                   c='#fdbf6f', s=3, alpha=0.8, edgecolors='none')
        
        # Textos guía
        ax.text(-120.0, 42.5, "OREGON", fontsize=9, color='#555')
        ax.text(-116.0, 39.0, "NEVADA", fontsize=9, color='#555')
        ax.text(-125.0, 34.0, "PACIFIC OCEAN", fontsize=10, fontstyle='italic', color='#1f78b4')
        ax.set_xlim(-126, -113)
        ax.set_ylim(32, 43)
        ax.axis('off')

        canvas = FigureCanvasTkAgg(fig, master=parent)
        canvas.draw()
        canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        
        # Callback del mapa
        def on_click(event):
            if event.inaxes:
                lat, lon = event.ydata, event.xdata
                
                # --- VALIDACIÓN ESTRICTA ---
                is_valid = self.logic.validate_location(lat, lon)
                
                # Limpiar marcadores viejos
                for line in ax.lines: line.remove()
                
                if not is_valid:
                    # Mostrar X roja y bloquear
                    ax.plot(lon, lat, marker='x', color='red', markersize=14, markeredgewidth=3)
                    lat_var.set("---")
                    lon_var.set("---")
                    zone_var.set("FUERA DE COBERTURA")
                    lbl_zone.config(foreground="red")
                else:
                    # Mostrar punto verde y permitir
                    ax.plot(lon, lat, marker='o', color='lime', markeredgecolor='black', markersize=10)
                    lat_var.set(f"{lat:.2f}")
                    lon_var.set(f"{lon:.2f}")
                    zone = self.logic.predict_ocean(lat, lon)
                    zone_var.set(zone)
                    lbl_zone.config(foreground="blue")
                
                canvas.draw()

        canvas.mpl_connect("button_press_event", on_click)

    def ejecutar_prediccion(self, inputs, lat_var, lon_var, zone_var, lbl_result, model_type):
        try:
            if lat_var.get() == "---":
                messagebox.showwarning("Error", "Selecciona una ubicación VÁLIDA en el mapa.")
                return

            data = {}
            data['longitude'] = float(lon_var.get())
            data['latitude'] = float(lat_var.get())
            for k, entry in inputs.items():
                data[k] = float(entry.get())
            data['ocean_proximity'] = zone_var.get()
            
            price = self.logic.predict_price(data, model_type)
            lbl_result.config(text=f"$ {price:,.2f}")
            
        except ValueError:
            messagebox.showwarning("Error", "Revisa que los campos numéricos sean correctos.")

    def setup_results_page(self, parent):
        # Mantenemos tu página de resultados original, es muy buena.
        # (Aquí va el código que ya tenías en setup_results_page, resumido para brevedad)
        # Solo añado la comparación de modelos
        ttk.Label(parent, text="Comparativa de Modelos", font=("Helvetica", 16, "bold")).pack(pady=10)
        
        frame = ttk.Frame(parent)
        frame.pack(fill=tk.X, padx=20)
        
        # Gráfico comparativo R2
        fig, ax = plt.subplots(figsize=(6, 4))
        models = ['Red Neuronal', 'Random Forest']
        scores = [self.logic.metrics['nn']['r2'], self.logic.metrics['rf']['r2']]
        
        bars = ax.bar(models, scores, color=['#1f77b4', '#2ca02c'])
        ax.set_ylim(0, 1)
        ax.set_ylabel('Precisión (R2 Score)')
        ax.set_title('¿Qué modelo es mejor?')
        
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                    f'{height:.1%}', ha='center', va='bottom')
            
        canvas = FigureCanvasTkAgg(fig, master=frame)
        canvas.draw()
        canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

if __name__ == "__main__":
    logic = HousingModel()
    app = App(logic)
    app.mainloop()