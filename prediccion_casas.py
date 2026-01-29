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
        self.model_rf = None
        self.ocean_model = None
        self.geo_validator = None
        self.pipeline = None
        self.X_test = None
        self.y_test = None
        self.feature_names = None
        self.df_original = None
        
        # Métricas y Cache
        self.metrics = {"nn": {}, "rf": {}}
        self.importances = {"nn": None, "rf": None} # Cache para no recalcular
        self.missing_counts = None
        self.split_sizes = None
        self.num_attribs = None
        self.cat_attribs = None

    def train(self):
        try:
            print("Cargando datos...")
            self.df_original = pd.read_csv('housing.csv')
            self.missing_counts = self.df_original.isna().sum().sort_values(ascending=False)

            # 1. Validador Geográfico
            self.geo_validator = NearestNeighbors(n_neighbors=1)
            self.geo_validator.fit(self.df_original[['latitude', 'longitude']])

            # 2. Clasificador de Zona
            self.ocean_model = KNeighborsClassifier(n_neighbors=3)
            X_geo = self.df_original[['latitude', 'longitude']]
            y_geo = self.df_original['ocean_proximity']
            self.ocean_model.fit(X_geo, y_geo)

            # 3. Preparación
            data_work, _ = train_test_split(self.df_original, test_size=0.10, random_state=42)
            X_train_full, X_test_full = train_test_split(data_work, test_size=2/9, random_state=42)
            
            self.split_sizes = {"train": len(X_train_full), "test": len(X_test_full)}

            X_train = X_train_full.drop("median_house_value", axis=1)
            y_train = X_train_full["median_house_value"]
            self.X_test = X_test_full.drop("median_house_value", axis=1)
            self.y_test = X_test_full["median_house_value"]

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
            
            # 4. Entrenar Modelos
            print("Entrenando Red Neuronal...")
            self.model_nn = MLPRegressor(hidden_layer_sizes=(100, 50), max_iter=2000, random_state=42)
            self.model_nn.fit(X_train_prepared, y_train)

            print("Entrenando Random Forest...")
            self.model_rf = RandomForestRegressor(n_estimators=50, random_state=42)
            self.model_rf.fit(X_train_prepared, y_train)
            
            # Nombres de features
            cat_encoder = self.pipeline.named_transformers_["cat"]
            cat_one_hot = list(cat_encoder.get_feature_names_out(self.cat_attribs))
            clean_cat = [name.replace("ocean_proximity_", "") for name in cat_one_hot]
            self.feature_names = self.num_attribs + clean_cat

            # Métricas
            X_test_prepared = self.pipeline.transform(self.X_test)
            
            preds_nn = self.model_nn.predict(X_test_prepared)
            self.metrics["nn"]["r2"] = r2_score(self.y_test, preds_nn)
            self.metrics["nn"]["rmse"] = np.sqrt(mean_squared_error(self.y_test, preds_nn))
            
            preds_rf = self.model_rf.predict(X_test_prepared)
            self.metrics["rf"]["r2"] = r2_score(self.y_test, preds_rf)
            self.metrics["rf"]["rmse"] = np.sqrt(mean_squared_error(self.y_test, preds_rf))

            return True

        except Exception as e:
            messagebox.showerror("Error", str(e))
            return False

    def validate_location(self, lat, lon):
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
        # Usamos caché para que no sea lento al cambiar de pestaña
        if self.importances[model_type] is not None:
            return self.importances[model_type]
            
        X_test_prepared = self.pipeline.transform(self.X_test)
        model = self.model_rf if model_type == "rf" else self.model_nn
        # n_repeats bajo para velocidad en la demo
        result = permutation_importance(model, X_test_prepared, self.y_test, n_repeats=3, random_state=42)
        
        self.importances[model_type] = result.importances_mean
        return result.importances_mean

# --- 2. INTERFAZ GRÁFICA (FRONTEND) ---
class App(tk.Tk):
    def __init__(self, logic):
        super().__init__()
        self.logic = logic
        self.title("Sistema de Valuación Inmobiliaria (Comparativo AI)")
        self.geometry("1300x850") # Un poco más ancho para las gráficas
        
        self.logic.train()

        self.notebook = ttk.Notebook(self)
        self.notebook.pack(fill=tk.BOTH, expand=True)

        # Pestañas
        self.tab_nn = ttk.Frame(self.notebook)
        self.notebook.add(self.tab_nn, text="🤖 Red Neuronal")
        self.crear_interfaz_prediccion(self.tab_nn, "nn", "Predicción Red Neuronal")

        self.tab_rf = ttk.Frame(self.notebook)
        self.notebook.add(self.tab_rf, text="🌲 Random Forest")
        self.crear_interfaz_prediccion(self.tab_rf, "rf", "Predicción Random Forest")

        self.tab_results = ttk.Frame(self.notebook)
        self.notebook.add(self.tab_results, text="📊 Análisis Comparativo")
        self.setup_results_page(self.tab_results)

    def crear_interfaz_prediccion(self, parent, model_type, title):
        left_panel = ttk.Frame(parent, padding=15, width=450)
        left_panel.pack_propagate(False)
        left_panel.pack(side=tk.LEFT, fill=tk.BOTH, expand=False)
        
        right_panel = ttk.Frame(parent, padding=5)
        right_panel.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)

        # Info del modelo
        ttk.Label(left_panel, text=title, font=("Helvetica", 14, "bold")).pack(pady=(0, 5))
        r2 = self.logic.metrics[model_type]["r2"]
        rmse = self.logic.metrics[model_type]["rmse"]
        color = "green" if r2 > 0.75 else "#D32F2F" # Rojo oscuro si es bajo
        ttk.Label(left_panel, text=f"R²: {r2:.1%} | Error Promedio: ${rmse:,.0f}", foreground=color, font=("Arial", 10)).pack()

        # Inputs
        input_frame = ttk.LabelFrame(left_panel, text="Parámetros", padding=10)
        input_frame.pack(fill=tk.X, pady=10)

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

        # Geo
        loc_frame = ttk.LabelFrame(left_panel, text="Geolocalización", padding=10)
        loc_frame.pack(fill=tk.X, pady=5)
        
        lat_var = tk.StringVar(value="---")
        lon_var = tk.StringVar(value="---")
        zone_var = tk.StringVar(value="Seleccione en mapa")
        
        ttk.Label(loc_frame, text="Lat:").grid(row=0, column=0)
        ttk.Label(loc_frame, textvariable=lat_var, font=("Arial", 9, "bold")).grid(row=0, column=1, padx=5)
        ttk.Label(loc_frame, text="Lon:").grid(row=0, column=2)
        ttk.Label(loc_frame, textvariable=lon_var, font=("Arial", 9, "bold")).grid(row=0, column=3, padx=5)
        lbl_zone = ttk.Label(loc_frame, textvariable=zone_var, foreground="blue", font=("Arial", 9, "bold"))
        lbl_zone.grid(row=1, column=1, columnspan=3, sticky="w", pady=(5,0))

        # Resultado
        lbl_result = ttk.Label(left_panel, text="$ 0.00", font=("Helvetica", 22, "bold"), foreground="#333")
        
        btn_cmd = lambda: self.ejecutar_prediccion(inputs, lat_var, lon_var, zone_var, lbl_result, model_type)
        ttk.Button(left_panel, text="CALCULAR VALOR", command=btn_cmd).pack(fill=tk.X, pady=10)
        lbl_result.pack(pady=5)

        # Mini gráfico importancia solo para esta pestaña
        ttk.Separator(left_panel, orient='horizontal').pack(fill='x', pady=10)
        ttk.Label(left_panel, text="Variables Clave (Este modelo)", font=("Arial", 8, "bold")).pack()
        self.setup_mini_importance(left_panel, model_type)

        # Mapa
        self.setup_map(right_panel, lat_var, lon_var, zone_var, lbl_zone)

    def setup_mini_importance(self, parent, model_type):
        imps = self.logic.get_importance(model_type)
        names = np.array(self.logic.feature_names)
        indices = np.argsort(imps)[-5:] 
        
        fig, ax = plt.subplots(figsize=(4, 2), dpi=100)
        color = '#1f77b4' if model_type == "nn" else '#2ca02c'
        ax.barh(names[indices], imps[indices], color=color)
        ax.tick_params(labelsize=6)
        plt.subplots_adjust(left=0.3, bottom=0.15, right=0.95, top=0.9)
        
        canvas = FigureCanvasTkAgg(fig, master=parent)
        canvas.draw()
        canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

    def setup_map(self, parent, lat_var, lon_var, zone_var, lbl_zone):
        fig, ax = plt.subplots(figsize=(6, 8))
        ax.set_facecolor('#a6cee3')
        
        ax.scatter(self.logic.df_original['longitude'], self.logic.df_original['latitude'], 
                   c='#fdbf6f', s=3, alpha=0.8, edgecolors='none')
        
        ax.text(-120.0, 42.5, "OREGON", fontsize=9, color='#555')
        ax.text(-116.0, 39.0, "NEVADA", fontsize=9, color='#555')
        ax.text(-125.0, 34.0, "PACIFIC OCEAN", fontsize=10, fontstyle='italic', color='#1f78b4')
        ax.set_xlim(-126, -113)
        ax.set_ylim(32, 43)
        ax.axis('off')

        canvas = FigureCanvasTkAgg(fig, master=parent)
        canvas.draw()
        canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        
        def on_click(event):
            if event.inaxes:
                lat, lon = event.ydata, event.xdata
                is_valid = self.logic.validate_location(lat, lon)
                
                for line in ax.lines: line.remove()
                
                if not is_valid:
                    ax.plot(lon, lat, marker='x', color='red', markersize=14, markeredgewidth=3)
                    lat_var.set("---"); lon_var.set("---")
                    zone_var.set("FUERA DE COBERTURA")
                    lbl_zone.config(foreground="red")
                else:
                    ax.plot(lon, lat, marker='o', color='lime', markeredgecolor='black', markersize=10)
                    lat_var.set(f"{lat:.2f}"); lon_var.set(f"{lon:.2f}")
                    zone_var.set(self.logic.predict_ocean(lat, lon))
                    lbl_zone.config(foreground="blue")
                canvas.draw()

        canvas.mpl_connect("button_press_event", on_click)

    def ejecutar_prediccion(self, inputs, lat_var, lon_var, zone_var, lbl_result, model_type):
        try:
            if lat_var.get() == "---":
                messagebox.showwarning("Error", "Selecciona una ubicación válida.")
                return

            data = {'longitude': float(lon_var.get()), 'latitude': float(lat_var.get())}
            for k, entry in inputs.items(): data[k] = float(entry.get())
            data['ocean_proximity'] = zone_var.get()
            
            price = self.logic.predict_price(data, model_type)
            lbl_result.config(text=f"$ {price:,.2f}")
        except ValueError:
            messagebox.showwarning("Error", "Revisa los campos numéricos.")

    def setup_results_page(self, parent):
        """Página de Análisis Avanzado"""
        
        # Título
        header = ttk.Frame(parent, padding=10)
        header.pack(fill=tk.X)
        ttk.Label(header, text="Diagnóstico: ¿Por qué gana el Random Forest?", font=("Helvetica", 16, "bold")).pack(side=tk.LEFT)

        # KPIs Rápidos
        kpi_frame = ttk.Frame(parent, padding=10)
        kpi_frame.pack(fill=tk.X)
        
        nn_score = self.logic.metrics['nn']['r2']
        rf_score = self.logic.metrics['rf']['r2']
        
        ttk.Label(kpi_frame, text=f"Red Neuronal: {nn_score:.1%}", font=("Arial", 12, "bold"), foreground="#1f77b4").pack(side=tk.LEFT, padx=20)
        ttk.Label(kpi_frame, text="VS", font=("Arial", 12)).pack(side=tk.LEFT)
        ttk.Label(kpi_frame, text=f"Random Forest: {rf_score:.1%}", font=("Arial", 12, "bold"), foreground="#2ca02c").pack(side=tk.LEFT, padx=20)

        # --- ÁREA DE GRÁFICOS (2 columnas) ---
        charts_frame = ttk.Frame(parent)
        charts_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=5)
        
        # Columna 1: Importancia de Variables (El "Peso")
        left_chart = ttk.LabelFrame(charts_frame, text="Duelo de Pesos: ¿Qué mira cada modelo?", padding=5)
        left_chart.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=5)
        
        self.plot_feature_comparison(left_chart)

        # Columna 2: Realidad vs Predicción (La "Dispersión")
        right_chart = ttk.LabelFrame(charts_frame, text="Realidad vs Predicción (Lo ideal es la línea punteada)", padding=5)
        right_chart.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True, padx=5)
        
        self.plot_actual_vs_predicted(right_chart)

        # Footer explicativo
        footer = ttk.Label(parent, text="Nota: Random Forest (Verde) se ajusta mejor a la diagonal porque entiende reglas 'cortantes' (ej: fronteras de barrios), mientras que la Red Neuronal trata de suavizar todo.", 
                          font=("Arial", 9, "italic"), padding=10, background="#f0f0f0")
        footer.pack(fill=tk.X, side=tk.BOTTOM)

    def plot_feature_comparison(self, parent):
        # Obtener importancias
        imp_nn = self.logic.get_importance("nn")
        imp_rf = self.logic.get_importance("rf")
        names = np.array(self.logic.feature_names)
        
        # Ordenar por importancia del RF (el ganador)
        indices = np.argsort(imp_rf)[-7:] # Top 7
        
        fig, ax = plt.subplots(figsize=(5, 4))
        y = np.arange(len(indices))
        width = 0.35
        
        # Barras dobles
        ax.barh(y - width/2, imp_nn[indices], width, label='Red Neuronal', color='#1f77b4', alpha=0.7)
        ax.barh(y + width/2, imp_rf[indices], width, label='Random Forest', color='#2ca02c', alpha=0.8)
        
        ax.set_yticks(y)
        ax.set_yticklabels(names[indices], fontsize=8)
        ax.set_xlabel("Nivel de Importancia")
        ax.legend()
        ax.grid(axis='x', linestyle='--', alpha=0.5)
        
        fig.tight_layout()
        canvas = FigureCanvasTkAgg(fig, master=parent)
        canvas.draw()
        canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

    def plot_actual_vs_predicted(self, parent):
        # Generar predicciones frescas para el gráfico
        X_test_prep = self.logic.pipeline.transform(self.logic.X_test)
        y_true = self.logic.y_test
        y_nn = self.logic.model_nn.predict(X_test_prep)
        y_rf = self.logic.model_rf.predict(X_test_prep)
        
        fig, ax = plt.subplots(figsize=(5, 4))
        
        # Scatter plots con transparencia
        ax.scatter(y_true, y_nn, alpha=0.3, s=10, color='#1f77b4', label='Red Neuronal')
        ax.scatter(y_true, y_rf, alpha=0.3, s=10, color='#2ca02c', label='Random Forest')
        
        # Línea diagonal perfecta
        lims = [0, 500000] # Limite de precios
        ax.plot(lims, lims, 'k--', alpha=0.75, zorder=0, label='Predicción Perfecta')
        
        ax.set_xlabel("Precio Real")
        ax.set_ylabel("Precio Predicho")
        ax.legend()
        ax.grid(True, linestyle='--', alpha=0.3)
        
        fig.tight_layout()
        canvas = FigureCanvasTkAgg(fig, master=parent)
        canvas.draw()
        canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

if __name__ == "__main__":
    logic = HousingModel()
    app = App(logic)
    app.mainloop()