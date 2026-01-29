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
from sklearn.neighbors import KNeighborsClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import r2_score, mean_squared_error

# --- 1. LÓGICA (BACKEND) ---
class HousingModel:
    def __init__(self):
        self.model = None
        self.ocean_model = None
        self.pipeline = None
        self.X_test = None
        self.y_test = None
        self.feature_names = None
        self.df_original = None

    def train(self):
        try:
            print("Cargando datos...")
            self.df_original = pd.read_csv('housing.csv')
            
            # --- Entrenar Clasificador Geográfico (Para detectar zona automáticamente) ---
            self.ocean_model = KNeighborsClassifier(n_neighbors=3)
            self.ocean_model.fit(
                self.df_original[['latitude', 'longitude']], 
                self.df_original['ocean_proximity']
            )

            # --- Preparar Datos de Precios ---
            data_work, _ = train_test_split(self.df_original, test_size=0.10, random_state=42)
            X_train_full, X_test_full = train_test_split(data_work, test_size=2/9, random_state=42)
            
            X_train = X_train_full.drop("median_house_value", axis=1)
            y_train = X_train_full["median_house_value"]
            self.X_test = X_test_full.drop("median_house_value", axis=1)
            self.y_test = X_test_full["median_house_value"]

            # Pipeline
            num_attribs = list(X_train.select_dtypes(include=[np.number]).columns)
            cat_attribs = ["ocean_proximity"]

            num_pipeline = Pipeline([
                ('imputer', SimpleImputer(strategy="median")),
                ('std_scaler', StandardScaler()),
            ])

            self.pipeline = ColumnTransformer([
                ("num", num_pipeline, num_attribs),
                ("cat", OneHotEncoder(handle_unknown='ignore'), cat_attribs),
            ])

            # Entrenar
            X_train_prepared = self.pipeline.fit_transform(X_train)
            
            print("Entrenando Red Neuronal (paciencia, esto toma unos segundos)...")
            # AUMENTADO a 5000 iteraciones para evitar ConvergenceWarning
            self.model = MLPRegressor(hidden_layer_sizes=(100, 50), max_iter=5000, random_state=42)
            self.model.fit(X_train_prepared, y_train)
            
            # Guardar nombres de features
            cat_encoder = self.pipeline.named_transformers_["cat"]
            cat_one_hot = list(cat_encoder.get_feature_names_out(cat_attribs))
            clean_cat = [name.replace("ocean_proximity_", "") for name in cat_one_hot]
            self.feature_names = num_attribs + clean_cat

            # Métricas rápidas
            X_test_prepared = self.pipeline.transform(self.X_test)
            preds = self.model.predict(X_test_prepared)
            r2 = r2_score(self.y_test, preds)
            rmse = np.sqrt(mean_squared_error(self.y_test, preds))
            
            return r2, rmse

        except Exception as e:
            messagebox.showerror("Error", str(e))
            return 0, 0

    def predict_ocean(self, lat, lon):
        return self.ocean_model.predict([[lat, lon]])[0]

    def predict_price(self, input_data):
        input_df = pd.DataFrame([input_data])
        input_prepared = self.pipeline.transform(input_df)
        return self.model.predict(input_prepared)[0]

    def get_importance(self):
        X_test_prepared = self.pipeline.transform(self.X_test)
        result = permutation_importance(self.model, X_test_prepared, self.y_test, n_repeats=5, random_state=42)
        return result.importances_mean

# --- 2. INTERFAZ GRÁFICA (FRONTEND) ---
class App(tk.Tk):
    def __init__(self, logic):
        super().__init__()
        self.logic = logic
        self.title("Sistema de Predicción Inmobiliaria - California AI")
        self.geometry("1200x800")
        
        # Iniciar entrenamiento
        r2, rmse = self.logic.train()
        
        # --- Layout Principal ---
        
        # CORRECCIÓN AQUÍ: Definimos el ancho en el Frame, no en el pack()
        left_panel = ttk.Frame(self, padding=15, width=450)
        # pack_propagate(False) fuerza a que el panel respete el ancho de 450px
        left_panel.pack_propagate(False) 
        left_panel.pack(side=tk.LEFT, fill=tk.BOTH, expand=False)
        
        right_panel = ttk.Frame(self, padding=5)
        right_panel.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)

        # === CONTENIDO IZQUIERDO ===
        ttk.Label(left_panel, text="Panel de Control", font=("Helvetica", 16, "bold")).pack(pady=(0, 5))
        ttk.Label(left_panel, text=f"Precisión Modelo: {r2:.1%}", foreground="green").pack()

        # 1. Inputs Numéricos
        input_frame = ttk.LabelFrame(left_panel, text="Datos de la Propiedad", padding=10)
        input_frame.pack(fill=tk.X, pady=10)

        self.inputs = {}
        fields = [
            ("Antigüedad", "housing_median_age", 15),
            ("Total Habitaciones", "total_rooms", 2500),
            ("Total Dormitorios", "total_bedrooms", 450),
            ("Población", "population", 1200),
            ("Hogares", "households", 400),
            ("Ingreso (x10k)", "median_income", 4.5)
        ]
        
        for i, (txt, col, val) in enumerate(fields):
            lbl = ttk.Label(input_frame, text=txt)
            lbl.grid(row=i, column=0, sticky="w", pady=2)
            entry = ttk.Entry(input_frame, width=10)
            entry.insert(0, str(val))
            entry.grid(row=i, column=1, sticky="e", pady=2)
            self.inputs[col] = entry

        # 2. Ubicación Detectada
        loc_frame = ttk.LabelFrame(left_panel, text="Geolocalización", padding=10)
        loc_frame.pack(fill=tk.X, pady=5)
        
        self.lat_var = tk.StringVar(value="---")
        self.lon_var = tk.StringVar(value="---")
        self.zone_var = tk.StringVar(value="Seleccione en el mapa")
        
        ttk.Label(loc_frame, text="Lat:").grid(row=0, column=0)
        ttk.Label(loc_frame, textvariable=self.lat_var, font=("Arial", 9, "bold")).grid(row=0, column=1, padx=5)
        ttk.Label(loc_frame, text="Lon:").grid(row=0, column=2)
        ttk.Label(loc_frame, textvariable=self.lon_var, font=("Arial", 9, "bold")).grid(row=0, column=3, padx=5)
        
        ttk.Label(loc_frame, text="Zona:").grid(row=1, column=0, pady=5)
        ttk.Label(loc_frame, textvariable=self.zone_var, foreground="blue", font=("Arial", 10, "bold")).grid(row=1, column=1, columnspan=3, sticky="w")

        # 3. Botón y Resultado
        btn = ttk.Button(left_panel, text="CALCULAR VALOR", command=self.on_predict)
        btn.pack(fill=tk.X, pady=10)
        
        self.lbl_result = ttk.Label(left_panel, text="$ 0.00", font=("Helvetica", 22, "bold"), foreground="#333")
        self.lbl_result.pack(pady=5)

        # 4. Gráfico de Importancia (EMBEDIDO)
        ttk.Separator(left_panel, orient='horizontal').pack(fill='x', pady=10)
        ttk.Label(left_panel, text="Factores de Influencia (Top 5)", font=("Arial", 10, "bold")).pack()
        
        self.setup_importance_chart(left_panel)

        # === CONTENIDO DERECHO (MAPA) ===
        self.setup_map(right_panel)

    def setup_importance_chart(self, parent):
        # Calculamos importancia una vez
        imps = self.logic.get_importance()
        names = np.array(self.logic.feature_names)
        
        # Top 5
        indices = np.argsort(imps)[-5:] # Los 5 más grandes
        top_names = names[indices]
        top_vals = imps[indices]

        # Figura pequeña
        fig, ax = plt.subplots(figsize=(4, 2.5), dpi=100)
        ax.barh(top_names, top_vals, color='#66c2a5')
        ax.set_title("¿Qué variables pesan más?", fontsize=8)
        ax.tick_params(axis='both', which='major', labelsize=7)
        fig.tight_layout()

        canvas = FigureCanvasTkAgg(fig, master=parent)
        canvas.draw()
        canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

    def setup_map(self, parent):
        fig, ax = plt.subplots(figsize=(6, 8))
        
        # 1. Estilo Océano
        ax.set_facecolor('#a6cee3') # Azul mar suave
        
        # 2. Dibujar California (Tierra Sólida)
        # Usamos scatter denso para simular el mapa
        ax.scatter(
            self.logic.df_original['longitude'], 
            self.logic.df_original['latitude'], 
            c='#fdbf6f', # Color tierra
            s=4, 
            alpha=1,
            edgecolors='none'
        )
        
        # 3. Contexto (Texto de Estados Vecinos)
        # Estas coordenadas son relativas al mapa para simular la ubicación
        props = dict(boxstyle='round', facecolor='white', alpha=0.5)
        ax.text(-120.0, 42.5, "OREGON", fontsize=10, fontweight='bold', color='#555')
        ax.text(-116.0, 39.0, "NEVADA", fontsize=10, fontweight='bold', color='#555')
        ax.text(-113.5, 34.0, "ARIZONA", fontsize=10, fontweight='bold', color='#555')
        ax.text(-125.5, 35.0, "OCEANO PACIFICO", fontsize=12, fontstyle='italic', color='#1f78b4')

        # Ajustar límites para encuadrar todo
        ax.set_xlim(-126, -113)
        ax.set_ylim(32, 43)
        ax.set_title("Seleccione Ubicación en el Mapa", fontsize=12)
        ax.axis('off') # Look limpio

        canvas = FigureCanvasTkAgg(fig, master=parent)
        canvas.draw()
        canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        
        canvas.mpl_connect("button_press_event", self.on_map_click)
        self.ax = ax
        self.canvas = canvas
        self.marker = None

    def on_map_click(self, event):
        if event.inaxes:
            lat, lon = event.ydata, event.xdata
            
            self.lat_var.set(f"{lat:.2f}")
            self.lon_var.set(f"{lon:.2f}")
            
            # Detectar zona
            zone = self.logic.predict_ocean(lat, lon)
            self.zone_var.set(zone)
            
            # Dibujar marcador
            if self.marker: self.marker.remove()
            self.marker, = self.ax.plot(lon, lat, marker='o', color='red', markeredgecolor='white', markersize=10, markeredgewidth=2)
            self.canvas.draw()

    def on_predict(self):
        try:
            if self.lat_var.get() == "---":
                raise ValueError("Por favor, haz clic en el mapa para ubicar la casa.")
                
            data = {}
            data['longitude'] = float(self.lon_var.get())
            data['latitude'] = float(self.lat_var.get())
            
            for k, entry in self.inputs.items():
                data[k] = float(entry.get())
            
            data['ocean_proximity'] = self.zone_var.get()
            
            price = self.logic.predict_price(data)
            self.lbl_result.config(text=f"$ {price:,.2f}")
            
        except ValueError:
            messagebox.showwarning("Atención", "Revisa que todos los campos numéricos estén llenos.")

if __name__ == "__main__":
    logic = HousingModel()
    app = App(logic)
    app.mainloop()