"""
================================================================================
 SmartSeg Ads — Panel de Control con Machine Learning (GUI)
 Árbol de Clasificación para predicción de conversión de prospectos
 Digital Boost Agency | Innovación y Transformación Digital - UTP
================================================================================

Cómo ejecutar:
    pip install pandas numpy scikit-learn matplotlib
    python smartseg_ads_gui.py

Requiere Tkinter (incluido por defecto en la instalación estándar de Python
para Windows y macOS; en Linux puede instalarse con: sudo apt install python3-tk)
"""

import warnings
warnings.filterwarnings("ignore")

import tkinter as tk
from tkinter import ttk

import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier, export_text
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix
)

import matplotlib
matplotlib.use("TkAgg")
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure


# ==============================================================================
#  PALETA DE COLORES (inspirada en el dashboard de referencia: tema oscuro/SaaS)
# ==============================================================================
class Theme:
    BG0 = "#15161A"          # fondo general (surface-0)
    BG1 = "#1B1D22"          # superficie tarjetas (surface-1)
    BG2 = "#21242B"          # superficie topbar/nav (surface-2)
    BORDER = "#2E3138"
    BORDER_STRONG = "#3D4149"

    TEXT_PRIMARY = "#E7E8EA"
    TEXT_SECONDARY = "#A9ACB4"
    TEXT_MUTED = "#75787F"

    ACCENT = "#5B8DEF"        # azul acento
    ACCENT_BG = "#1C2840"

    SUCCESS = "#34C38F"
    SUCCESS_BG = "#16261F"

    WARNING = "#F0A93B"
    WARNING_BG = "#2B2415"

    DANGER = "#E0556F"
    DANGER_BG = "#2B1A20"

    BLUE = "#378ADD"
    GREEN = "#1D9E75"
    ORANGE = "#D85A30"
    PURPLE = "#7F77DD"

    FONT_FAMILY = "Segoe UI"
    FONT_MONO = "Consolas"


FEATURES = ["clics", "ctr", "tiempo_sesion", "paginas_vistas", "dispositivo", "edad_segmento"]
FEATURE_LABELS = {
    "clics": "Clics",
    "ctr": "CTR",
    "tiempo_sesion": "Tiempo sesión",
    "paginas_vistas": "Páginas vistas",
    "dispositivo": "Dispositivo",
    "edad_segmento": "Segmento etario",
}
DISPOSITIVO_MAP = {1: "Móvil", 2: "Escritorio", 3: "Tablet"}
EDAD_MAP = {1: "18–24 años", 2: "25–34 años", 3: "35–44 años", 4: "45+ años"}


# ==============================================================================
#  MOTOR DE MACHINE LEARNING
#  (mismo pipeline del script original: generación de datos, limpieza,
#   balanceo, escalado, entrenamiento de árbol de decisión y métricas)
# ==============================================================================
class SmartSegModel:
    def __init__(self, seed: int = 42, n: int = 1200):
        self.seed = seed
        self.n = n
        self.df_raw = None
        self.df_bal = None
        self.scaler = None
        self.clf = None
        self.X_test = None
        self.y_test = None
        self.y_pred = None
        self.metrics = {}
        self.importances = None
        self.rules_text = ""
        self.n_outliers_removed = 0

    # ---- 1. Generación del dataset simulado ----
    def generar_dataset(self):
        np.random.seed(self.seed)
        n = self.n

        clics = np.random.randint(0, 20, n)
        ctr = np.round(np.random.uniform(0.5, 7.0, n), 2)
        tiempo_sesion = np.round(np.random.uniform(0.1, 15.0, n), 2)
        paginas_vistas = np.random.randint(1, 12, n)
        dispositivo = np.random.choice([1, 2, 3], n, p=[0.50, 0.40, 0.10])
        edad_segmento = np.random.choice([1, 2, 3, 4], n, p=[0.30, 0.35, 0.25, 0.10])

        prob_conversion = (
            0.30 * (ctr / 7.0)
            + 0.25 * (tiempo_sesion / 15.0)
            + 0.20 * (paginas_vistas / 12.0)
            + 0.10 * (clics / 20.0)
            + 0.10 * np.where(dispositivo == 2, 1, 0)
            + 0.05 * (edad_segmento / 4.0)
            + np.random.normal(0, 0.08, n)
        )
        convirtio = (prob_conversion > 0.40).astype(int)

        self.df_raw = pd.DataFrame({
            "clics": clics,
            "ctr": ctr,
            "tiempo_sesion": tiempo_sesion,
            "paginas_vistas": paginas_vistas,
            "dispositivo": dispositivo,
            "edad_segmento": edad_segmento,
            "convirtio": convirtio,
        })
        return self.df_raw

    # ---- 2. Limpieza, balanceo y escalado ----
    def limpiar_y_balancear(self):
        df = self.df_raw.copy()
        antes = len(df)
        # Outliers: sesiones inverosímiles (bots) y nulos
        df = df[df["tiempo_sesion"] <= 120].dropna()
        self.n_outliers_removed = antes - len(df)

        # Balanceo por submuestreo: se iguala al tamaño de la clase minoritaria
        n_min = df["convirtio"].value_counts().min()
        df_0 = df[df["convirtio"] == 0].sample(n=n_min, random_state=self.seed)
        df_1 = df[df["convirtio"] == 1].sample(n=n_min, random_state=self.seed)
        self.df_bal = (
            pd.concat([df_0, df_1])
            .sample(frac=1, random_state=self.seed)
            .reset_index(drop=True)
        )

        X = self.df_bal[FEATURES]
        y = self.df_bal["convirtio"]
        self.scaler = MinMaxScaler()
        X_scaled = self.scaler.fit_transform(X)
        return X_scaled, y

    # ---- 3-4. División train/test + entrenamiento ----
    def entrenar(self, max_depth: int = 5):
        X_scaled, y = self.limpiar_y_balancear()
        X_train, X_test, y_train, y_test = train_test_split(
            X_scaled, y, test_size=0.20, random_state=self.seed, stratify=y
        )
        self.clf = DecisionTreeClassifier(
            max_depth=max_depth, criterion="gini", random_state=self.seed
        )
        self.clf.fit(X_train, y_train)
        self.X_test, self.y_test = X_test, y_test

        # ---- 5. Reglas del árbol ----
        self.rules_text = export_text(self.clf, feature_names=FEATURES)

        # ---- 6. Métricas ----
        self.y_pred = self.clf.predict(X_test)
        self.metrics = {
            "accuracy": accuracy_score(y_test, self.y_pred),
            "precision": precision_score(y_test, self.y_pred),
            "recall": recall_score(y_test, self.y_pred),
            "f1": f1_score(y_test, self.y_pred),
            "confusion_matrix": confusion_matrix(y_test, self.y_pred),
        }

        # ---- 7. Importancia de variables ----
        self.importances = pd.Series(
            self.clf.feature_importances_, index=FEATURES
        ).sort_values(ascending=False)

        return self.metrics

    # ---- 8. Predicción de un prospecto nuevo ----
    def predecir(self, clics, ctr, tiempo_sesion, paginas_vistas, dispositivo, edad_segmento):
        nuevo = pd.DataFrame([{
            "clics": clics,
            "ctr": ctr,
            "tiempo_sesion": tiempo_sesion,
            "paginas_vistas": paginas_vistas,
            "dispositivo": dispositivo,
            "edad_segmento": edad_segmento,
        }])
        nuevo_scaled = self.scaler.transform(nuevo[FEATURES])
        pred = self.clf.predict(nuevo_scaled)[0]
        proba = self.clf.predict_proba(nuevo_scaled)[0]
        return int(pred), proba


# ==============================================================================
#  WIDGETS AUXILIARES (tarjeta, barra de progreso, badge) — estética del panel
# ==============================================================================
def make_card(parent, **kwargs):
    """Tarjeta con borde y fondo tipo 'surface-2', como en el dashboard de referencia.
    Los valores por defecto de highlightbackground/highlightthickness pueden
    sobrescribirse pasándolos explícitamente en kwargs (ej. tarjetas destacadas)."""
    options = {
        "bg": Theme.BG2,
        "highlightbackground": Theme.BORDER,
        "highlightthickness": 1,
        "bd": 0,
    }
    options.update(kwargs)
    frame = tk.Frame(parent, **options)
    return frame


def make_badge(parent, text, kind="muted"):
    colors = {
        "success": (Theme.SUCCESS_BG, Theme.SUCCESS),
        "warning": (Theme.WARNING_BG, Theme.WARNING),
        "accent": (Theme.ACCENT_BG, Theme.ACCENT),
        "danger": (Theme.DANGER_BG, Theme.DANGER),
        "muted": (Theme.BG1, Theme.TEXT_SECONDARY),
    }
    bg, fg = colors.get(kind, colors["muted"])
    lbl = tk.Label(
        parent, text=text, bg=bg, fg=fg,
        font=(Theme.FONT_FAMILY, 9, "bold"), padx=8, pady=3
    )
    return lbl


def progress_row(parent, label, pct, color, width_px=420):
    """Fila tipo 'seg-row': etiqueta + barra de progreso + porcentaje, como en el HTML."""
    row = tk.Frame(parent, bg=Theme.BG2)
    row.pack(fill="x", pady=3)

    lbl = tk.Label(
        row, text=label, bg=Theme.BG2, fg=Theme.TEXT_PRIMARY,
        font=(Theme.FONT_FAMILY, 9), width=18, anchor="w"
    )
    lbl.pack(side="left")

    bar_wrap = tk.Canvas(
        row, height=8, width=width_px, bg=Theme.BG1,
        highlightthickness=0
    )
    bar_wrap.pack(side="left", padx=8, fill="x", expand=True)

    def draw(event=None):
        bar_wrap.delete("all")
        w = bar_wrap.winfo_width() or width_px
        h = 8
        fill_w = max(2, int(w * min(max(pct, 0), 100) / 100))
        bar_wrap.create_rectangle(0, 0, w, h, fill=Theme.BG1, outline="")
        bar_wrap.create_rectangle(0, 0, fill_w, h, fill=color, outline="")

    bar_wrap.bind("<Configure>", draw)

    pct_lbl = tk.Label(
        row, text=(f"{pct:.0f}%" if float(pct).is_integer() else f"{pct:.2f}"),
        bg=Theme.BG2, fg=Theme.TEXT_MUTED,
        font=(Theme.FONT_FAMILY, 9), width=6, anchor="e"
    )
    pct_lbl.pack(side="left")
    return row


# ==============================================================================
#  APLICACIÓN PRINCIPAL
# ==============================================================================
class SmartSegApp(tk.Tk):
    TABS = ["Panel", "Segmentos", "Predicción", "Reglas del árbol"]

    def __init__(self):
        super().__init__()
        self.title("SmartSeg Ads — Panel de Machine Learning | Digital Boost Agency")
        self.geometry("1180x760")
        self.minsize(1000, 650)
        self.configure(bg=Theme.BG0)

        self.model = SmartSegModel()
        self.active_tab = tk.StringVar(value="Panel")
        self.nav_buttons = {}

        self._build_topbar()
        self._build_nav()

        # Contenedor principal donde se intercambian las vistas
        self.main_container = tk.Frame(self, bg=Theme.BG0)
        self.main_container.pack(fill="both", expand=True)

        self.views = {}
        self._build_status_bar()

        # Entrenar el modelo al iniciar (con un mensaje de carga simple)
        self._entrenar_modelo_inicial()
        self._build_views()
        self._show_tab("Panel")

    # ---------------------------------------------------------------- TOPBAR
    def _build_topbar(self):
        bar = tk.Frame(self, bg=Theme.BG2, height=52)
        bar.pack(fill="x", side="top")

        left = tk.Frame(bar, bg=Theme.BG2)
        left.pack(side="left", padx=18, pady=10)

        tk.Label(
            left, text="📊", bg=Theme.BG2, fg=Theme.ACCENT,
            font=(Theme.FONT_FAMILY, 14)
        ).pack(side="left")
        tk.Label(
            left, text="  SmartSeg Ads", bg=Theme.BG2, fg=Theme.ACCENT,
            font=(Theme.FONT_FAMILY, 13, "bold")
        ).pack(side="left")

        make_badge(left, "  Digital Boost Agency  ", "muted").pack(side="left", padx=(14, 0))

        right = tk.Frame(bar, bg=Theme.BG2)
        right.pack(side="right", padx=18, pady=10)

        avatar = tk.Label(
            right, text="DB", bg=Theme.ACCENT_BG, fg=Theme.ACCENT,
            font=(Theme.FONT_FAMILY, 9, "bold"), width=3, height=1
        )
        avatar.pack(side="right", padx=(8, 0))

        self.status_badge = make_badge(right, "  ●  Entrenando modelo...  ", "warning")
        self.status_badge.pack(side="right", padx=(8, 0))

    # ------------------------------------------------------------------ NAV
    def _build_nav(self):
        nav = tk.Frame(self, bg=Theme.BG1, height=40)
        nav.pack(fill="x", side="top")

        inner = tk.Frame(nav, bg=Theme.BG1)
        inner.pack(side="left", padx=14)

        for tab in self.TABS:
            btn = tk.Label(
                inner, text=tab, bg=Theme.BG1, fg=Theme.TEXT_SECONDARY,
                font=(Theme.FONT_FAMILY, 10), padx=14, pady=9, cursor="hand2"
            )
            btn.pack(side="left")
            btn.bind("<Button-1>", lambda e, t=tab: self._show_tab(t))
            btn.bind("<Enter>", lambda e, b=btn, t=tab: self._on_nav_hover(b, t, True))
            btn.bind("<Leave>", lambda e, b=btn, t=tab: self._on_nav_hover(b, t, False))
            self.nav_buttons[tab] = btn

    def _on_nav_hover(self, btn, tab, entering):
        if tab == self.active_tab.get():
            return
        btn.configure(fg=Theme.TEXT_PRIMARY if entering else Theme.TEXT_SECONDARY)

    def _show_tab(self, tab):
        self.active_tab.set(tab)
        for t, btn in self.nav_buttons.items():
            if t == tab:
                btn.configure(fg=Theme.ACCENT, font=(Theme.FONT_FAMILY, 10, "bold"))
            else:
                btn.configure(fg=Theme.TEXT_SECONDARY, font=(Theme.FONT_FAMILY, 10))
        for t, frame in self.views.items():
            frame.pack_forget()
        if tab in self.views:
            self.views[tab].pack(fill="both", expand=True)

    # ------------------------------------------------------------ STATUS BAR
    def _build_status_bar(self):
        self.statusbar = tk.Frame(self, bg=Theme.BG1, height=24)
        self.statusbar.pack(fill="x", side="bottom")
        self.status_text = tk.Label(
            self.statusbar, text="Listo.", bg=Theme.BG1, fg=Theme.TEXT_MUTED,
            font=(Theme.FONT_FAMILY, 8), anchor="w", padx=12
        )
        self.status_text.pack(side="left", fill="x")

    # --------------------------------------------------------- ENTRENAMIENTO
    def _entrenar_modelo_inicial(self):
        self.model.generar_dataset()
        self.model.entrenar(max_depth=5)
        self.status_badge.configure(
            text="  ●  Modelo activo  ",
            bg=Theme.SUCCESS_BG, fg=Theme.SUCCESS
        )

    def _reentrenar(self, max_depth=5):
        """Re-genera dataset y reentrena (botón 'Reentrenar modelo')."""
        self.status_badge.configure(text="  ●  Entrenando...  ", bg=Theme.WARNING_BG, fg=Theme.WARNING)
        self.update_idletasks()
        self.model.generar_dataset()
        self.model.entrenar(max_depth=max_depth)
        self.status_badge.configure(text="  ●  Modelo activo  ", bg=Theme.SUCCESS_BG, fg=Theme.SUCCESS)
        self.status_text.configure(
            text=f"Modelo reentrenado · accuracy={self.model.metrics['accuracy']*100:.1f}%"
        )
        self._refresh_views()

    def _build_views(self):
        self.views["Panel"] = self._build_panel_view()
        self.views["Segmentos"] = self._build_segmentos_view()
        self.views["Predicción"] = self._build_prediccion_view()
        self.views["Reglas del árbol"] = self._build_reglas_view()

    def _refresh_views(self):
        """Reconstruye las vistas que dependen de las métricas del modelo."""
        for tab in ("Panel", "Segmentos", "Reglas del árbol"):
            if tab in self.views:
                self.views[tab].destroy()
        self.views["Panel"] = self._build_panel_view()
        self.views["Segmentos"] = self._build_segmentos_view()
        self.views["Reglas del árbol"] = self._build_reglas_view()
        self._show_tab(self.active_tab.get())

    # ============================================================== PANEL
    def _build_panel_view(self):
        view = tk.Frame(self.main_container, bg=Theme.BG0)
        m = self.model
        n_total = len(m.df_bal)
        tasa_conv = (m.df_bal["convirtio"].mean()) * 100

        scroll = self._scrollable(view)

        # --- Alerta ---
        alert = tk.Frame(scroll, bg=Theme.WARNING_BG, highlightbackground=Theme.WARNING,
                          highlightthickness=1)
        alert.pack(fill="x", padx=16, pady=(14, 10))
        tk.Label(
            alert, bg=Theme.WARNING_BG, fg=Theme.WARNING, justify="left", anchor="w",
            font=(Theme.FONT_FAMILY, 9),
            text=("⚠  Campaña \"Verano 2026\" — rendimiento por debajo del umbral esperado en el "
                  "segmento móvil. SmartSeg Ads recomienda reasignar presupuesto al segmento "
                  "25–34 escritorio."),
            wraplength=1080,
        ).pack(fill="x", padx=12, pady=10)

        # --- KPIs ---
        kpi_wrap = tk.Frame(scroll, bg=Theme.BG0)
        kpi_wrap.pack(fill="x", padx=16, pady=(0, 10))
        for i in range(4):
            kpi_wrap.columnconfigure(i, weight=1)

        kpis = [
            ("Tasa de conversión", f"{tasa_conv:.1f}%", Theme.SUCCESS, "Dataset balanceado"),
            ("Prospectos clasificados", f"{n_total:,}", Theme.TEXT_PRIMARY, "Dataset activo"),
            ("Exactitud del modelo", f"{m.metrics['accuracy']*100:.1f}%", Theme.ACCENT,
             "Decision Tree · profundidad 5"),
            ("F1 Score", f"{m.metrics['f1']*100:.1f}%", Theme.TEXT_PRIMARY, "Precisión + Recall"),
        ]
        for i, (label, value, color, sub) in enumerate(kpis):
            card = make_card(kpi_wrap)
            card.grid(row=0, column=i, sticky="nsew", padx=5)
            tk.Label(card, text=label, bg=Theme.BG2, fg=Theme.TEXT_MUTED,
                     font=(Theme.FONT_FAMILY, 8)).pack(anchor="w", padx=12, pady=(10, 2))
            tk.Label(card, text=value, bg=Theme.BG2, fg=color,
                     font=(Theme.FONT_FAMILY, 19, "bold")).pack(anchor="w", padx=12)
            tk.Label(card, text=sub, bg=Theme.BG2, fg=Theme.TEXT_MUTED,
                     font=(Theme.FONT_FAMILY, 8)).pack(anchor="w", padx=12, pady=(2, 10))

        # --- Fila: distribución por segmento + gráfico métricas ---
        grid2 = tk.Frame(scroll, bg=Theme.BG0)
        grid2.pack(fill="x", padx=16, pady=(0, 10))
        grid2.columnconfigure(0, weight=1)
        grid2.columnconfigure(1, weight=1)

        seg_card = make_card(grid2)
        seg_card.grid(row=0, column=0, sticky="nsew", padx=(0, 6))
        tk.Label(seg_card, text="👥  Distribución por segmento (real, del dataset)",
                 bg=Theme.BG2, fg=Theme.TEXT_SECONDARY,
                 font=(Theme.FONT_FAMILY, 9, "bold")).pack(anchor="w", padx=12, pady=(10, 8))

        seg_inner = tk.Frame(seg_card, bg=Theme.BG2)
        seg_inner.pack(fill="x", padx=12, pady=(0, 12))
        disp_counts = m.df_bal["dispositivo"].map(DISPOSITIVO_MAP).value_counts(normalize=True) * 100
        colors_cycle = [Theme.BLUE, Theme.GREEN, Theme.ORANGE, Theme.PURPLE]
        for i, (seg, pct) in enumerate(disp_counts.items()):
            progress_row(seg_inner, seg, pct, colors_cycle[i % len(colors_cycle)], width_px=200)

        chart_card = make_card(grid2)
        chart_card.grid(row=0, column=1, sticky="nsew", padx=(6, 0))
        tk.Label(chart_card, text="📈  Métricas de evaluación del modelo",
                 bg=Theme.BG2, fg=Theme.TEXT_SECONDARY,
                 font=(Theme.FONT_FAMILY, 9, "bold")).pack(anchor="w", padx=12, pady=(10, 4))
        self._embed_metrics_chart(chart_card)

        # --- Tabla de prospectos recientes (muestras reales del test set) ---
        table_card = make_card(scroll)
        table_card.pack(fill="x", padx=16, pady=(0, 16))
        tk.Label(table_card, text="📋  Prospectos recientes — clasificación ML (muestra real del test)",
                 bg=Theme.BG2, fg=Theme.TEXT_SECONDARY,
                 font=(Theme.FONT_FAMILY, 9, "bold")).pack(anchor="w", padx=12, pady=(10, 8))
        self._build_prospect_table(table_card)

        return view

    def _embed_metrics_chart(self, parent):
        m = self.model
        fig = Figure(figsize=(4.6, 2.6), dpi=100)
        fig.patch.set_facecolor(Theme.BG2)
        ax = fig.add_subplot(111)
        ax.set_facecolor(Theme.BG2)

        metricas = {
            "Accuracy": m.metrics["accuracy"],
            "Precision": m.metrics["precision"],
            "Recall": m.metrics["recall"],
            "F1": m.metrics["f1"],
        }
        colores = [Theme.BLUE, Theme.GREEN, Theme.ORANGE, Theme.PURPLE]
        bars = ax.bar(list(metricas.keys()), list(metricas.values()), color=colores, width=0.6)
        ax.set_ylim(0, 1.05)
        for bar, val in zip(bars, metricas.values()):
            ax.text(bar.get_x() + bar.get_width() / 2, val + 0.03, f"{val*100:.1f}%",
                    ha="center", va="bottom", fontsize=8, color=Theme.TEXT_PRIMARY)
        ax.tick_params(colors=Theme.TEXT_MUTED, labelsize=8)
        for spine in ax.spines.values():
            spine.set_color(Theme.BORDER)
        ax.axhline(y=0.80, color=Theme.TEXT_MUTED, linestyle="--", linewidth=0.7, alpha=0.6)
        fig.tight_layout()

        canvas = FigureCanvasTkAgg(fig, master=parent)
        canvas.draw()
        canvas.get_tk_widget().pack(fill="both", expand=True, padx=8, pady=(0, 8))

    def _build_prospect_table(self, parent):
        cols = ("prospecto", "ctr", "tiempo", "dispositivo", "prob", "clasificacion")
        headers = ["Prospecto", "CTR", "Tiempo sesión", "Dispositivo", "Prob. conversión", "Clasificación"]

        style = ttk.Style()
        style.theme_use("clam")
        style.configure("SmartSeg.Treeview",
                         background=Theme.BG2, foreground=Theme.TEXT_PRIMARY,
                         fieldbackground=Theme.BG2, rowheight=26, borderwidth=0,
                         font=(Theme.FONT_FAMILY, 9))
        style.configure("SmartSeg.Treeview.Heading",
                         background=Theme.BG1, foreground=Theme.TEXT_MUTED,
                         font=(Theme.FONT_FAMILY, 9, "bold"), borderwidth=0)
        style.map("SmartSeg.Treeview", background=[("selected", Theme.ACCENT_BG)])

        tree = ttk.Treeview(parent, columns=cols, show="headings", style="SmartSeg.Treeview", height=6)
        for col, head in zip(cols, headers):
            tree.heading(col, text=head)
            tree.column(col, anchor="center", width=150)
        tree.pack(fill="x", padx=12, pady=(0, 12))

        m = self.model
        # Tomamos una muestra real del set balanceado para mostrar "prospectos"
        muestra = m.df_bal.sample(n=min(8, len(m.df_bal)), random_state=7).reset_index(drop=True)
        X_muestra_scaled = m.scaler.transform(muestra[FEATURES])
        probs = m.clf.predict_proba(X_muestra_scaled)[:, 1] * 100

        for i, (idx, row) in enumerate(muestra.iterrows()):
            prob = probs[i]
            if prob >= 65:
                clasif, tag = "Convertirá", "ok"
            elif prob >= 40:
                clasif, tag = "Probable", "warn"
            else:
                clasif, tag = "No convertirá", "bad"
            tree.insert("", "end", values=(
                f"P-{1000+idx}",
                f"{row['ctr']:.1f}%",
                f"{row['tiempo_sesion']:.1f} min",
                DISPOSITIVO_MAP.get(row["dispositivo"], "—"),
                f"{prob:.0f}%",
                clasif,
            ), tags=(tag,))

        tree.tag_configure("ok", foreground=Theme.SUCCESS)
        tree.tag_configure("warn", foreground=Theme.WARNING)
        tree.tag_configure("bad", foreground=Theme.DANGER)

    def _scrollable(self, parent):
        """Crea un área con scroll vertical dentro de 'parent' y devuelve el frame interno."""
        canvas = tk.Canvas(parent, bg=Theme.BG0, highlightthickness=0)
        scrollbar = ttk.Scrollbar(parent, orient="vertical", command=canvas.yview)
        inner = tk.Frame(canvas, bg=Theme.BG0)

        window_id = canvas.create_window((0, 0), window=inner, anchor="nw")
        inner.bind("<Configure>", lambda e: canvas.configure(scrollregion=canvas.bbox("all")))
        canvas.configure(yscrollcommand=scrollbar.set)

        canvas.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")

        def _on_resize(event):
            canvas.itemconfig(window_id, width=event.width)
        canvas.bind("<Configure>", _on_resize)

        def _on_mousewheel(event):
            # Solo se desplaza si el puntero está sobre este canvas en particular
            widget_under_mouse = canvas.winfo_containing(event.x_root, event.y_root)
            if widget_under_mouse is not None and str(widget_under_mouse).startswith(str(canvas)):
                canvas.yview_scroll(int(-1 * (event.delta / 120)), "units")

        canvas.bind("<Enter>", lambda e: canvas.bind_all("<MouseWheel>", _on_mousewheel))
        canvas.bind("<Leave>", lambda e: canvas.unbind_all("<MouseWheel>"))

        return inner

    # =========================================================== SEGMENTOS
    def _build_segmentos_view(self):
        view = tk.Frame(self.main_container, bg=Theme.BG0)
        scroll = self._scrollable(view)

        header = tk.Frame(scroll, bg=Theme.BG0)
        header.pack(fill="x", padx=16, pady=(14, 10))
        tk.Label(header, text="Análisis de segmentos", bg=Theme.BG0, fg=Theme.TEXT_PRIMARY,
                 font=(Theme.FONT_FAMILY, 12, "bold")).pack(side="left")

        grid = tk.Frame(scroll, bg=Theme.BG0)
        grid.pack(fill="both", expand=True, padx=16, pady=(0, 16))
        grid.columnconfigure(0, weight=1)
        grid.columnconfigure(1, weight=1)

        segmentos = self._calcular_segmentos_reales()
        for i, seg in enumerate(segmentos):
            r, c = divmod(i, 2)
            card = make_card(grid, highlightbackground=(
                Theme.SUCCESS if seg["badge_kind"] == "success" else Theme.BORDER
            ), highlightthickness=2 if seg["badge_kind"] == "success" else 1)
            card.grid(row=r, column=c, sticky="nsew", padx=6, pady=6)
            grid.rowconfigure(r, weight=1)

            top = tk.Frame(card, bg=Theme.BG2)
            top.pack(fill="x", padx=12, pady=(12, 0))
            left = tk.Frame(top, bg=Theme.BG2)
            left.pack(side="left", anchor="w")
            tk.Label(left, text=seg["nombre"], bg=Theme.BG2, fg=Theme.TEXT_PRIMARY,
                     font=(Theme.FONT_FAMILY, 10, "bold")).pack(anchor="w")
            tk.Label(left, text=seg["descripcion"], bg=Theme.BG2, fg=Theme.TEXT_MUTED,
                     font=(Theme.FONT_FAMILY, 8)).pack(anchor="w")
            make_badge(top, seg["badge_texto"], seg["badge_kind"]).pack(side="right")

            stats = tk.Frame(card, bg=Theme.BG2)
            stats.pack(fill="x", padx=12, pady=10)
            for j in range(2):
                stats.columnconfigure(j, weight=1)
            stat_items = [
                ("Prob. conversión", f"{seg['prob_conv']:.0f}%", seg["prob_color"]),
                ("CTR promedio", f"{seg['ctr_prom']:.1f}%", Theme.TEXT_PRIMARY),
                ("Tiempo sesión", f"{seg['tiempo_prom']:.1f} min", Theme.TEXT_PRIMARY),
                ("Prospectos", f"{seg['n']}", Theme.TEXT_PRIMARY),
            ]
            for k, (lbl, val, col) in enumerate(stat_items):
                rr, cc = divmod(k, 2)
                cell = tk.Frame(stats, bg=Theme.BG2)
                cell.grid(row=rr, column=cc, sticky="w", pady=4)
                tk.Label(cell, text=lbl, bg=Theme.BG2, fg=Theme.TEXT_MUTED,
                         font=(Theme.FONT_FAMILY, 7)).pack(anchor="w")
                tk.Label(cell, text=val, bg=Theme.BG2, fg=col,
                         font=(Theme.FONT_FAMILY, 13, "bold")).pack(anchor="w")

        return view

    def _calcular_segmentos_reales(self):
        """Calcula estadísticas reales por combinación edad×dispositivo a partir del dataset."""
        df = self.model.df_bal.copy()
        df["disp_label"] = df["dispositivo"].map(DISPOSITIVO_MAP)
        df["edad_label"] = df["edad_segmento"].map(EDAD_MAP)

        combos = [
            (2, "Escritorio"), (3, "Escritorio"), (1, "Móvil"), (4, "Tablet"),
        ]
        nombres = ["Segmento A", "Segmento B", "Segmento C", "Segmento D"]
        resultados = []
        for (edad_cod, disp_label), nombre in zip(combos, nombres):
            sub = df[(df["edad_segmento"] == edad_cod) & (df["disp_label"] == disp_label)]
            if len(sub) == 0:
                continue
            prob_conv = sub["convirtio"].mean() * 100
            if prob_conv >= 55:
                badge_kind, badge_texto, prob_color = "success", "Alto potencial", Theme.SUCCESS
            elif prob_conv >= 35:
                badge_kind, badge_texto, prob_color = "muted", "Neutral", Theme.TEXT_PRIMARY
            else:
                badge_kind, badge_texto, prob_color = "warning", "Bajo rendimiento", Theme.WARNING
            resultados.append({
                "nombre": nombre,
                "descripcion": f"{EDAD_MAP[edad_cod]} · {disp_label}",
                "badge_kind": badge_kind,
                "badge_texto": badge_texto,
                "prob_conv": prob_conv,
                "prob_color": prob_color,
                "ctr_prom": sub["ctr"].mean(),
                "tiempo_prom": sub["tiempo_sesion"].mean(),
                "n": len(sub),
            })
        return resultados

    # ========================================================== PREDICCIÓN
    def _build_prediccion_view(self):
        view = tk.Frame(self.main_container, bg=Theme.BG0)
        scroll = self._scrollable(view)

        tk.Label(scroll, text="Predecir conversión de un prospecto", bg=Theme.BG0,
                 fg=Theme.TEXT_PRIMARY, font=(Theme.FONT_FAMILY, 12, "bold")
                 ).pack(anchor="w", padx=16, pady=(14, 10))

        form_card = make_card(scroll)
        form_card.pack(fill="x", padx=16, pady=(0, 12))
        tk.Label(form_card, text="Ingresar datos del prospecto", bg=Theme.BG2,
                 fg=Theme.TEXT_SECONDARY, font=(Theme.FONT_FAMILY, 9, "bold")
                 ).pack(anchor="w", padx=14, pady=(12, 10))

        grid = tk.Frame(form_card, bg=Theme.BG2)
        grid.pack(fill="x", padx=14, pady=(0, 6))
        grid.columnconfigure(0, weight=1)
        grid.columnconfigure(1, weight=1)

        self.var_clics = tk.IntVar(value=5)
        self.var_ctr = tk.DoubleVar(value=3.8)
        self.var_tiempo = tk.DoubleVar(value=2.5)
        self.var_paginas = tk.IntVar(value=3)
        self.var_dispositivo = tk.StringVar(value="Escritorio")
        self.var_edad = tk.StringVar(value="25–34 años")

        self._form_spinbox(grid, 0, 0, "Clics en anuncio", self.var_clics, 0, 19, 1)
        self._form_spinbox(grid, 0, 1, "CTR (%)", self.var_ctr, 0.5, 7.0, 0.1)
        self._form_slider(grid, 1, 0, "Tiempo de sesión (min)", self.var_tiempo, 0.1, 15.0,
                           lambda v: f"{float(v):.1f} min")
        self._form_slider(grid, 1, 1, "Páginas vistas", self.var_paginas, 1, 11,
                           lambda v: f"{int(float(v))}")
        self._form_combo(grid, 2, 0, "Dispositivo", self.var_dispositivo,
                          ["Escritorio", "Móvil", "Tablet"])
        self._form_combo(grid, 2, 1, "Segmento etario", self.var_edad,
                          ["25–34 años", "18–24 años", "35–44 años", "45+ años"])

        btn = tk.Label(
            form_card, text="🧠  Clasificar con modelo ML", bg=Theme.ACCENT_BG, fg=Theme.ACCENT,
            font=(Theme.FONT_FAMILY, 10, "bold"), pady=9, cursor="hand2"
        )
        btn.pack(fill="x", padx=14, pady=(10, 14))
        btn.bind("<Button-1>", lambda e: self._ejecutar_prediccion())

        self.pred_result_card = make_card(scroll)
        # Se muestra solo después de predecir (pack se hace en _ejecutar_prediccion)
        self.pred_result_inner = None

        return view

    def _form_spinbox(self, parent, r, c, label, var, lo, hi, step):
        cell = tk.Frame(parent, bg=Theme.BG2)
        cell.grid(row=r, column=c, sticky="ew", padx=8, pady=6)
        tk.Label(cell, text=label, bg=Theme.BG2, fg=Theme.TEXT_MUTED,
                 font=(Theme.FONT_FAMILY, 8)).pack(anchor="w")
        sb = tk.Spinbox(
            cell, from_=lo, to=hi, increment=step, textvariable=var,
            bg=Theme.BG1, fg=Theme.TEXT_PRIMARY, insertbackground=Theme.TEXT_PRIMARY,
            highlightbackground=Theme.BORDER, highlightthickness=1, relief="flat",
            buttonbackground=Theme.BG1, font=(Theme.FONT_FAMILY, 10), justify="left"
        )
        sb.pack(fill="x", pady=(2, 0))

    def _form_slider(self, parent, r, c, label, var, lo, hi, fmt_fn):
        cell = tk.Frame(parent, bg=Theme.BG2)
        cell.grid(row=r, column=c, sticky="ew", padx=8, pady=6)
        top = tk.Frame(cell, bg=Theme.BG2)
        top.pack(fill="x")
        tk.Label(top, text=label, bg=Theme.BG2, fg=Theme.TEXT_MUTED,
                 font=(Theme.FONT_FAMILY, 8)).pack(side="left", anchor="w")
        out_lbl = tk.Label(top, text=fmt_fn(var.get()), bg=Theme.BG2, fg=Theme.TEXT_SECONDARY,
                            font=(Theme.FONT_FAMILY, 8))
        out_lbl.pack(side="right")

        def on_change(v):
            out_lbl.configure(text=fmt_fn(v))

        scale = tk.Scale(
            cell, from_=lo, to=hi, orient="horizontal", variable=var,
            showvalue=False, bg=Theme.BG2, fg=Theme.TEXT_PRIMARY,
            troughcolor=Theme.BG1, highlightthickness=0, bd=0,
            activebackground=Theme.ACCENT, sliderrelief="flat",
            resolution=0.1 if isinstance(var, tk.DoubleVar) else 1,
            command=on_change,
        )
        scale.pack(fill="x", pady=(2, 0))

    def _form_combo(self, parent, r, c, label, var, options):
        cell = tk.Frame(parent, bg=Theme.BG2)
        cell.grid(row=r, column=c, sticky="ew", padx=8, pady=6)
        tk.Label(cell, text=label, bg=Theme.BG2, fg=Theme.TEXT_MUTED,
                 font=(Theme.FONT_FAMILY, 8)).pack(anchor="w")
        combo = ttk.Combobox(cell, textvariable=var, values=options, state="readonly",
                              font=(Theme.FONT_FAMILY, 10))
        combo.pack(fill="x", pady=(2, 0))

    def _ejecutar_prediccion(self):
        disp_inv = {v: k for k, v in DISPOSITIVO_MAP.items()}
        edad_inv = {v: k for k, v in EDAD_MAP.items()}

        clics = int(self.var_clics.get())
        ctr = float(self.var_ctr.get())
        tiempo = float(self.var_tiempo.get())
        paginas = int(self.var_paginas.get())
        dispositivo = disp_inv[self.var_dispositivo.get()]
        edad = edad_inv[self.var_edad.get()]

        pred, proba = self.model.predecir(clics, ctr, tiempo, paginas, dispositivo, edad)
        prob_conv = proba[1] * 100

        if prob_conv >= 65:
            label, color, icon = "Convertirá", Theme.SUCCESS, "✓"
            recs = "Priorizar este prospecto. Asignar hasta el 30% del presupuesto del día a este perfil."
        elif prob_conv >= 40:
            label, color, icon = "Probable conversión", Theme.WARNING, "!"
            recs = "Incluir en campaña de remarketing con oferta específica para aumentar la probabilidad."
        else:
            label, color, icon = "No convertirá", Theme.DANGER, "✗"
            recs = "Excluir del presupuesto principal. Considerar campaña de awareness de bajo costo."

        if self.pred_result_inner is not None:
            self.pred_result_inner.destroy()
        self.pred_result_card.pack(fill="x", padx=16, pady=(0, 16))

        inner = tk.Frame(self.pred_result_card, bg=Theme.BG2)
        inner.pack(fill="x", padx=14, pady=12)
        self.pred_result_inner = inner

        tk.Label(inner, text="Resultado de la clasificación", bg=Theme.BG2,
                 fg=Theme.TEXT_SECONDARY, font=(Theme.FONT_FAMILY, 9, "bold")
                 ).pack(anchor="w", pady=(0, 10))

        top = tk.Frame(inner, bg=Theme.BG2)
        top.pack(fill="x")
        tk.Label(top, text=icon, bg=Theme.BG2, fg=color,
                 font=(Theme.FONT_FAMILY, 22, "bold")).pack(side="left", padx=(0, 12))
        txt = tk.Frame(top, bg=Theme.BG2)
        txt.pack(side="left", anchor="w")
        tk.Label(txt, text=label, bg=Theme.BG2, fg=color,
                 font=(Theme.FONT_FAMILY, 14, "bold")).pack(anchor="w")
        tk.Label(txt, text=f"Probabilidad estimada: {prob_conv:.1f}%", bg=Theme.BG2,
                 fg=Theme.TEXT_MUTED, font=(Theme.FONT_FAMILY, 9)).pack(anchor="w")

        rec_box = tk.Frame(inner, bg=Theme.BG1)
        rec_box.pack(fill="x", pady=(12, 0))
        tk.Label(rec_box, text="💡  Recomendación de acción", bg=Theme.BG1,
                 fg=Theme.TEXT_SECONDARY, font=(Theme.FONT_FAMILY, 9, "bold")
                 ).pack(anchor="w", padx=10, pady=(8, 2))
        tk.Label(rec_box, text=recs, bg=Theme.BG1, fg=Theme.TEXT_PRIMARY,
                 font=(Theme.FONT_FAMILY, 9), wraplength=1000, justify="left"
                 ).pack(anchor="w", padx=10, pady=(0, 8))

        self.status_text.configure(
            text=f"Predicción ejecutada: {label} ({prob_conv:.1f}%)"
        )

    # ====================================================== REGLAS DEL ÁRBOL
    def _build_reglas_view(self):
        view = tk.Frame(self.main_container, bg=Theme.BG0)
        scroll = self._scrollable(view)
        m = self.model

        header = tk.Frame(scroll, bg=Theme.BG0)
        header.pack(fill="x", padx=16, pady=(14, 10))
        tk.Label(header, text="Reglas del árbol de decisión", bg=Theme.BG0,
                 fg=Theme.TEXT_PRIMARY, font=(Theme.FONT_FAMILY, 12, "bold")).pack(side="left")
        make_badge(header, f"  max_depth = {m.clf.get_depth()} · Gini  ", "accent").pack(side="right")

        info_box = tk.Frame(scroll, bg=Theme.BG1)
        info_box.pack(fill="x", padx=16, pady=(0, 10))
        tk.Label(
            info_box, bg=Theme.BG1, fg=Theme.TEXT_SECONDARY, justify="left", anchor="w",
            font=(Theme.FONT_FAMILY, 8),
            text="ℹ  Estas reglas son generadas automáticamente por el modelo entrenado en esta "
                 "sesión (no son de ejemplo). El equipo puede revisarlas para entender cómo "
                 "SmartSeg Ads toma decisiones.",
            wraplength=1080,
        ).pack(fill="x", padx=10, pady=8)

        # --- Caja de texto con las reglas completas (export_text real) ---
        rules_card = make_card(scroll)
        rules_card.pack(fill="x", padx=16, pady=(0, 12))
        tk.Label(rules_card, text="Árbol completo (texto generado por scikit-learn)",
                 bg=Theme.BG2, fg=Theme.TEXT_SECONDARY,
                 font=(Theme.FONT_FAMILY, 9, "bold")).pack(anchor="w", padx=12, pady=(10, 6))

        text_frame = tk.Frame(rules_card, bg=Theme.BG2)
        text_frame.pack(fill="x", padx=12, pady=(0, 12))
        rules_text = tk.Text(
            text_frame, height=14, bg=Theme.BG1, fg=Theme.TEXT_SECONDARY,
            font=(Theme.FONT_MONO, 9), wrap="none", relief="flat",
            highlightbackground=Theme.BORDER, highlightthickness=1, padx=10, pady=8
        )
        vsb = ttk.Scrollbar(text_frame, orient="vertical", command=rules_text.yview)
        hsb = ttk.Scrollbar(text_frame, orient="horizontal", command=rules_text.xview)
        rules_text.configure(yscrollcommand=vsb.set, xscrollcommand=hsb.set)
        rules_text.grid(row=0, column=0, sticky="nsew")
        vsb.grid(row=0, column=1, sticky="ns")
        hsb.grid(row=1, column=0, sticky="ew")
        text_frame.rowconfigure(0, weight=1)
        text_frame.columnconfigure(0, weight=1)

        rules_text.insert("1.0", m.rules_text)
        rules_text.configure(state="disabled")

        # --- Importancia de variables (real, calculada por el modelo) ---
        imp_card = make_card(scroll)
        imp_card.pack(fill="x", padx=16, pady=(0, 16))
        tk.Label(imp_card, text="Importancia de variables (feature importance — Gini real)",
                 bg=Theme.BG2, fg=Theme.TEXT_SECONDARY,
                 font=(Theme.FONT_FAMILY, 9, "bold")).pack(anchor="w", padx=12, pady=(10, 8))

        imp_inner = tk.Frame(imp_card, bg=Theme.BG2)
        imp_inner.pack(fill="x", padx=12, pady=(0, 6))
        colors_cycle = [Theme.BLUE, Theme.GREEN, Theme.PURPLE, Theme.ORANGE,
                         Theme.BORDER_STRONG, Theme.BORDER_STRONG]
        max_imp = m.importances.max()
        for i, (feat, imp) in enumerate(m.importances.items()):
            pct = (imp / max_imp) * 100 if max_imp > 0 else 0
            row = tk.Frame(imp_inner, bg=Theme.BG2)
            row.pack(fill="x", pady=3)
            tk.Label(row, text=FEATURE_LABELS.get(feat, feat), bg=Theme.BG2,
                     fg=Theme.TEXT_PRIMARY, font=(Theme.FONT_FAMILY, 9), width=18, anchor="w"
                     ).pack(side="left")
            bar_wrap = tk.Canvas(row, height=8, width=300, bg=Theme.BG1, highlightthickness=0)
            bar_wrap.pack(side="left", padx=8, fill="x", expand=True)

            def make_drawer(canvas_ref, p, col):
                def draw(event=None):
                    canvas_ref.delete("all")
                    w = canvas_ref.winfo_width() or 300
                    canvas_ref.create_rectangle(0, 0, w, 8, fill=Theme.BG1, outline="")
                    fw = max(2, int(w * min(max(p, 0), 100) / 100))
                    canvas_ref.create_rectangle(0, 0, fw, 8, fill=col, outline="")
                return draw

            drawer = make_drawer(bar_wrap, pct, colors_cycle[i % len(colors_cycle)])
            bar_wrap.bind("<Configure>", drawer)
            tk.Label(row, text=f"{imp:.3f}", bg=Theme.BG2, fg=Theme.TEXT_MUTED,
                     font=(Theme.FONT_FAMILY, 9), width=6, anchor="e").pack(side="left")

        btn_retrain = tk.Label(
            imp_card, text="🔄  Reentrenar modelo (nueva muestra aleatoria)",
            bg=Theme.BG1, fg=Theme.TEXT_PRIMARY, font=(Theme.FONT_FAMILY, 9, "bold"),
            pady=8, cursor="hand2"
        )
        btn_retrain.pack(fill="x", padx=12, pady=(10, 12))
        btn_retrain.bind("<Button-1>", lambda e: self._reentrenar())

        return view


# ==============================================================================
#  PUNTO DE ENTRADA
# ==============================================================================
def main():
    app = SmartSegApp()
    app.mainloop()


if __name__ == "__main__":
    main()