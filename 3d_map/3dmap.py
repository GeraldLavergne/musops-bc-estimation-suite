import cv2
import numpy as np
import plotly.graph_objects as go
from pathlib import Path

# ==========================================
# 1. CONFIGURACIÓN DEL USUARIO
# ==========================================
TITULO_FIGURA = 'NIR Med 8'
ETIQUETA_Z = 'Intensidad'
COLOR_MAPA = 'Inferno'
RESOLUCION_VISUAL = (150, 150)

# OPCIONES DE VISUALIZACIÓN (Activar/Desactivar)
MOSTRAR_MAXIMO = True
MOSTRAR_PROMEDIO = True

# Parámetros del experimento
EXP_NUM = 9
CAM_NAME = "nir_camera"
IMG_INDEX = 8

# ==========================================
# 2. CARGA Y PROCESAMIENTO
# ==========================================
desktop = Path.home() / 'Desktop'
base_path = desktop / 'captures' / 'analysis_per_pixel' / f'experiment_{EXP_NUM}' / CAM_NAME

img_path = base_path / f'{IMG_INDEX}.png'
bg_path = base_path / '0.png'

# Inversión y resta de fondo
img = 255 - cv2.imread(str(img_path))
background = 255 - cv2.imread(str(bg_path))

gray = cv2.subtract(img[:, :, 0], background[:, :, 0])
gray_resized = cv2.resize(gray, RESOLUCION_VISUAL)

# Coordenadas para el mallado 3D
x = np.arange(gray_resized.shape[1])
y = np.arange(gray_resized.shape[0])
x_grid, y_grid = np.meshgrid(x, y)

# ==========================================
# 3. CREACIÓN DE LA FIGURA 3D
# ==========================================
fig = go.Figure()

# A) Superficie de Intensidad
fig.add_trace(go.Surface(
    z=gray_resized,
    x=x_grid,
    y=y_grid,
    colorscale=COLOR_MAPA,
    colorbar=dict(title=ETIQUETA_Z, x=1, len=0.7),
    name='Superficie'
))

# B) Marcador del Valor Máximo (Opcional)
if MOSTRAR_MAXIMO:
    _, max_val, _, max_loc = cv2.minMaxLoc(gray_resized)
    x_max, y_max = max_loc
    
    fig.add_trace(go.Scatter3d(
        x=[x_max], y=[y_max], z=[max_val],
        mode='markers+text',
        marker=dict(size=6, color='red', symbol='diamond'),
        text=[f'Máx: {max_val:.1f}'],
        textposition='top center',
        name='Valor Máximo'
    ))

# ==========================================
# 4. DISEÑO Y ANOTACIONES
# ==========================================
fig.update_layout(
    title=dict(text=TITULO_FIGURA, x=0.5, y=0.95),
    width=900,
    height=700,
    margin=dict(l=0, r=30, b=0, t=50),
    scene=dict(
        xaxis_title='X (px)',
        yaxis_title='Y (px)',
        zaxis_title=ETIQUETA_Z,
        aspectmode='cube'
    ),
    showlegend=False
)

# C) Anotación del Promedio (Opcional)
if MOSTRAR_PROMEDIO:
    mean_val = np.mean(gray_resized)
    fig.add_annotation(
        xref="paper", yref="paper",
        x=0.99, y=0.85,
        text=f"<b>Valor Promedio:</b><br>{mean_val:.2f}",
        showarrow=False,
        font=dict(size=14, color="black"),
        align="center",
        bgcolor="rgba(255, 255, 255, 0.8)",
        bordercolor="black",
        borderwidth=1
    )

# ==========================================
# 5. EXPORTACIÓN Y CONFIGURACIÓN
# ==========================================
configuracion = {
    'toImageButtonOptions': {
        'format': 'png',
        'filename': TITULO_FIGURA,
        'height': 800,
        'width': 1000,
        'scale': 2 
    }
}

# Guardar como HTML interactivo
fig.write_html("mapa_3d_final.html", auto_open=True, config=configuracion)