import cv2
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# ==========================================
# 1. CONFIGURACIÓN DE RUTAS (Path Home)
# ==========================================
# Definimos la base desde el Home del usuario actual
home = Path.home()
base_exp = home / "Desktop" / "captures" / "analysis_per_pixel" / "experiment_9"

# Carpeta de entrada y archivo de salida
carpeta_input = base_exp / "2025-12-29_15-14-48" / "pi_Camera"
archivo_salida = base_exp / "rgb.jpg"

# Asegurar que el directorio de salida exista
archivo_salida.parent.mkdir(parents=True, exist_ok=True)

# ==========================================
# 2. CARGA Y PROCESAMIENTO
# ==========================================
extensiones = ('.png', '.jpg', '.jpeg', '.bmp', '.tif')
archivos = sorted([f for f in carpeta_input.iterdir() if f.suffix.lower() in extensiones])

if not archivos:
    raise FileNotFoundError(f"⚠️ No se encontraron imágenes en: {carpeta_input}")

print(f"📦 Iniciando promedio de {len(archivos)} imágenes...")

# Inicialización con la primera imagen
primera_img = cv2.imread(str(archivos[0]))
h, w, c = primera_img.shape
acumulador = np.zeros((h, w, c), dtype=np.float64)

for i, ruta in enumerate(archivos):
    img = cv2.imread(str(ruta))
    if img is not None:
        # Redimensionar si hay discrepancias de tamaño
        if img.shape != (h, w, c):
            img = cv2.resize(img, (w, h))
        acumulador += img.astype(np.float64)
    
    if (i + 1) % 10 == 0 or (i + 1) == len(archivos):
        print(f"   > Progreso: {((i + 1) / len(archivos)) * 100:.0f}%")

# Calcular promedio y convertir a 8-bit
img_promedio = (acumulador / len(archivos)).astype(np.uint8)

# ==========================================
# 3. GUARDADO Y VISUALIZACIÓN
# ==========================================
cv2.imwrite(str(archivo_salida), img_promedio)
print(f"\n✅ Proceso finalizado.")
print(f"📍 Guardado en: {archivo_salida.relative_to(home)}")

# Mostrar resultado en el notebook
plt.figure(figsize=(10, 6))
plt.imshow(cv2.cvtColor(img_promedio, cv2.COLOR_BGR2RGB))
plt.title(f"Resultado Promediado ({len(archivos)} frames)")
plt.axis('off')
plt.show()