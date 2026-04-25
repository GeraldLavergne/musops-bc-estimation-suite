import cv2
import numpy as np
import os
import sys
import math
import time
from pathlib import Path
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# ==========================================================
# CONFIGURACION INTERNA
# ==========================================================
# Ruta por defecto solicitada
DEFAULT_DATASET_PATH = Path.home() / 'Desktop' / 'captures' / 'dataset'
A_PIX = 0.0001  # Area por pixel
# ==========================================================

M_TOTAL = np.array([
    0.0, 0.9, 1, 0.1, 1.8 , 0.15 , 0.2, 0.0, 0.1, 1.5, 
    2, 1.8, 0.1, 0.2, 0.0, 0.5, 1, 0.46, 0.50, 0.80, 
    0.53, 0.66, 2.5, 0.0, 0.05, 0.02, 0.09, 0.06, 0.13, 0.02, 
    0.01, 0.01, 0.02, 0.05, 1.6, 0.11, 0.04, 0.11, 0.07, 0.11, 
    0.12, 0.05, 0.1, 0.04, 0.4, 0.4, 0.2, 0.13, 0.16
])

def load_images(folder_path):
    path = Path(folder_path)
    if not path.exists(): return {}
    extensions = ('.jpg', '.png', '.tiff', '.jpeg')
    files = [f for f in path.iterdir() if f.suffix.lower() in extensions]
    files.sort(key=lambda x: int(''.join(filter(str.isdigit, x.stem)) or 0))
    return {i: cv2.imread(str(f)) for i, f in enumerate(files)}

def compute_S(img, Isat, eps=1e-12):
    I = img.astype(np.float64).ravel()
    I = I[I > 0] 
    if I.size == 0: return 0.0
    r = np.clip(I / Isat, 0.0, 1.0 - eps)
    return np.sum(-np.log(1.0 - r))

def calibrate_model(images, G_truth, n_grid=500):
    max_pix = max(float(img.max()) for img in images) if images else 100
    Isat_grid = np.linspace(max_pix * 1.001, 255.0 if max_pix <= 255 else max_pix * 1.2, n_grid)
    best_sse = np.inf
    best_res = None
    for Isat in Isat_grid:
        S_vec = np.array([compute_S(img, Isat) for img in images])
        denom = A_PIX * np.sum(S_vec**2)
        if denom <= 0: continue
        a_hat = np.sum(S_vec * G_truth) / denom
        if a_hat <= 0: continue
        G_hat = A_PIX * a_hat * S_vec
        sse = np.sum((G_truth - G_hat)**2)
        if sse < best_sse:
            best_sse = sse
            best_res = {"Isat": Isat, "k": 1.0/a_hat, "a": a_hat, "G_hat": G_hat, "S": S_vec}
    return best_res

def guardar_grafico(nombre):
    folder = Path("Figures")
    folder.mkdir(exist_ok=True)
    path_guardado = folder / f'{nombre}.png'
    plt.savefig(path_guardado, dpi=300, bbox_inches='tight')
    print(f"Archivo guardado: {path_guardado}")

def run_pipeline(path_str):
    path_obj = Path(path_str)
    print(f"Iniciando procesamiento en: {path_obj}")
    
    rgb_imgs = load_images(path_obj / 'pi_camera')
    nir_imgs = load_images(path_obj / 'nir_camera')
    
    if not rgb_imgs or not nir_imgs:
        print(f"Error: No se encontraron imagenes en {path_obj}")
        return

    n_samples = min(len(rgb_imgs), len(nir_imgs), len(M_TOTAL))
    
    # --- Procesamiento de Mascaras ---
    bg_rgb = 255 - rgb_imgs[0]
    filter_b = bg_rgb[:,:,0]
    masked_nir_list = []
    for i in range(n_samples):
        img_inv_b = (255 - rgb_imgs[i])[:,:,0]
        diff_b = cv2.subtract(img_inv_b.astype(np.uint8), filter_b.astype(np.uint8))
        hist = cv2.calcHist([diff_b], [0], None, [256], [1, 256]).flatten()
        x_max = np.argmax(hist)
        img_restada = cv2.subtract(diff_b, np.full(diff_b.shape, x_max, dtype=np.uint8))
        _, mask = cv2.threshold(img_restada, 9, 255, cv2.THRESH_BINARY)
        img_nir = 255 - nir_imgs[i][:,:,0]
        masked_nir_list.append(cv2.bitwise_and(img_nir, img_nir, mask=mask))

    # --- Calibracion y Prediccion ---
    G_all = M_TOTAL[:n_samples]
    final_model = calibrate_model(masked_nir_list, G_all)

    if not final_model:
        print("Error: Fallo la calibracion del modelo.")
        return

    # --- Reporte de Parametros para Inferencia ---
    print("\n" + "="*50)
    print("PARAMETROS DE AJUSTE PARA INFERENCIA")
    print("="*50)
    print(f"Isat (Saturacion): {final_model['Isat']:.6f}")
    print(f"k (Sensibilidad): {final_model['k']:.6f}")
    print(f"A_pix (Area):      {A_PIX}")
    print("-" * 50)
    print("Formula: M = (A_pix / k) * sum(-ln(1 - I/Isat))")
    print("="*50 + "\n")

    y_pred = final_model['G_hat']
    r2 = r2_score(G_all, y_pred)
    mae = mean_absolute_error(G_all, y_pred)
    print(f"Metricas de ajuste: R2={r2:.4f}, MAE={mae:.4f}mg\n")

    # --- Generacion de Graficos HD ---
    plt.style.use('seaborn-v0_8-whitegrid')
    plt.rcParams.update({'figure.dpi': 300, 'font.size': 10})

    # 0a. Comparativa: Orden Original
    plt.figure(figsize=(10, 5))
    plt.plot(range(n_samples), G_all, 'o-', label='Masa Real (GT)', alpha=0.6)
    plt.plot(range(n_samples), y_pred, 's--', label='Masa Estimada', color='red')
    plt.xlabel("Indice de Muestra (Orden Original)")
    plt.ylabel("Masa (mg)")
    plt.title("Comparativa: Masa Real vs Estimacion (Orden Original)")
    plt.legend()
    guardar_grafico('Fig0_Comparativa_Original')
    plt.close()

    # 0b. Comparativa: Orden Creciente
    sorted_indices = np.argsort(G_all)
    G_sorted = G_all[sorted_indices]
    y_pred_sorted = y_pred[sorted_indices]

    plt.figure(figsize=(10, 5))
    plt.plot(range(n_samples), G_sorted, 'o-', label='Masa Real (GT)', alpha=0.6)
    plt.plot(range(n_samples), y_pred_sorted, 's--', label='Masa Estimada', color='red')
    plt.xlabel("Muestras (Orden Creciente por Masa)")
    plt.ylabel("Masa (mg)")
    plt.title("Comparativa: Masa Real vs Estimacion (Orden Creciente)")
    plt.legend()
    guardar_grafico('Fig0_Comparativa_Ordenada')
    plt.close()

    # 1. Paridad
    plt.figure(figsize=(8, 6))
    plt.scatter(G_all, y_pred, alpha=0.7, edgecolors='k', s=80)
    plt.plot([0, G_all.max()*1.1], [0, G_all.max()*1.1], 'r--', label='Ideal (1:1)')
    plt.xlabel('Masa Real (GT) [mg]')
    plt.ylabel('Masa Estimada [mg]')
    plt.title('Validacion: Real vs. Estimado')
    plt.legend(); guardar_grafico('Fig1_Paridad'); plt.close()

    # 2. Residuos
    plt.figure(figsize=(8, 6))
    plt.scatter(G_all, G_all - y_pred, color='red', alpha=0.7, edgecolors='k')
    plt.axhline(0, color='black', linestyle='-')
    plt.xlabel('Masa Real (GT) [mg]')
    plt.ylabel('Residuo [mg]')
    plt.title('Analisis de Errores'); guardar_grafico('Fig2_Residuos'); plt.close()

    # 3. Respuesta Sensor
    plt.figure(figsize=(8, 6))
    intensities = [np.sum(img.astype(float)) for img in masked_nir_list]
    plt.scatter(G_all, intensities, color='green', marker='s', alpha=0.7, edgecolors='k')
    def sat_func(x, a, b): return a * (1 - np.exp(-b * x))
    popt, _ = curve_fit(sat_func, G_all, intensities, p0=[max(intensities), 1])
    xr = np.linspace(0, max(G_all)*1.1, 100)
    plt.plot(xr, sat_func(xr, *popt), 'k-', label='Curva de Saturacion')
    plt.xlabel('Masa de BC [mg]')
    plt.ylabel('Intensidad Integrada [u.a.]')
    plt.title('Caracterizacion del Sensor')
    plt.legend(); guardar_grafico('Fig3_Saturacion'); plt.close()

    print("\nProceso finalizado. Graficos disponibles en la carpeta 'Figures'.")

if __name__ == "__main__":
    # Si se pasa un argumento por terminal, se usa. Si no, se usa la ruta de Desktop por defecto.
    target = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_DATASET_PATH
    run_pipeline(target)