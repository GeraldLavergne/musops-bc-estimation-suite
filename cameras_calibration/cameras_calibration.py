import os
# Debe estar ANTES de importar cv2.
os.environ["QT_QPA_PLATFORM"] = "xcb"

import cv2
import numpy as np

# ---------- CONFIGURACIÓN ----------
image_nir_path = "nir.jpg"
image_rgb_path = "rgb.jpg"
image_thermal_path = "thermal.jpg"
num_points = 4  # puedes aumentar para mayor precisión

# Tamaño máximo de ventana para visualización (ajústalo a tu pantalla)
MAX_WIDTH = 1280
MAX_HEIGHT = 720

# ---------- UTILIDADES DE VISUALIZACIÓN ----------
def resize_to_screen(img, max_w=MAX_WIDTH, max_h=MAX_HEIGHT):
    """Devuelve (img_redimensionada, scale_x, scale_y) para mapear a coords originales."""
    h, w = img.shape[:2]
    scale = min(max_w / w, max_h / h, 1.0)  # nunca ampliar, solo reducir
    new_w, new_h = max(1, int(w * scale)), max(1, int(h * scale))
    resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)
    sx = w / new_w
    sy = h / new_h
    return resized, sx, sy

def opencv_windows_ok():
    """Prueba si se pueden crear ventanas con OpenCV (GUI disponible)."""
    try:
        name = "__test__"
        cv2.namedWindow(name, cv2.WINDOW_NORMAL)
        cv2.imshow(name, np.zeros((10, 10, 3), dtype=np.uint8))
        cv2.waitKey(1)
        cv2.destroyWindow(name)
        return True
    except Exception:
        return False

# ---------- SELECCIÓN DE PUNTOS: OpenCV ----------
def get_points_opencv(img, window_name, n_points):
    """Selector de puntos usando ventanas de OpenCV."""
    # Evitar acentos/símbolos raros en el nombre de la ventana
    safe_name = window_name.encode("ascii", "ignore").decode("ascii")
    points = []

    display_img, sx, sy = resize_to_screen(img.copy())

    def click_event(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN and len(points) < n_points:
            # Mapear las coords clicadas (en imagen redimensionada) a la original
            points.append((x * sx, y * sy))
            cv2.circle(display_img, (x, y), 5, (0, 255, 0), -1)
            cv2.imshow(safe_name, display_img)

    # Crear la ventana explícitamente y darle un "tick" para que exista
    cv2.namedWindow(safe_name, cv2.WINDOW_NORMAL)
    cv2.imshow(safe_name, display_img)
    cv2.waitKey(1)  # importante para que la ventana quede creada
    cv2.setMouseCallback(safe_name, click_event)

    print(f"Selecciona {n_points} puntos en '{window_name}' y luego presiona cualquier tecla.")
    cv2.waitKey(0)
    cv2.destroyWindow(safe_name)

    if len(points) != n_points:
        raise RuntimeError(f"Se esperaban {n_points} puntos, pero se recibieron {len(points)}.")
    return np.array(points, dtype=np.float32)

# ---------- SELECCIÓN DE PUNTOS: Matplotlib (fallback) ----------
def get_points_matplotlib(img, window_name, n_points):
    """Selector de puntos usando Matplotlib (para entornos sin GUI de OpenCV)."""
    import matplotlib.pyplot as plt

    display_img, sx, sy = resize_to_screen(img.copy())

    fig = plt.figure(window_name)
    ax = fig.add_subplot(111)
    ax.imshow(cv2.cvtColor(display_img, cv2.COLOR_BGR2RGB))
    ax.set_title(f"{window_name}\nHaz {n_points} clics; cierra la ventana para continuar.")
    pts = []

    def onclick(event):
        if event.inaxes != ax:
            return
        if event.xdata is None or event.ydata is None:
            return
        if len(pts) < n_points:
            x, y = int(event.xdata), int(event.ydata)
            pts.append((x * sx, y * sy))
            ax.plot(x, y, 'go')
            fig.canvas.draw()

    cid = fig.canvas.mpl_connect('button_press_event', onclick)
    plt.show()  # Cierra la ventana para seguir
    fig.canvas.mpl_disconnect(cid)

    if len(pts) != n_points:
        raise RuntimeError(f"Se esperaban {n_points} puntos, pero se recibieron {len(pts)}.") 
    return np.array(pts, dtype=np.float32)

def get_points(img, window_name, n_points):
    """Intenta con OpenCV; si no hay GUI, usa Matplotlib."""
    try:
        if opencv_windows_ok():
            return get_points_opencv(img, window_name, n_points)
        else:
            print("OpenCV GUI no disponible. Usando selector con Matplotlib...")
            return get_points_matplotlib(img, window_name, n_points)
    except cv2.error as e:
        print(f"Fallo en OpenCV GUI: {e}\nUsando selector con Matplotlib...")
        return get_points_matplotlib(img, window_name, n_points)

# ---------- CARGA DE IMÁGENES ----------
img_nir = cv2.imread(image_nir_path)
img_rgb = cv2.imread(image_rgb_path)
img_thermal_gray = cv2.imread(image_thermal_path, cv2.IMREAD_GRAYSCALE)

if img_nir is None or img_rgb is None or img_thermal_gray is None:
    raise FileNotFoundError("No se pudieron cargar una o más imágenes. Verifica las rutas.")

img_thermal = cv2.cvtColor(img_thermal_gray, cv2.COLOR_GRAY2BGR)

# ---------- SELECCIÓN DE PUNTOS ----------
# Nombres de ventanas sin acentos para evitar problemas en algunos backends
pts_nir_rgb     = get_points(img_nir,    "NIR ref para RGB",      num_points)
pts_rgb         = get_points(img_rgb,    "RGB",                   num_points)
pts_nir_thermal = get_points(img_nir,    "NIR ref para Termica",  num_points)
pts_thermal     = get_points(img_thermal,"Termica",               num_points)

# ---------- HOMOGRAFÍAS Y WARP ----------
H_rgb, _ = cv2.findHomography(pts_rgb,     pts_nir_rgb,     method=0)
H_thermal, _ = cv2.findHomography(pts_thermal, pts_nir_thermal, method=0)

aligned_rgb = cv2.warpPerspective(img_rgb,     H_rgb,     (img_nir.shape[1], img_nir.shape[0]))
aligned_thermal = cv2.warpPerspective(img_thermal, H_thermal, (img_nir.shape[1], img_nir.shape[0]))

# ---------- SUPERPOSICIONES INDIVIDUALES ----------
overlay_rgb = cv2.addWeighted(img_nir, 0.5, aligned_rgb, 0.5, 0)
overlay_thermal = cv2.addWeighted(img_nir, 0.5, aligned_thermal, 0.5, 0)

# ---------- FUSIÓN DE LAS TRES IMÁGENES ----------
fusion_rgb_thermal = cv2.addWeighted(aligned_rgb, 0.5, aligned_thermal, 0.5, 0)
fusion_total = cv2.addWeighted(fusion_rgb_thermal, 0.7, img_nir, 0.3, 0)

# ---------- MOSTRAR RESULTADOS (si hay GUI OpenCV) ----------
if opencv_windows_ok():
    cv2.imshow("NIR+RGB",      resize_to_screen(overlay_rgb)[0])
    cv2.imshow("NIR+Termica",  resize_to_screen(overlay_thermal)[0])
    cv2.imshow("Fusion total", resize_to_screen(fusion_total)[0])
    cv2.waitKey(0)
    cv2.destroyAllWindows()
else:
    print("OpenCV GUI no disponible. Resultados solo se guardan en disco.")

# ---------- GUARDAR RESULTADOS ----------
cv2.imwrite("aligned_rgb_to_nir.png", aligned_rgb)
cv2.imwrite("aligned_thermal_to_nir.png", aligned_thermal)
cv2.imwrite("overlay_rgb.png", overlay_rgb)
cv2.imwrite("overlay_thermal.png", overlay_thermal)
cv2.imwrite("fusion_total.png", fusion_total)
print("Listo: aligned_*, overlay_*, fusion_total.png guardados.")
