# Enfoque más eficiente de conversión

# pipeline_convert_and_segment.py
import os
from pathlib import Path
import numpy as np
from PIL import Image
import cv2
import multiprocessing as mp
from functools import partial
import traceback

# Intentar leer CZI con aicspylibczi, fallback a czifile
try:
    from aicspylibczi import CziFile as CziReader
    def read_czi(path):
        czi = CziReader(str(path))
        arr, dims = czi.read_image()
        return arr  # numpy ndarray
except Exception:
    import czifile
    def read_czi(path):
        with czifile.CziFile(path) as czi:
            return czi.asarray()

# --------- Parámetros ajustables ----------
# BASE_DIR apuntará a la carpeta general del proyecto
BASE_DIR = Path(__file__).resolve().parent / "data"

# Carpeta con las imágenes CZI originales
INPUT_DIR = BASE_DIR / "Podocarpus_Modern"          # <- aquí pones las CZI
# Carpeta de salida con las JPG procesadas
OUTPUT_DIR = BASE_DIR / "Podocarpus_Modern_jpg"     # <- aquí se guardarán las JPG
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

IMG_SIZE = 224           # tamaño final (cambiar a 128 si necesitas más velocidad)
PADDING = 16             # padding en px alrededor del bbox
USE_CLAHE = True         # mejorar contraste
NUM_WORKERS = max(1, mp.cpu_count()-1)
# -----------------------------------------

def normalize_uint8(img):
    img = img.astype(np.float32)
    mn, mx = img.min(), img.max()
    if mx - mn <= 0:
        return np.zeros_like(img, dtype=np.uint8)
    out = (255.0 * (img - mn) / (mx - mn)).astype(np.uint8)
    return out

def enhance_clahe(img_gray):
    # CLAHE en OpenCV (mejor contraste local)
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8,8))
    return clahe.apply(img_gray)

def segment_and_crop(img_uint8):
    # img_uint8: 2D np.uint8
    # 1) Blur para quitar ruido
    blur = cv2.GaussianBlur(img_uint8, (5,5), 0)
    # 2) Otsu threshold (si falla, usar adaptative)
    _, th = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    # 3) Morph ops: cerrar y abrir
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5,5))
    mask = cv2.morphologyEx(th, cv2.MORPH_CLOSE, kernel, iterations=2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
    # 4) Keep largest connected component (as polen)
    comps = cv2.connectedComponentsWithStats(mask, 8, cv2.CV_32S)
    if comps[0] <= 1:
        # nothing found
        return None, mask
    stats = comps[2]
    # ignore background index 0: find component with max area
    idx = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
    x, y, w, h, area = stats[idx]
    return (x,y,w,h), (comps[1] == idx).astype(np.uint8)*255

def process_file(czi_path, out_dir):
    try:
        arr = read_czi(str(czi_path))
        # arr shape can vary. Squeeze extra dims.
        img = np.squeeze(arr)
        # If 3D or more, take max projection along first axis that is depth-like
        if img.ndim > 2:
            # heurística: if first axis > 1 and (height,width) are last dims
            if img.shape[-1] > 1 and img.shape[-2] > 1:
                # example: (Z, Y, X) or (C, Z, Y, X)
                # try to find last two dims as H, W
                while img.ndim > 2:
                    if img.ndim == 3:
                        img = img.max(axis=0)
                    else:
                        img = img.max(axis=0)
        # Convert uint16 -> uint8 if needed
        if img.dtype == np.uint16 or img.max() > 255:
            img8 = normalize_uint8(img)
        else:
            img8 = img.astype(np.uint8)
        # Optional: CLAHE
        if USE_CLAHE:
            img8 = enhance_clahe(img8)
        # Segment and crop
        bbox, mask = segment_and_crop(img8)
        if bbox is None:
            # fallback: center crop the whole image
            h,w = img8.shape
            side = min(h,w)
            cy, cx = h//2, w//2
            x = max(0, cx - side//2); y = max(0, cy - side//2)
            w = side; h = side
        else:
            x,y,w,h = bbox
            # add padding
            x = max(0, x - PADDING)
            y = max(0, y - PADDING)
            w = min(img8.shape[1]-x, w + 2*PADDING)
            h = min(img8.shape[0]-y, h + 2*PADDING)
        crop = img8[y:y+h, x:x+w]
        # Create square canvas and center
        side = max(crop.shape)
        canvas = np.zeros((side, side), dtype=np.uint8)
        # place crop center
        y0 = (side - crop.shape[0])//2
        x0 = (side - crop.shape[1])//2
        canvas[y0:y0+crop.shape[0], x0:x0+crop.shape[1]] = crop
        # resize
        canvas_resized = cv2.resize(canvas, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)
        # Save
        out_path = out_dir / (czi_path.stem + ".jpg")
        Image.fromarray(canvas_resized).save(out_path, quality=95)
        return True, str(out_path)
    except Exception as e:
        return False, f"{czi_path}: {e}\\n{traceback.format_exc()}"

def worker_for_genus(genus_pair):
    genus_path, out_genus = genus_pair
    out_genus.mkdir(exist_ok=True)
    results = []
    files = [p for p in genus_path.glob("*.czi") if p.is_file()]
    for p in files:
        success, info = process_file(p, out_genus)
        results.append((str(p), success, info))
    return results

def main():
    genus_folders = [(p, OUTPUT_DIR / p.name) for p in INPUT_DIR.iterdir() if p.is_dir()]
    # run serial per-genus but can parallelize per-file if needed
    for pair in genus_folders:
        print("Procesando genus:", pair[0].name)
        res = worker_for_genus(pair)
        ok = sum(1 for r in res if r[1])
        fail = sum(1 for r in res if not r[1])
        print(f" OK: {ok}, FAIL: {fail}")
    print("Terminado.")

if __name__ == "__main__":
    main()