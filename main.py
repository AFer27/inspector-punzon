import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import math
import io
from fastapi import FastAPI, File, UploadFile, Form
from fastapi.responses import StreamingResponse

app = FastAPI(title="API Inspector de Punzón")

def cargar_fuente(tamano):
    rutas = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        "arial.ttf",
    ]
    for ruta in rutas:
        try:
            return ImageFont.truetype(ruta, tamano)
        except Exception:
            continue
    return ImageFont.load_default()

def procesar_punzon_bytes(
    image_bytes: bytes,
    tolerancia_grados: float = 5,
    factor_octagono: float = 0.61,
    offset_x: int = 12,
    offset_y: int = 0
) -> Image.Image:
    nparr = np.frombuffer(image_bytes, np.uint8)
    img_bgr = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if img_bgr is None:
        raise ValueError("No se pudo leer la imagen enviada.")

    h, w = img_bgr.shape[:2]
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    gray_blur = cv2.medianBlur(gray, 5)

    circles = cv2.HoughCircles(
        gray_blur,
        cv2.HOUGH_GRADIENT,
        dp=1.2,
        minDist=min(h, w) // 2,
        param1=100,
        param2=50,
        minRadius=int(min(h, w) * 0.25),
        maxRadius=int(min(h, w) * 0.49)
    )

    if circles is not None:
        cx, cy, r = np.round(circles[0, 0]).astype(int)
    else:
        cx, cy, r = w // 2, h // 2, int(min(h, w) * 0.42)

    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.circle(mask, (cx, cy), r, 255, -1)
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    fondo_blanco = np.full_like(img_rgb, 255)
    recortada = np.where(mask[:, :, None] == 255, img_rgb, fondo_blanco)

    pad = int(r * 1.32)
    x1, y1 = max(0, cx - pad), max(0, cy - pad)
    x2, y2 = min(w, cx + pad), min(h, cy + pad)
    lienzo = recortada[y1:y2, x1:x2]

    ncx, ncy = cx - x1, cy - y1
    qcx = ncx + offset_x
    qcy = ncy + offset_y

    pil_img = Image.fromarray(lienzo)
    draw = ImageDraw.Draw(pil_img)

    tam_fuente = max(14, int(r * 0.065))
    fuente = cargar_fuente(tam_fuente)

    r_oct = int(r * factor_octagono)
    sq_x1, sq_y1 = qcx - r_oct, qcy - r_oct
    sq_x2, sq_y2 = qcx + r_oct, qcy + r_oct
    paso = max(12, int(r * 0.045))
    grosor_cuadro = max(3, int(r * 0.01))

    for x in range(sq_x1, sq_x2, paso * 2):
        draw.line([(x, sq_y1), (min(x + paso, sq_x2), sq_y1)], fill=(255, 0, 0), width=grosor_cuadro)
        draw.line([(x, sq_y2), (min(x + paso, sq_x2), sq_y2)], fill=(255, 0, 0), width=grosor_cuadro)
    for y in range(sq_y1, sq_y2, paso * 2):
        draw.line([(sq_x1, y), (sq_x1, min(y + paso, sq_y2))], fill=(255, 0, 0), width=grosor_cuadro)
        draw.line([(sq_x2, y), (sq_x2, min(y + paso, sq_y2))], fill=(255, 0, 0), width=grosor_cuadro)

    largo_linea = int(r * 1.20)
    for ang in range(0, 360, 45):
        rad = math.radians(-ang - 90)
        x_end = qcx + int(largo_linea * math.cos(rad))
        y_end = qcy + int(largo_linea * math.sin(rad))
        grosor_linea = 3 if ang % 90 == 0 else 2
        draw.line([(qcx, qcy), (x_end, y_end)], fill=(180, 30, 30), width=grosor_linea)

        tx = qcx + int((r * 1.0) * math.cos(rad))
        ty = qcy + int((r * 1.0) * math.sin(rad))
        texto = f"{ang}°"
        bbox = draw.textbbox((0, 0), texto, font=fuente)
        tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
        draw.text((tx - tw / 2, ty - th / 2), texto, fill=(255, 0, 0), font=fuente)

    for delta in (-tolerancia_grados, tolerancia_grados):
        for base in (0, 180):
            rad = math.radians(base + delta - 90)
            x_end = qcx + int(r * 1.03 * math.cos(rad))
            y_end = qcy + int(r * 1.03 * math.sin(rad))
            draw.line([(qcx, qcy), (x_end, y_end)], fill=(255, 190, 0), width=3)

    return pil_img

@app.get("/")
def home():
    return {"estado": "API Inspector de Punzón activa"}

@app.post("/procesar")
async def procesar_endpoint(
    file: UploadFile = File(...),
    tolerancia_grados: float = Form(5),
    factor_octagono: float = Form(0.61),
    offset_x: int = Form(12),
    offset_y: int = Form(0)
):
    contenido = await file.read()
    img_resultado = procesar_punzon_bytes(
        contenido,
        tolerancia_grados=tolerancia_grados,
        factor_octagono=factor_octagono,
        offset_x=offset_x,
        offset_y=offset_y
    )
    buffer = io.BytesIO()
    img_resultado.save(buffer, format="PNG")
    buffer.seek(0)
    return StreamingResponse(buffer, media_type="image/png")
