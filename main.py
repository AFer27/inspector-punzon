"""
API FastAPI para detección, centrado y alineación automática de punzones metálicos.
"""

import base64
import io
import math
import os
import tempfile
import threading
import time
import uuid
from pathlib import Path
from typing import Tuple

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import Response
from PIL import Image, ImageDraw, ImageFont
from pydantic import BaseModel

app = FastAPI(title="API Procesador de Punzones")

# Almacenamiento temporal de imágenes procesadas
IMAGENES_TEMPORALES = {}
LOCK_IMAGENES = threading.Lock()
TTL_IMAGENES = 15 * 60  # 15 minutos


def guardar_imagen_temporal(imagen_bytes: bytes) -> str:
    """Guarda una imagen PNG temporalmente y devuelve su ID."""
    ahora = time.time()
    imagen_id = str(uuid.uuid4())

    with LOCK_IMAGENES:
        expiradas = [
            key for key, value in IMAGENES_TEMPORALES.items()
            if value["expira"] <= ahora
        ]

        for key in expiradas:
            del IMAGENES_TEMPORALES[key]

        IMAGENES_TEMPORALES[imagen_id] = {
            "bytes": imagen_bytes,
            "expira": ahora + TTL_IMAGENES,
        }

    return imagen_id


class ImagenBase64Request(BaseModel):
    imagen_base64: str
    tolerancia_grados: int = 5
    factor_octagono: float = 0.0
    offset_x: int = 0
    offset_y: int = 0
    corregir_rotacion: bool = True
    rotacion_extra: int = 0


def cargar_fuente(tamano: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    """Carga una fuente TrueType en negrita disponible en el sistema."""
    rutas = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        "arial.ttf",
    ]
    for ruta in rutas:
        try:
            return ImageFont.truetype(ruta, tamano)
        except OSError:
            continue
    return ImageFont.load_default()


def detectar_circulo_exterior(img_bgr: np.ndarray) -> Tuple[int, int, int]:
    """Separa el punzón metálico de la madera e ignora el fondo blanco puro."""
    h, w = img_bgr.shape[:2]
    dim_min = min(h, w)

    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    s = hsv[:, :, 1]
    v = hsv[:, :, 2]

    es_blanco_fondo = (s < 20) & (v > 235)
    mask_metal = ((s < 55) | (v < 95)) & (~es_blanco_fondo)
    mask_u8 = mask_metal.astype(np.uint8) * 255

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    mask_u8 = cv2.morphologyEx(mask_u8, cv2.MORPH_CLOSE, kernel, iterations=2)
    mask_u8 = cv2.morphologyEx(mask_u8, cv2.MORPH_OPEN, kernel, iterations=2)

    contours, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        validos = []
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area > (dim_min * dim_min * 0.15):
                (cx, cy), r = cv2.minEnclosingCircle(cnt)
                if math.hypot(cx - w / 2, cy - h / 2) < dim_min * 0.25:
                    validos.append((cnt, cx, cy, r, area))
        if validos:
            _, cx, cy, r, _ = max(validos, key=lambda x: x[4])
            return int(cx), int(cy), int(r)

    return w // 2, h // 2, int(dim_min * 0.44)


def detectar_caja_octagono(
    lienzo_rgb: np.ndarray, ncx: int, ncy: int, r_ext: int
) -> Tuple[int, int, int]:
    """
1. Encuentra el centro usando la simetría de los bordes grabados del escudo central.
2. Mide el borde del octágono acotado entre 59% y 63% de r_ext.
    """
    gray = cv2.cvtColor(lienzo_rgb, cv2.COLOR_RGB2GRAY)
    h, w = gray.shape[:2]

    mask_escudo = np.zeros((h, w), dtype=np.uint8)
    cv2.circle(mask_escudo, (ncx, ncy), int(r_ext * 0.40), 255, -1)

    blur_e = cv2.GaussianBlur(gray, (3, 3), 0)
    edges_e = cv2.Canny(blur_e, 60, 160)
    edges_escudo = cv2.bitwise_and(edges_e, edges_e, mask=mask_escudo)

    momentos = cv2.moments(edges_escudo, binaryImage=True)
    if momentos["m00"] > 0:
        cx_esc = int(momentos["m10"] / momentos["m00"])
        cy_esc = int(momentos["m01"] / momentos["m00"])
    else:
        cx_esc, cy_esc = ncx, ncy

    qcx = int(cx_esc * 0.75 + ncx * 0.25)
    qcy = int(cy_esc * 0.75 + ncy * 0.25)

    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blur, 50, 140)

    radios_borde = []
    for ang in range(0, 360, 10):
        rad = math.radians(ang)
        for rr in range(int(r_ext * 0.72), int(r_ext * 0.56), -1):
            px = int(qcx + rr * math.cos(rad))
            py = int(qcy + rr * math.sin(rad))
            if 0 <= px < w and 0 <= py < h and edges[py, px] > 0:
                radios_borde.append(rr)
                break

    if len(radios_borde) >= 12:
        r_med = int(np.median(radios_borde) * 0.98)
        r_oct = int(np.clip(r_med, r_ext * 0.59, r_ext * 0.63))
    else:
        r_oct = int(r_ext * 0.615)

    return qcx, qcy, r_oct


def detectar_rotacion_octagono(
    lienzo_rgb: np.ndarray, qcx: int, qcy: int, r_oct: int
) -> float:
    """
    Detecta la inclinación fina del punzón en el rango (-22.5° a +22.5°)
    midiendo los segmentos rectos del octágono.
    """
    gray = cv2.cvtColor(lienzo_rgb, cv2.COLOR_RGB2GRAY)
    h, w = gray.shape[:2]

    mask_anillo = np.zeros((h, w), dtype=np.uint8)
    cv2.circle(mask_anillo, (qcx, qcy), int(r_oct * 1.15), 255, -1)
    cv2.circle(mask_anillo, (qcx, qcy), int(r_oct * 0.92), 0, -1)

    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blur, 45, 135)
    edges_anillo = cv2.bitwise_and(edges, edges, mask=mask_anillo)

    lineas = cv2.HoughLinesP(
        edges_anillo,
        rho=1,
        theta=np.pi / 360,
        threshold=40,
        minLineLength=int(r_oct * 0.22),
        maxLineGap=15,
    )

    if lineas is None:
        return 0.0

    desviaciones = []
    for linea in np.reshape(lineas, (-1, 4)):
        x1, y1, x2, y2 = linea
        ang = math.degrees(math.atan2(y2 - y1, x2 - x1))
        diff = ((ang + 22.5) % 45.0) - 22.5
        desviaciones.append(diff)

    if len(desviaciones) >= 3:
        return float(np.median(desviaciones))
    return 0.0


def orientar_arriba_escudo(
    lienzo_rgb: np.ndarray, qcx: int, qcy: int, r_oct: int
) -> int:
    """
    Orienta el punzón en 0°, 90°, 180° o 270° sin imagen referencial.
    Usa CLAHE para reducir el efecto de sombras laterales antes de medir simetría.
    """
    gray = cv2.cvtColor(lienzo_rgb, cv2.COLOR_RGB2GRAY)
    h, w = gray.shape[:2]

    rad_esc = int(r_oct * 0.62)
    x1, y1 = max(0, qcx - rad_esc), max(0, qcy - rad_esc)
    x2, y2 = min(w, qcx + rad_esc), min(h, qcy + rad_esc)
    crop = gray[y1:y2, x1:x2]

    if crop.size == 0:
        return 0

    tam = 160
    crop_resized = cv2.resize(crop, (tam, tam))
    centro_t = (tam // 2, tam // 2)

    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    crop_eq = clahe.apply(crop_resized)

    mask_circ = np.zeros((tam, tam), dtype=np.uint8)
    cv2.circle(mask_circ, centro_t, int(tam * 0.45), 255, -1)

    mejor_angulo = 0
    mejor_score = -1.0

    for ang in (0, 90, 180, 270):
        if ang == 0:
            rot = crop_eq
        elif ang == 90:
            rot = cv2.rotate(crop_eq, cv2.ROTATE_90_CLOCKWISE)
        elif ang == 180:
            rot = cv2.rotate(crop_eq, cv2.ROTATE_180)
        else:
            rot = cv2.rotate(crop_eq, cv2.ROTATE_90_COUNTERCLOCKWISE)

        edges = cv2.Canny(cv2.GaussianBlur(rot, (3, 3), 0), 50, 150)
        edges = cv2.bitwise_and(edges, edges, mask=mask_circ)

        izq = edges[:, : tam // 2]
        der = cv2.flip(edges[:, tam // 2 :], 1)
        simetria = np.sum((izq > 0) & (der > 0)) / (np.sum(edges > 0) + 1e-6)

        sup = np.sum(edges[: tam // 2, :] > 0)
        inf = np.sum(edges[tam // 2 :, :] > 0)
        factor_vertical = 1.0 if inf >= sup else 0.75

        bonus_0 = 1.02 if ang == 0 else 1.0
        score = float(simetria * factor_vertical * bonus_0)

        if score > mejor_score:
            mejor_score = score
            mejor_angulo = ang

    return mejor_angulo


def procesar_punzon(
    ruta_imagen: str | Path,
    tolerancia_grados: int = 5,
    factor_octagono: float = 0.0,
    offset_x: int = 0,
    offset_y: int = 0,
    corregir_rotacion: bool = True,
    rotacion_extra: int = 0,
) -> Image.Image:
    """Ejecuta el flujo completo de detección, alineación y trazado de guías."""
    ruta_imagen = str(ruta_imagen)
    img_bgr = cv2.imread(ruta_imagen)
    if img_bgr is None:
        raise ValueError(
            f"No se pudo decodificar la imagen (formato inválido o archivo corrupto): {ruta_imagen}"
        )

    h, w = img_bgr.shape[:2]

    # 1. Detectar círculo exterior completo
    cx, cy, r = detectar_circulo_exterior(img_bgr)

    # 2. Máscara circular sobre fondo blanco limpio
    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.circle(mask, (cx, cy), r, 255, -1)
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    fondo_blanco = np.full_like(img_rgb, 255)
    recortada = np.where(mask[:, :, None] == 255, img_rgb, fondo_blanco)

    # Margen ampliado para acomodar etiquetas de alta visibilidad sin recortes
    pad = int(r * 1.50)
    lado = pad * 2
    lienzo = np.full((lado, lado, 3), 255, dtype=np.uint8)

    src_x1, src_y1 = max(0, cx - pad), max(0, cy - pad)
    src_x2, src_y2 = min(w, cx + pad), min(h, cy + pad)

    dst_x1 = src_x1 - (cx - pad)
    dst_y1 = src_y1 - (cy - pad)
    dst_x2 = dst_x1 + (src_x2 - src_x1)
    dst_y2 = dst_y1 + (src_y2 - src_y1)

    lienzo[dst_y1:dst_y2, dst_x1:dst_x2] = recortada[src_y1:src_y2, src_x1:src_x2]
    ncx, ncy = pad, pad

    # 3. Detección automática del centro (por escudo) y radio del octágono
    auto_qcx, auto_qcy, auto_r_oct = detectar_caja_octagono(lienzo, ncx, ncy, r)
    qcx = auto_qcx + offset_x
    qcy = auto_qcy + offset_y
    r_oct = int(r * factor_octagono) if factor_octagono > 0 else auto_r_oct

    # 4. Detectar y corregir rotación fina (-22.5° a +22.5°) y orientación gruesa
    angulo_rot = 0.0
    giro_90 = 0
    if corregir_rotacion:
        angulo_rot = detectar_rotacion_octagono(lienzo, qcx, qcy, r_oct)
        if abs(angulo_rot) > 0.3:
            m_rot = cv2.getRotationMatrix2D((qcx, qcy), angulo_rot, 1.0)
            lienzo = cv2.warpAffine(
                lienzo,
                m_rot,
                (lado, lado),
                flags=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=(255, 255, 255),
            )
            auto_qcx, auto_qcy, auto_r_oct = detectar_caja_octagono(lienzo, ncx, ncy, r)
            qcx = auto_qcx + offset_x
            qcy = auto_qcy + offset_y
            r_oct = int(r * factor_octagono) if factor_octagono > 0 else auto_r_oct

        giro_90 = orientar_arriba_escudo(lienzo, qcx, qcy, r_oct)
        if giro_90 != 0:
            m_90 = cv2.getRotationMatrix2D((qcx, qcy), -giro_90, 1.0)
            lienzo = cv2.warpAffine(
                lienzo,
                m_90,
                (lado, lado),
                flags=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=(255, 255, 255),
            )
            auto_qcx, auto_qcy, auto_r_oct = detectar_caja_octagono(lienzo, ncx, ncy, r)
            qcx = auto_qcx + offset_x
            qcy = auto_qcy + offset_y
            r_oct = int(r * factor_octagono) if factor_octagono > 0 else auto_r_oct

    if rotacion_extra != 0:
        m_ext = cv2.getRotationMatrix2D((qcx, qcy), -rotacion_extra, 1.0)
        lienzo = cv2.warpAffine(
            lienzo,
            m_ext,
            (lado, lado),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(255, 255, 255),
        )
        auto_qcx, auto_qcy, auto_r_oct = detectar_caja_octagono(lienzo, ncx, ncy, r)
        qcx = auto_qcx + offset_x
        qcy = auto_qcy + offset_y
        r_oct = int(r * factor_octagono) if factor_octagono > 0 else auto_r_oct

    # 5. Dibujar guías con Pillow
    pil_img = Image.fromarray(lienzo)
    draw = ImageDraw.Draw(pil_img)

    tam_fuente = max(48, int(r * 0.15))
    fuente = cargar_fuente(tam_fuente)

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

    largo_linea = int(r * 1.32)
    margen_texto = max(8, int(tam_fuente * 0.2))
    for ang in range(0, 360, 45):
        rad = math.radians(-ang - 90)
        x_end = qcx + int(largo_linea * math.cos(rad))
        y_end = qcy + int(largo_linea * math.sin(rad))
        grosor_linea = 4 if ang % 90 == 0 else 3
        draw.line([(qcx, qcy), (x_end, y_end)], fill=(180, 30, 30), width=grosor_linea)

        tx = qcx + int((r * 1.05) * math.cos(rad))
        ty = qcy + int((r * 1.05) * math.sin(rad))
        texto = f"{ang}°"
        bbox = draw.textbbox((0, 0), texto, font=fuente)
        tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
        pos_x = min(max(margen_texto, tx - tw / 2), lado - tw - margen_texto)
        pos_y = min(max(margen_texto, ty - th / 2), lado - th - margen_texto)

        # Halo blanco ligero para mejorar contraste sobre metal o líneas
        for dx, dy in ((-2, 0), (2, 0), (0, -2), (0, 2)):
            draw.text((pos_x + dx, pos_y + dy), texto, fill=(255, 255, 255), font=fuente)
        draw.text((pos_x, pos_y), texto, fill=(220, 0, 0), font=fuente)

    for delta in (-tolerancia_grados, tolerancia_grados):
        for base in (0, 180):
            rad = math.radians(base + delta - 90)
            x_end = qcx + int(r * 1.05 * math.cos(rad))
            y_end = qcy + int(r * 1.05 * math.sin(rad))
            draw.line([(qcx, qcy), (x_end, y_end)], fill=(255, 190, 0), width=3)

    print(
        f"[DEBUG PUNZON] w={w} h={h} cx={cx} cy={cy} r={r} "
        f"qcx={qcx} qcy={qcy} r_oct={r_oct} "
        f"angulo_rot={angulo_rot:.2f} giro_90={giro_90}",
        flush=True,
    )

    return pil_img


@app.get("/")
def health_check():
    """Endpoint de verificación para Render."""
    return {"status": "ok", "servicio": "API Procesador de Punzones"}


@app.get("/imagen/{imagen_id}")
def obtener_imagen_temporal(imagen_id: str):
    """Devuelve una imagen PNG temporal mediante su identificador."""
    with LOCK_IMAGENES:
        imagen = IMAGENES_TEMPORALES.get(imagen_id)

        if imagen is None:
            raise HTTPException(status_code=404, detail="Imagen no encontrada o expirada.")

        if imagen["expira"] <= time.time():
            del IMAGENES_TEMPORALES[imagen_id]
            raise HTTPException(status_code=404, detail="La imagen ha expirado.")

        contenido = imagen["bytes"]

    return Response(
        content=contenido,
        media_type="image/png",
        headers={"Cache-Control": "no-store"},
    )


@app.post("/procesar")
async def endpoint_procesar_punzon(
    file: UploadFile = File(...),
    tolerancia_grados: int = Form(5),
    factor_octagono: float = Form(0.0),
    offset_x: int = Form(0),
    offset_y: int = Form(0),
    corregir_rotacion: bool = Form(True),
    rotacion_extra: int = Form(0),
):
    """Recibe una imagen de punzón como archivo multipart y devuelve el PNG procesado."""
    contenido = await file.read()
    if not contenido:
        raise HTTPException(status_code=400, detail="El archivo enviado está vacío.")

    sufijo = Path(file.filename or "imagen.jpg").suffix or ".jpg"
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=sufijo) as tmp:
            tmp.write(contenido)
            tmp_path = tmp.name

        resultado = procesar_punzon(
            ruta_imagen=tmp_path,
            tolerancia_grados=tolerancia_grados,
            factor_octagono=factor_octagono,
            offset_x=offset_x,
            offset_y=offset_y,
            corregir_rotacion=corregir_rotacion,
            rotacion_extra=rotacion_extra,
        )

        buffer = io.BytesIO()
        resultado.save(buffer, format="PNG")
        return Response(content=buffer.getvalue(), media_type="image/png")

    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Error procesando la imagen: {exc}") from exc
    finally:
        if tmp_path and os.path.exists(tmp_path):
            os.remove(tmp_path)


@app.post("/procesar-raw")
async def endpoint_procesar_raw(request: Request):
    """Recibe los bytes crudos de la imagen en el body y devuelve el PNG procesado."""
    contenido = await request.body()
    if not contenido:
        raise HTTPException(status_code=400, detail="El cuerpo de la petición está vacío.")

    if contenido.startswith(b"data:") and b"," in contenido:
        contenido = base64.b64decode(contenido.split(b",", 1)[1].strip())
    elif not (contenido.startswith(b"\xff\xd8") or contenido.startswith(b"\x89PNG")):
        try:
            texto = contenido.decode("ascii", errors="ignore").strip()
            if texto:
                contenido = base64.b64decode("".join(texto.split()))
        except Exception:
            pass

    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as tmp:
            tmp.write(contenido)
            tmp_path = tmp.name

        resultado = procesar_punzon(
            ruta_imagen=tmp_path,
            tolerancia_grados=5,
            factor_octagono=0.0,
            offset_x=0,
            offset_y=0,
            corregir_rotacion=True,
            rotacion_extra=0,
        )

        buffer = io.BytesIO()
        resultado.save(buffer, format="PNG")
        return Response(content=buffer.getvalue(), media_type="image/png")

    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Error procesando la imagen: {exc}") from exc
    finally:
        if tmp_path and os.path.exists(tmp_path):
            os.remove(tmp_path)


@app.post("/procesar-base64")
async def endpoint_procesar_base64(payload: ImagenBase64Request):
    """Recibe una imagen en Base64 dentro de un JSON y devuelve el PNG procesado."""
    datos_b64 = (payload.imagen_base64 or "").strip()
    if not datos_b64:
        raise HTTPException(status_code=400, detail="El campo 'imagen_base64' está vacío.")

    # Si viene con prefijo data URI (ej. data:image/jpeg;base64,...), lo quitamos
    if "," in datos_b64:
        datos_b64 = datos_b64.split(",", 1)[1].strip()

    try:
        contenido = base64.b64decode(datos_b64, validate=True)
    except Exception:
        # Fallback por si Power Automate añade saltos de línea o espacios
        try:
            datos_limpios = "".join(datos_b64.split())
            contenido = base64.b64decode(datos_limpios)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Base64 inválido: {exc}") from exc

    if not contenido:
        raise HTTPException(status_code=400, detail="La imagen decodificada está vacía.")

    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as tmp:
            tmp.write(contenido)
            tmp_path = tmp.name

        resultado = procesar_punzon(
            ruta_imagen=tmp_path,
            tolerancia_grados=payload.tolerancia_grados,
            factor_octagono=payload.factor_octagono,
            offset_x=payload.offset_x,
            offset_y=payload.offset_y,
            corregir_rotacion=payload.corregir_rotacion,
            rotacion_extra=payload.rotacion_extra,
        )

        buffer = io.BytesIO()
        resultado.save(buffer, format="PNG")
        png_bytes = buffer.getvalue()

        imagen_id = guardar_imagen_temporal(png_bytes)

        return Response(
            content=png_bytes,
            media_type="image/png",
            headers={
                "X-Imagen-Id": imagen_id,
                "Cache-Control": "no-store",
            },
        )

    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Error procesando la imagen: {exc}") from exc
    finally:
        if tmp_path and os.path.exists(tmp_path):
            os.remove(tmp_path)
