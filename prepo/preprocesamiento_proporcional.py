#!/usr/bin/env python3
"""
preprocesamiento_proporcional.py
--------------------------------
Preprocesa imágenes de protoboards (breadboards) para que TODAS salgan con
el mismo tamaño de imagen, pero conservando la proporción real entre modelos:

  1. Detecta el contorno de la protoboard (misma lógica del script original).
  2. Elimina el fondo.
  3. Endereza la board con una transformación de perspectiva.
  4. La reescala usando UNA ESCALA FÍSICA COMÚN (px por cm en la salida), de
     modo que una board pequeña se vea pequeña y una grande se vea grande.
  5. La centra sobre un lienzo NEGRO de tamaño fijo (ancho x alto).

¿Cómo se conoce el tamaño real de cada board? (prioridad de arriba hacia abajo)
  --dims-cm L A           Dimensiones reales manuales (cm).
  --modelo 830|400|170    Modelo del catálogo (ver CATALOGO_CM más abajo).
  --px-por-cm-entrada N   Calibración: píxeles por cm en la foto original
                          (válido si la distancia de captura es constante).
  (nada de lo anterior)   Modo auto: se elige el modelo del catálogo cuya
                          relación de aspecto (largo/ancho) sea más cercana.

Uso:
    python preprocesamiento_proporcional.py entrada.jpg salida.png
    python preprocesamiento_proporcional.py entrada.jpg salida.png --ancho 1024 --alto 1024
    python preprocesamiento_proporcional.py entrada.jpg salida.png --modelo 400
    python preprocesamiento_proporcional.py carpeta_in/ carpeta_out/ --px-por-cm-entrada 38
    python preprocesamiento_proporcional.py entrada.jpg salida.png --debug

Requisitos:
    pip install opencv-python numpy --break-system-packages
"""

import argparse
import math
import os
import sys

import cv2
import numpy as np

# ---------------------------------------------------------------------------
# Catálogo de modelos: (largo_cm, ancho_cm). Edítalo con tus modelos reales.
# El de 830 puntos (16.5 x 5.5 cm) es el estándar; los demás son valores
# típicos aproximados: verifícalos con tus boards.
# ---------------------------------------------------------------------------
CATALOGO_CM = {
    "830": (16.5, 5.5),
    "400": (8.5, 5.5),
    "170": (4.7, 3.5),
}

EXTENSIONES = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp")


# ===========================================================================
# Detección y eliminación de fondo (lógica del script original)
# ===========================================================================
def ordenar_puntos(pts):
    """Ordena 4 puntos: sup-izq, sup-der, inf-der, inf-izq."""
    pts = pts.reshape(4, 2)
    ordenado = np.zeros((4, 2), dtype="float32")

    suma = pts.sum(axis=1)
    ordenado[0] = pts[np.argmin(suma)]
    ordenado[2] = pts[np.argmax(suma)]

    diferencia = np.diff(pts, axis=1)
    ordenado[1] = pts[np.argmin(diferencia)]
    ordenado[3] = pts[np.argmax(diferencia)]

    return ordenado


def encontrar_contorno_protoboard(imagen, area_min_frac=0.02, ruta_debug=None):
    """
    Encuentra el contorno más probable de la protoboard.
    Devuelve un cuadrilátero (4 puntos) o None.

    area_min_frac: área mínima del contorno como fracción de la imagen.
    (El original usaba 0.10, pero con una board pequeña fotografiada a
    distancia constante ocupa poco del cuadro y se descartaba.)
    """
    gris = cv2.cvtColor(imagen, cv2.COLOR_BGR2GRAY)
    gris_suavizado = cv2.GaussianBlur(gris, (5, 5), 0)

    bordes = cv2.Canny(gris_suavizado, 50, 150)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9))
    bordes_cerrados = cv2.morphologyEx(bordes, cv2.MORPH_CLOSE, kernel, iterations=2)

    if ruta_debug:
        cv2.imwrite(ruta_debug + "_bordes.png", bordes_cerrados)

    contornos, _ = cv2.findContours(
        bordes_cerrados, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    if not contornos:
        return None

    contornos = sorted(contornos, key=cv2.contourArea, reverse=True)
    area_imagen = imagen.shape[0] * imagen.shape[1]
    area_minima = area_imagen * area_min_frac

    for contorno in contornos[:10]:
        area = cv2.contourArea(contorno)
        if area < area_minima:
            continue
        perimetro = cv2.arcLength(contorno, True)
        aprox = cv2.approxPolyDP(contorno, 0.02 * perimetro, True)
        if len(aprox) == 4:
            return aprox

    contorno_mayor = contornos[0]
    if cv2.contourArea(contorno_mayor) < area_minima:
        return None

    rect = cv2.minAreaRect(contorno_mayor)
    box = cv2.boxPoints(rect)
    return np.intp(box).reshape(4, 1, 2)


def eliminar_fondo(imagen, contorno):
    """Deja solo la región del contorno; el resto queda en negro."""
    mascara = np.zeros(imagen.shape[:2], dtype=np.uint8)
    cv2.drawContours(mascara, [contorno], -1, 255, thickness=cv2.FILLED)
    mascara = cv2.GaussianBlur(mascara, (5, 5), 0)
    _, mascara = cv2.threshold(mascara, 127, 255, cv2.THRESH_BINARY)
    sin_fondo = cv2.bitwise_and(imagen, imagen, mask=mascara)
    return sin_fondo, mascara


# ===========================================================================
# Geometría y escala
# ===========================================================================
def medir_cuadrilatero(puntos):
    """Ancho y alto promedio (en px) de un cuadrilátero ordenado TL,TR,BR,BL."""
    tl, tr, br, bl = puntos
    ancho = (np.linalg.norm(tr - tl) + np.linalg.norm(br - bl)) / 2.0
    alto = (np.linalg.norm(bl - tl) + np.linalg.norm(br - tr)) / 2.0
    return float(ancho), float(alto)


def orientar_horizontal(puntos):
    """Rota el orden de las esquinas para que el lado largo quede horizontal."""
    ancho, alto = medir_cuadrilatero(puntos)
    if alto > ancho:
        puntos = np.roll(puntos, -1, axis=0)
    return puntos


def determinar_dimensiones_cm(largo_px, corto_px, modelo, dims_cm, px_por_cm):
    """
    Devuelve ((largo_cm, ancho_cm), descripcion_de_la_fuente).
    largo_px / corto_px: medidas de la board en la foto (para auto/calibración).
    """
    if dims_cm:
        largo, ancho = sorted(dims_cm, reverse=True)
        return (largo, ancho), "dimensiones manuales"

    if modelo:
        return CATALOGO_CM[modelo], f"modelo {modelo}"

    if px_por_cm:
        return (largo_px / px_por_cm, corto_px / px_por_cm), (
            f"calibración ({px_por_cm} px/cm en la entrada)"
        )

    # Modo auto: modelo con relación de aspecto más cercana
    ratio = largo_px / max(corto_px, 1e-6)
    mejor = min(
        CATALOGO_CM,
        key=lambda k: abs(math.log(ratio) - math.log(CATALOGO_CM[k][0] / CATALOGO_CM[k][1])),
    )
    return CATALOGO_CM[mejor], f"auto -> modelo {mejor} (aspecto medido {ratio:.2f})"


def escala_salida_px_por_cm(ancho_lienzo, alto_lienzo, ref_cm, margen):
    """
    Escala común (px por cm) del lienzo de salida. La board de referencia
    (la más grande esperada, en horizontal) ocupa 'margen' del lienzo.
    """
    largo_ref, ancho_ref = ref_cm
    return min(ancho_lienzo * margen / largo_ref, alto_lienzo * margen / ancho_ref)


def enderezar_board(imagen, puntos, ancho_px, alto_px):
    """
    Perspectiva a resolución nativa y luego resize a (ancho_px, alto_px).
    Hacerlo en dos pasos evita aliasing al reducir mucho la imagen.
    """
    ancho_nat, alto_nat = medir_cuadrilatero(puntos)
    ancho_nat = max(int(round(ancho_nat)), 2)
    alto_nat = max(int(round(alto_nat)), 2)

    destino = np.array(
        [[0, 0], [ancho_nat - 1, 0], [ancho_nat - 1, alto_nat - 1], [0, alto_nat - 1]],
        dtype="float32",
    )
    matriz = cv2.getPerspectiveTransform(puntos, destino)
    nativa = cv2.warpPerspective(imagen, matriz, (ancho_nat, alto_nat))

    interp = cv2.INTER_AREA if ancho_px < ancho_nat else cv2.INTER_CUBIC
    return cv2.resize(nativa, (ancho_px, alto_px), interpolation=interp)


def componer_lienzo(board, ancho_lienzo, alto_lienzo):
    """Pega la board centrada sobre un lienzo negro de tamaño fijo."""
    lienzo = np.zeros((alto_lienzo, ancho_lienzo, 3), dtype=np.uint8)
    h, w = board.shape[:2]

    # Tope de seguridad: si no cabe, se reduce (se rompe la proporción global).
    if w > ancho_lienzo or h > alto_lienzo:
        f = min(ancho_lienzo / w, alto_lienzo / h)
        board = cv2.resize(
            board, (max(1, int(w * f)), max(1, int(h * f))), interpolation=cv2.INTER_AREA
        )
        h, w = board.shape[:2]
        print("  AVISO: la board excede el lienzo; se aplicó un tope de seguridad "
              "(esta imagen no conserva la proporción común).")

    x0 = (ancho_lienzo - w) // 2
    y0 = (alto_lienzo - h) // 2
    lienzo[y0:y0 + h, x0:x0 + w] = board
    return lienzo


# ===========================================================================
# Pipeline
# ===========================================================================
def procesar_imagen(ruta_entrada, ruta_salida, args):
    imagen = cv2.imread(ruta_entrada)
    if imagen is None:
        print(f"  ERROR: no se pudo leer '{ruta_entrada}'")
        return False

    base_debug = os.path.splitext(ruta_salida)[0] + "_debug" if args.debug else None

    contorno = encontrar_contorno_protoboard(
        imagen, area_min_frac=args.area_min, ruta_debug=base_debug
    )
    if contorno is None:
        print("  ERROR: no se detectó la protoboard. Mejora el contraste con el fondo "
              "o baja --area-min.")
        return False

    # 1) Quitar fondo
    sin_fondo, mascara = eliminar_fondo(imagen, contorno)

    # 2) Esquinas ordenadas y orientadas con el lado largo en horizontal
    puntos = orientar_horizontal(ordenar_puntos(contorno.astype("float32")))
    largo_px, corto_px = medir_cuadrilatero(puntos)

    # 3) Tamaño real y escala común de salida
    (largo_cm, ancho_cm), fuente = determinar_dimensiones_cm(
        largo_px, corto_px, args.modelo, args.dims_cm, args.px_por_cm_entrada
    )
    px_cm = escala_salida_px_por_cm(
        args.ancho, args.alto, CATALOGO_CM[args.ref_modelo], args.margen
    )
    w_out = max(int(round(largo_cm * px_cm)), 2)
    h_out = max(int(round(ancho_cm * px_cm)), 2)

    # 4) Enderezar, reescalar con la escala común y centrar en lienzo negro
    board = enderezar_board(sin_fondo, puntos, w_out, h_out)
    resultado = componer_lienzo(board, args.ancho, args.alto)

    cv2.imwrite(ruta_salida, resultado)
    print(f"  Board {largo_cm:.1f} x {ancho_cm:.1f} cm [{fuente}] -> "
          f"{w_out}x{h_out}px dentro de {args.ancho}x{args.alto} | {ruta_salida}")

    if args.debug:
        cv2.imwrite(base_debug + "_mascara.png", mascara)
        cv2.imwrite(base_debug + "_sin_fondo.png", sin_fondo)
        dibujo = imagen.copy()
        cv2.drawContours(dibujo, [contorno], -1, (0, 255, 0), 3)
        cv2.imwrite(base_debug + "_contorno.png", dibujo)
    return True


def main():
    p = argparse.ArgumentParser(
        description="Detecta protoboards, quita el fondo y las deja en un lienzo "
                    "negro de tamaño fijo con escala física común entre modelos."
    )
    p.add_argument("entrada", help="Imagen de entrada o carpeta con imágenes")
    p.add_argument("salida", help="Imagen de salida (.png) o carpeta de salida")
    p.add_argument("--ancho", type=int, default=640, help="Ancho del lienzo de salida (default 640)")
    p.add_argument("--alto", type=int, default=640, help="Alto del lienzo de salida (default 640)")
    p.add_argument("--modelo", choices=sorted(CATALOGO_CM), help="Modelo de board conocido")
    p.add_argument("--dims-cm", type=float, nargs=2, metavar=("LARGO", "ANCHO"),
                   help="Dimensiones reales de la board en cm")
    p.add_argument("--px-por-cm-entrada", type=float,
                   help="Calibración: px por cm en la foto original (distancia constante)")
    p.add_argument("--ref-modelo", choices=sorted(CATALOGO_CM), default="830",
                   help="Board que define la escala (la más grande esperada). Default 830")
    p.add_argument("--margen", type=float, default=0.95,
                   help="Fracción del lienzo que ocupa la board de referencia (default 0.95)")
    p.add_argument("--area-min", type=float, default=0.02,
                   help="Área mínima del contorno como fracción de la imagen (default 0.02)")
    p.add_argument("--debug", action="store_true", help="Guarda imágenes intermedias")
    args = p.parse_args()

    if not os.path.exists(args.entrada):
        print(f"Error: no existe '{args.entrada}'")
        sys.exit(1)

    if os.path.isdir(args.entrada):
        os.makedirs(args.salida, exist_ok=True)
        archivos = sorted(f for f in os.listdir(args.entrada) if f.lower().endswith(EXTENSIONES))
        if not archivos:
            print("No se encontraron imágenes en la carpeta de entrada.")
            sys.exit(1)
        ok = 0
        for nombre in archivos:
            print(f"[{nombre}]")
            destino = os.path.join(args.salida, os.path.splitext(nombre)[0] + ".png")
            ok += procesar_imagen(os.path.join(args.entrada, nombre), destino, args)
        print(f"\nProcesadas correctamente: {ok}/{len(archivos)}")
        sys.exit(0 if ok == len(archivos) else 2)
    else:
        carpeta = os.path.dirname(os.path.abspath(args.salida))
        os.makedirs(carpeta, exist_ok=True)
        sys.exit(0 if procesar_imagen(args.entrada, args.salida, args) else 1)


if __name__ == "__main__":
    main()
