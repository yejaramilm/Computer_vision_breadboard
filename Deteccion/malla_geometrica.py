import cv2
import numpy as np
import json
import re
import argparse
from pathlib import Path


def parse_args():
    parser = argparse.ArgumentParser(
        description="Construye la malla geometrica a partir de orificios detectados."
    )
    parser.add_argument(
        "--detections-json",
        default="Deteccion/orificios_etiquetados.json",
        help="JSON generado por detectar_orificios1.py.",
    )
    parser.add_argument(
        "--image",
        default="prepo/Tomadas/recorte10.png",
        help="Imagen sobre la que se dibuja la malla.",
    )
    parser.add_argument(
        "--output-dir",
        default="Deteccion",
        help="Carpeta donde se guardan malla_geometrica.* y visualizaciones.",
    )
    parser.add_argument(
        "--no-demo",
        action="store_true",
        help="No genera la visualizacion de ejemplo DIP-8.",
    )
    return parser.parse_args()


args = parse_args()
output_dir = Path(args.output_dir)
output_dir.mkdir(parents=True, exist_ok=True)

# ===========================================================
# 1) CARGAR ORIFICIOS YA DETECTADOS Y ETIQUETADOS
#    (salida del script anterior: orificios_etiquetados.json)
# ===========================================================
with open(args.detections_json) as f:
    detecciones = json.load(f)

#img = cv2.imread("Deteccion//imagenes//protoboard11.jpg")
#img = cv2.imread("prepo//prueba1.png")
img = cv2.imread(args.image)
if img is None:
    raise FileNotFoundError(f"No se pudo leer la imagen de entrada: {args.image}")

def parse_label(label):
    """'a12' -> ('a', 12) ; 'PWR_T+_5' -> ('PWR_T+', 5)"""
    if label.startswith("PWR"):
        row, col = label.rsplit("_", 1)
        return row, int(col)
    m = re.match(r"^([a-z]+)(\d+)$", label)
    return m.group(1), int(m.group(2))

# Separar bloque central (a-j, filas con letra simple) de rieles (PWR_*)
MAIN_ROWS = list("abcdefghij")
central = {r: {} for r in MAIN_ROWS}
power = {}

for d in detecciones:
    row, col = parse_label(d["label"])
    if row in MAIN_ROWS:
        central[row][col] = (d["x"], d["y"])
    else:
        power.setdefault(row, {})[col] = (d["x"], d["y"])

# ===========================================================
# 2) AJUSTAR UN MODELO LINEAL POR FILA: x(col), y(col)
#    Se ajusta POR FILA (no global) porque cada fila fisica de
#    la protoboard tiene su propio pitch/inclinacion exacta;
#    un ajuste global mezcla filas y pierde precision.
# ===========================================================
row_models = {}  # letra -> dict con coef para x(col) e y(col)

for row, cols in central.items():
    cols_idx = sorted(cols.keys())
    if len(cols_idx) < 2:
        continue
    xs = np.array([cols[c][0] for c in cols_idx])
    ys = np.array([cols[c][1] for c in cols_idx])
    cs = np.array(cols_idx, dtype=float)

    # x = m_x*col + b_x   (pitch real de esa fila)
    m_x, b_x = np.polyfit(cs, xs, 1)
    # y = m_y*col + b_y   (correccion por leve rotacion de la foto)
    m_y, b_y = np.polyfit(cs, ys, 1)

    row_models[row] = (m_x, b_x, m_y, b_y)

# Para filas sin suficientes datos (no deberia pasar, pero por seguridad)
# se usa el promedio de los modelos de las demas filas.
if any(r not in row_models for r in MAIN_ROWS):
    avg = np.mean(list(row_models.values()), axis=0)
    for r in MAIN_ROWS:
        row_models.setdefault(r, tuple(avg))

def ideal_pos(row_letra, col):
    """Posicion IDEAL (x,y) en pixeles para cualquier (fila, columna)
    del bloque central, exista o no una deteccion real ahi."""
    m_x, b_x, m_y, b_y = row_models[row_letra]
    x = m_x * col + b_x
    y = m_y * col + b_y
    return x, y

# ===========================================================
# 3) CONSTRUIR LA MALLA COMPLETA (a1..j30) Y CLASIFICAR CADA NODO
#    - "detectado": el blob detector lo encontro cerca de su posicion ideal
#    - "inferido":  no se detecto, pero la malla predice que deberia existir
# ===========================================================
# N_COLS se detecta automaticamente a partir de los datos (no se asume 30
# fijo): se toma la mediana de columnas detectadas en las filas del bloque
# central, para que el mismo codigo sirva para mini (17), estandar (30) o
# full-size (~63) sin tocar nada.
N_COLS = int(np.median([max(cols.keys()) for cols in central.values() if cols]))
print(f"Columnas detectadas en el bloque central (N_COLS): {N_COLS}")
TOL_PX = 10  # tolerancia para considerar que una deteccion coincide con el nodo ideal

malla = {}  # (row, col) -> {"x":..,"y":..,"estado": "detectado"/"inferido"}

for row in MAIN_ROWS:
    for col in range(1, N_COLS + 1):
        xi, yi = ideal_pos(row, col)
        if col in central[row]:
            xr, yr = central[row][col]
            dist = np.hypot(xr - xi, yr - yi)
            if dist <= TOL_PX:
                malla[(row, col)] = {"x": xr, "y": yr, "estado": "detectado"}
                continue
        # no hubo deteccion valida cerca -> se infiere la posicion por geometria
        malla[(row, col)] = {"x": xi, "y": yi, "estado": "inferido"}

n_det = sum(1 for v in malla.values() if v["estado"] == "detectado")
n_inf = sum(1 for v in malla.values() if v["estado"] == "inferido")
print(f"Nodos de la malla: {len(malla)}  (detectados: {n_det}, inferidos: {n_inf})")

# ===========================================================
# 4) VISUALIZAR LA MALLA COMPLETA SOBRE LA IMAGEN
# ===========================================================
resultado = img.copy()
for (row, col), info in malla.items():
    x, y = int(round(info["x"])), int(round(info["y"]))
    color = (0, 255, 0) if info["estado"] == "detectado" else (0, 200, 255)  # verde=detectado, naranja=inferido
    cv2.circle(resultado, (x, y), 4, color, -1)

basic_mesh_image = output_dir / "malla_geometrica.png"
cv2.imwrite(str(basic_mesh_image), resultado)

# ===========================================================
# 5) GUARDAR LA MALLA COMO MODELO REUTILIZABLE
# ===========================================================
malla_json = {f"{row}{col}": v for (row, col), v in malla.items()}
mesh_json_path = output_dir / "malla_geometrica.json"
with open(mesh_json_path, "w") as f:
    json.dump(malla_json, f, indent=2)

print(f"Listo: '{basic_mesh_image}' y '{mesh_json_path}'")

# ===========================================================
# 6) MODELAR LOS CANALES DE ALIMENTACION (+ / -)
#
#    Estos rieles NO tienen un pitch uniforme como el bloque
#    central: los orificios vienen en GRUPOS DE 5, con un salto
#    extra (aprox. el doble del pitch normal) entre cada grupo.
#    Por eso se ajusta un modelo periodico en vez de una simple
#    recta:
#
#       x(col) = x0 + P*(col-1) + G*floor((col-1)/5)
#       y(col) = y0 + m*(col-1)
#
#    P = pitch normal dentro de un grupo
#    G = salto EXTRA (mas alla de P) entre grupo y grupo
# ===========================================================
GROUP_SIZE = 5
power_models = {}   # nombre_riel -> dict con coef

for riel, cols in power.items():
    cols_idx = sorted(cols.keys())
    if len(cols_idx) < 3:
        continue
    xs = np.array([cols[c][0] for c in cols_idx])
    ys = np.array([cols[c][1] for c in cols_idx])
    c_arr = np.array(cols_idx, dtype=float) - 1          # 0-indexado
    group_term = np.floor(c_arr / GROUP_SIZE)

    # --- Ajuste ROBUSTO (2 pasadas) ---
    # Algunos rieles tienen un salto "raro" en el primer/ultimo orificio
    # (por el borde redondeado del board), que no es ni el pitch normal
    # ni el salto de grupo completo. Si se usa tal cual, distorsiona el
    # ajuste de TODA la fila. Por eso: ajustar, medir residuales, sacar
    # los puntos con residual alto y reajustar solo con los "buenos".
    Ax = np.column_stack([np.ones_like(c_arr), c_arr, group_term])
    coef_x, _, _, _ = np.linalg.lstsq(Ax, xs, rcond=None)
    residual = np.abs(Ax @ coef_x - xs)
    RESID_TOL = 6.0
    buenos = residual <= RESID_TOL
    if buenos.sum() >= 3 and buenos.sum() < len(xs):
        coef_x, _, _, _ = np.linalg.lstsq(Ax[buenos], xs[buenos], rcond=None)

    # y suele variar poco (solo por rotacion de la foto) -> lineal simple
    coef_y = np.polyfit(c_arr, ys, 1)  # [m, b]

    power_models[riel] = {"coef_x": coef_x, "coef_y": coef_y,
                           "n_cols": max(cols_idx)}

def ideal_pos_power(riel, col):
    """Posicion IDEAL (x,y) para cualquier columna de un riel de alimentacion."""
    c = col - 1
    x0, P, G = power_models[riel]["coef_x"]
    x = x0 + P * c + G * np.floor(c / GROUP_SIZE)
    m, b = power_models[riel]["coef_y"]
    y = m * c + b
    return x, y

# ---- Construir la malla de los rieles y anadirla a la malla general ----
TOL_PX_POWER = 14
for riel, modelo in power_models.items():
    n_cols = modelo["n_cols"]
    for col in range(1, n_cols + 1):
        xi, yi = ideal_pos_power(riel, col)
        estado = "inferido"
        if col in power[riel]:
            xr, yr = power[riel][col]
            if np.hypot(xr - xi, yr - yi) <= TOL_PX_POWER:
                xi, yi, estado = xr, yr, "detectado"
        malla_json[f"{riel}_{col}"] = {"x": float(xi), "y": float(yi), "estado": estado}

n_det_total = sum(1 for v in malla_json.values() if v["estado"] == "detectado")
n_inf_total = sum(1 for v in malla_json.values() if v["estado"] == "inferido")
print(f"\nMalla COMPLETA (bloque central + rieles): {len(malla_json)} nodos "
      f"(detectados: {n_det_total}, inferidos: {n_inf_total})")

# ---- Visualizar TODO junto (bloque central + rieles) ----
resultado_full = img.copy()
for label, info in malla_json.items():
    x, y = int(round(info["x"])), int(round(info["y"]))
    if label.startswith("PWR"):
        color = (255, 128, 0) if info["estado"] == "detectado" else (255, 0, 255)  # azul/violeta = riel
    else:
        color = (0, 255, 0) if info["estado"] == "detectado" else (0, 200, 255)   # verde/naranja = bloque central
    cv2.circle(resultado_full, (x, y), 4, color, -1)

complete_mesh_image = output_dir / "malla_geometrica_completa.png"
cv2.imwrite(str(complete_mesh_image), resultado_full)

with open(mesh_json_path, "w") as f:
    json.dump(malla_json, f, indent=2)

print(f"Listo: '{complete_mesh_image}' incluye bloque central + rieles de alimentacion")


# ===========================================================
# 6) USAR LA MALLA PARA UBICAR COMPONENTES ELECTRONICOS
#
#    Idea clave de una protoboard:
#    - Las columnas 1..30 de las filas a-b-c-d-e estan unidas
#      electricamente EN VERTICAL (mismo nodo electrico).
#    - Lo mismo para f-g-h-i-j en cada columna.
#    - a-e y f-j de la MISMA columna NO estan conectadas entre si
#      (ese es justamente el canal central para montar chips DIP).
#
#    Por lo tanto, para saber "donde puede ir un componente" lo
#    que realmente hay que verificar es en que columnas hay
#    orificios libres (no ocupados por otro componente ya
#    insertado) en el rango de filas que ese componente necesita.
# ===========================================================

def pin_pixel(label):
    """Devuelve (x,y) en pixeles de un pin dado su nombre de grilla, ej 'c14'."""
    return malla_json[label]["x"], malla_json[label]["y"]

def espacio_para_dip(n_pines, col_inicio, filas=("a", "e")):
    """
    Verifica si hay espacio libre para un chip DIP de n_pines patas
    (n_pines/2 por lado) empezando en la columna col_inicio, usando
    las filas 'a' y 'e' (las que quedan pegadas al canal central).
    Devuelve la lista de posiciones (pixeles) para cada pin, en
    orden estandar DIP (sentido antihorario desde la marca).
    """
    n_por_lado = n_pines // 2
    cols = range(col_inicio, col_inicio + n_por_lado)
    if max(cols) > N_COLS:
        return None  # no entra en el ancho de la protoboard

    lado_izq = [(filas[0], c) for c in cols]                 # fila 'a', de izq a der
    lado_der = [(filas[1], c) for c in reversed(cols)]        # fila 'e', de der a izq (pin 1 enfrentado)

    pines = lado_izq + lado_der
    return [(f"{r}{c}", *ideal_pos(r, c)) for r, c in pines]

def columnas_ocupadas(orificios_usados):
    """orificios_usados: set de labels (ej {'a5','b5','c5'}) ya tomados
    por otro componente. Sirve para no superponer componentes."""
    return set(orificios_usados)

# # ---- EJEMPLO: buscar espacio para un IC de 8 pines (DIP-8) ----
# if not args.no_demo:
#     ejemplo = espacio_para_dip(8, col_inicio=3, filas=("a", "e"))
#     print("\nEjemplo - posiciones para un DIP-8 empezando en columna 3:")
#     for label, x, y in ejemplo:
#         print(f"  {label}: ({x:.1f}, {y:.1f})")

#     # Visualizar el ejemplo sobre la imagen
#     demo = cv2.imread(str(basic_mesh_image))
#     for label, x, y in ejemplo:
#         cv2.circle(demo, (int(x), int(y)), 7, (255, 0, 255), 2)
#     demo_path = output_dir / "demo_dip8.png"
#     cv2.imwrite(str(demo_path), demo)
#     print(f"\nVisualizacion guardada en '{demo_path}' (circulos magenta = patas del DIP-8)")
