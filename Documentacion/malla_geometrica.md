# `malla_geometrica.py`

Construye un **modelo geométrico completo de la protoboard** (malla de nodos fila-columna con coordenadas en píxeles) a partir de los orificios ya detectados y etiquetados por `detectar_orificios.py` / `detectar_orificios_cli.py`.

La malla permite:

- Conocer la posición de **todos** los orificios esperados, incluso los que el detector no vio (tapados por un componente, sombras, ruido).
- Distinguir cada nodo como `detectado` (hay un orificio real cerca de lo que predice el modelo) o `inferido` (la posición sale solo de la geometría).
- Consultar coordenadas por etiqueta (`c14`, `PWR_T+_5`) y calcular dónde caerían las patas de un chip DIP.

---

## Posición en el pipeline

```
detectar_orificios(_cli).py  ──►  malla_geometrica.py  ──►  capa_ocupacion.py
   (blobs, filas, columnas)        (modelo geométrico)       (libre / ocupado)
   orificios_etiquetados.json      malla_geometrica.json     malla_con_ocupacion.json
```

---

## Requisitos

- Python 3.8+
- `opencv-python`, `numpy`
- Librería estándar: `json`, `re`

---

## Entradas

| Entrada | Descripción |
|---|---|
| `orificios_etiquetados.json` | Lista de `{"label", "x", "y"}` generada por el script de detección. Se lee **desde el directorio de trabajo actual**. |
| Imagen de fondo | Se carga con `cv2.imread("1791172593217_1R_1L_S.jpg")` (ruta fija en el código). Solo se usa para dibujar las visualizaciones; el modelo no depende de ella. Debe ser la misma imagen con la que se hizo la detección. |

> **Ojo con las rutas.** `detectar_orificios_cli.py` guarda `orificios_etiquetados.json` dentro de `--output-dir` (por defecto `Deteccion/`), pero `malla_geometrica.py` lo busca en el directorio actual. Ejecuta el script desde esa carpeta o copia el JSON junto al script.

### Formato de etiquetas esperado

| Zona | Formato | Ejemplos |
|---|---|---|
| Bloque central | `{letra}{columna}` | `a1`, `e17`, `j30` |
| Rieles de alimentación | `{nombre_riel}_{columna}` | `PWR_T+_5`, `PWR_B-_12`, `PWR3_9` |

Las letras se asignan **por posición** (de arriba hacia abajo en la imagen), no por lectura de las letras impresas en la placa.

---

## Ejecución

```bash
python malla_geometrica.py
```

No tiene argumentos de línea de comandos. Imprime en consola:

```
Columnas detectadas en el bloque central (N_COLS): 30
Nodos de la malla: 300  (detectados: 300, inferidos: 0)
Listo: 'malla_geometrica.png' y 'malla_geometrica.json'

Malla COMPLETA (bloque central + rieles): 406 nodos (detectados: 402, inferidos: 4)
Listo: 'malla_geometrica_completa.png' incluye bloque central + los 4 rieles de alimentacion
...
```

---

## Salidas

| Archivo | Contenido |
|---|---|
| `malla_geometrica.json` | Modelo final: un nodo por etiqueta con `x`, `y`, `estado`. Se escribe **dos veces**: primero solo el bloque central, luego se sobrescribe con bloque central + rieles. El archivo final es el completo. |
| `malla_geometrica.png` | Solo bloque central. Verde = detectado, naranja = inferido. |
| `malla_geometrica_completa.png` | Bloque central + rieles. Central: verde/naranja. Rieles: azul = detectado, violeta = inferido (colores BGR de OpenCV). |
| `demo_dip8.png` | Ejemplo de ubicación de un DIP-8: círculos magenta sobre `malla_geometrica.png`. |

### Esquema de `malla_geometrica.json`

```json
{
  "a1":        { "x": 76.81, "y": 128.07, "estado": "detectado" },
  "e17":       { "x": 511.2, "y": 207.6,  "estado": "inferido"  },
  "PWR_T+_6":  { "x": 232.4, "y": 55.3,   "estado": "inferido"  }
}
```

`capa_ocupacion.py` toma este archivo y le agrega `ocupado`, `razon` y `z_max` por nodo.

---

## Funcionamiento paso a paso

### 1. Carga y separación de zonas

`parse_label(label)` convierte una etiqueta en `(fila, columna)`:

- `"a12"` → `("a", 12)`
- `"PWR_T+_5"` → `("PWR_T+", 5)` (se separa con `rsplit("_", 1)` porque el nombre del riel contiene guiones bajos)

Las detecciones se reparten en dos diccionarios:

- `central[letra][col] = (x, y)` para las filas `a`–`j` (`MAIN_ROWS`).
- `power[riel][col] = (x, y)` para cualquier otra fila (los rieles).

### 2. Modelo lineal por fila (bloque central)

Para cada fila se ajustan por mínimos cuadrados (`np.polyfit`, grado 1) dos rectas:

```
x(col) = m_x · col + b_x      # pitch real de esa fila
y(col) = m_y · col + b_y      # corrige la leve rotación de la foto
```

Se ajusta **por fila** y no con un único modelo global fila-columna → posición, porque el pitch efectivo y la inclinación varían un poco entre filas (distorsión de lente, rotación). En pruebas, el ajuste global dejó residuales de hasta ~28 px; el ajuste por fila los reduce a valores despreciables.

`ideal_pos(fila, col)` devuelve la posición teórica `(x, y)` de cualquier nodo, exista o no una detección.

Filas con menos de 2 detecciones no pueden ajustarse; reciben el promedio de los modelos de las demás filas (ver [Limitaciones](#limitaciones-conocidas)).

### 3. Malla del bloque central

- `N_COLS` se calcula automáticamente: **mediana** del índice de columna máximo por fila. Así el mismo código sirve para mini (~17), estándar (30) o full-size (~63).
- Para cada `(fila, col)` con `col` en `1..N_COLS`:
  - Si existe una detección y está a ≤ `TOL_PX` (10 px) de la posición del modelo → **`detectado`**, con las coordenadas reales.
  - En cualquier otro caso → **`inferido`**, con las coordenadas del modelo.

### 4. Modelo periódico de los rieles de alimentación

Los orificios de los rieles vienen en **grupos de 5** con un salto extra entre grupos (≈ el doble del pitch normal), así que una recta no sirve. Se ajusta:

```
x(col) = x0 + P · (col-1) + G · floor((col-1) / 5)
y(col) = m · (col-1) + b
```

- `P`: pitch dentro de un grupo.
- `G`: salto **extra** entre grupos (más allá de `P`).
- Los coeficientes `[x0, P, G]` salen de mínimos cuadrados sobre las columnas `[1, col, floor(col/5)]`.

**Ajuste robusto en dos pasadas.** Algunos rieles tienen un salto anómalo en el primer/último orificio (borde redondeado, patas de montaje) que no es ni pitch ni salto de grupo. Incluirlo sesga todo el ajuste. Por eso:

1. Se ajusta con todos los puntos.
2. Se descartan los puntos con residual > `RESID_TOL` (6 px).
3. Se reajusta solo con los restantes (siempre que queden ≥ 3 y se haya descartado alguno).

Un riel necesita **al menos 3 columnas detectadas** para modelarse; si no, se omite de la malla.

`ideal_pos_power(riel, col)` devuelve la posición teórica en un riel.

### 5. Malla de rieles

Para cada riel se generan los nodos `1..n_cols`, donde `n_cols` es la **última columna detectada** de ese riel (no se extrapola más allá). Un nodo es `detectado` si hay una detección a ≤ `TOL_PX_POWER` (14 px) del modelo; si no, `inferido`. La tolerancia es mayor que en el bloque central porque el modelo periódico tiene algo más de error en los bordes de cada grupo.

Los nodos se añaden a `malla_json` con clave `"{riel}_{col}"`.

---

## Parámetros

| Constante | Valor | Dónde | Efecto |
|---|---|---|---|
| `MAIN_ROWS` | `a`–`j` | Sección 1 | Filas tratadas como bloque central. El resto va al modelo de rieles. |
| `N_COLS` | auto (mediana) | Sección 3 | Cantidad de columnas del bloque central. |
| `TOL_PX` | `10` | Sección 3 | Distancia máx. (px) para llamar `detectado` a un nodo central. |
| `GROUP_SIZE` | `5` | Sección 6 | Tamaño de grupo de los rieles. |
| `RESID_TOL` | `6.0` | Sección 6 | Residual (px) sobre el cual un punto de riel se descarta en la 2.ª pasada. |
| `TOL_PX_POWER` | `14` | Sección 6 | Distancia máx. (px) para `detectado` en rieles. |

Las tolerancias están en **píxeles absolutos**. Si cambias mucho la resolución de captura, reajústalas (referencia útil: 0.3–0.5 × el pitch de columnas).

---

## API de consulta

Funciones definidas al final del script, usables si importas o copias el código.

### `pin_pixel(label) -> (x, y)`

Coordenadas en píxeles de un nodo por etiqueta (`"c14"`, `"PWR_T+_5"`). Lee de `malla_json`, así que devuelve la coordenada **real** si el nodo es `detectado` y la del **modelo** si es `inferido`.

### `espacio_para_dip(n_pines, col_inicio, filas=("a", "e")) -> list | None`

Calcula las posiciones de un chip DIP de `n_pines` patas (`n_pines // 2` por lado) a partir de `col_inicio`.

- Devuelve `[(label, x, y), ...]` o `None` si el chip no entra en el ancho (`col_inicio + n_pines//2 - 1 > N_COLS`).
- Orden devuelto: recorre `filas[0]` de izquierda a derecha y luego `filas[1]` de derecha a izquierda.
- Usa `ideal_pos` (coordenadas del modelo), no las detecciones reales.
- **No consulta ocupación.** Para eso existe `hay_espacio_libre_para_dip` en `capa_ocupacion.py`.

> ⚠️ **El valor por defecto `filas=("a", "e")` es incorrecto para un DIP real.** Un chip DIP se monta a caballo del canal central, con una hilera de patas en la fila `e` y la otra en la `f`. Con `("a", "e")` ambas hileras quedan en el mismo bloque `a–e` y cada par de patas de la misma columna estaría en cortocircuito. Usa `filas=("e", "f")`. El comentario del código que dice que `a` y `e` "quedan pegadas al canal central" también es erróneo: solo `e` y `f` lo están.
>
> Sobre el orden de pines: con la fila `a` arriba en la imagen, `filas=("f", "e")` da un recorrido antihorario empezando por abajo a la izquierda y `("e", "f")` uno horario. El script **no detecta la muesca del chip**, así que cuál es el pin 1 es una convención que debe fijar quien llama.

### `columnas_ocupadas(orificios_usados) -> set`

Envoltorio trivial: devuelve `set(orificios_usados)`. No analiza la imagen.

### Ejemplo de uso

```python
# DIP-8 a caballo del canal central, desde la columna 3
pines = espacio_para_dip(8, col_inicio=3, filas=("e", "f"))
if pines is None:
    print("No entra en la placa")
else:
    for label, x, y in pines:
        print(label, round(x, 1), round(y, 1))

# Coordenada de un pin concreto
x, y = pin_pixel("c14")
```

Con `filas=("e","f")` la salida tiene la forma `e3, e4, e5, e6, f6, f5, f4, f3`.

---

## Limitaciones conocidas

1. **Valor por defecto erróneo en `espacio_para_dip`** (ver arriba). `capa_ocupacion.hay_espacio_libre_para_dip` hereda el mismo `filas=("a","e")` por defecto.
2. **Rutas fijas.** La imagen está escrita en el código y todos los archivos se leen/escriben relativos al directorio actual. A diferencia de `detectar_orificios_cli.py`, no acepta `--input` ni `--output-dir`.
3. **`MAIN_ROWS` es fijo (`a`–`j`).** Si la detección produce otra cantidad de filas centrales:
   - Con más de 10, las filas extra (`k`, `l`, …) caen en la rama de rieles y se ajustan con el modelo periódico, lo cual no corresponde.
   - Con menos de 10, las filas sin datos reciben el **promedio** de los modelos de las demás, incluida la coordenada `y`, de modo que sus nodos `inferido` quedan en una posición vertical poco fiable.
4. **El modelo del bloque central no es robusto a outliers.** Es un ajuste por mínimos cuadrados ordinarios; un falso positivo que haya sobrevivido a la detección puede sesgar la recta de su fila. (El modelo de rieles sí tiene la segunda pasada robusta.)
5. **Los rieles no se extrapolan.** `n_cols` es la última columna detectada, y `GROUP_SIZE` está fijado en 5. Un riel con menos de 3 columnas detectadas no aparece en la malla.
6. **Tolerancias en píxeles absolutos** (`TOL_PX`, `TOL_PX_POWER`), no relativas al pitch.
7. **`espacio_para_dip` falla si no cabe.** Devuelve `None` y el bloque de ejemplo del final del script itera sobre ese resultado, lo que lanzaría `TypeError`.
8. **Inconsistencia entre `pin_pixel` y `espacio_para_dip`:** la primera usa coordenadas detectadas cuando existen; la segunda siempre usa las del modelo. La diferencia es de unos pocos píxeles.
9. **Doble escritura de `malla_geometrica.json`** y numeración de secciones repetida (`6)` aparece dos veces en los comentarios). No afecta al resultado.
