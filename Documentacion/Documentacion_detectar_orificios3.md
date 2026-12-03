# Documentación técnica: `detectar_orificios3.py`

Detección y etiquetado de los orificios de una protoboard mediante **modelado de rejilla**, tolerante a componentes insertados.

## 1. Resumen

El script recibe una imagen de una protoboard, detecta los orificios candidatos con OpenCV y **estima la rejilla física** (rotación, pitch en X e Y, origen y filas) a partir de los puntos más fiables. Cada blob se asigna a una celda (fila, columna) de esa rejilla y se etiqueta al estilo protoboard (`a1` … `j30`, `PWR_T+_3`).

La diferencia clave con `detectar_orificios2-2.py` es el orden lógico:

- **Antes:** se filtraban los blobs contra una rejilla construida con esos mismos blobs y las etiquetas se asignaban por orden de supervivencia. Un componente que tapaba orificios eliminaba filas y columnas enteras y desplazaba todas las etiquetas siguientes.
- **Ahora:** la rejilla se estima de forma robusta, cada blob se ubica en ella y las celdas sin detección se conservan con estado `ocluido` y su posición esperada. Las etiquetas salen de la posición en la rejilla y no se renumeran.

Genera una imagen anotada y dos archivos JSON: uno con las celdas y otro con los parámetros de la rejilla y los blobs descartados con su motivo.

## 2. Requisitos y uso

**Dependencias:** Python 3, `opencv-python` y `numpy`. El resto son módulos de la biblioteca estándar (`argparse`, `json`, `pathlib`).

**Ejecución:**

```
python detectar_orificios3.py --input ruta/imagen.png --output-dir Deteccion
```

El código está organizado en funciones y se ejecuta desde `main()` bajo `if __name__ == "__main__"`, por lo que puede importarse como módulo sin ejecutarse.

| Argumento | Valor por defecto | Descripción |
|---|---|---|
| `--input` | `prepo/Tomadas/recorte10.png` | Imagen de entrada. |
| `--output-dir` | `Deteccion` | Carpeta de salida (se crea si no existe). |
| `--min-area` / `--max-area` | 30 / 150 | Rango de área del blob, en px². |
| `--min-circularity` | 0.8 | Circularidad mínima del blob. |
| `--min-inertia` | 0.1 | Razón de inercia mínima. |
| `--lattice-tol` | 0.25 | Tolerancia (fracción del pitch) para asignar un blob a una celda. |
| `--min-row-points` | 4 | Mínimo de blobs para considerar una fila. |
| `--min-row-ratio` | 0.25 | Fracción mínima de blobs respecto a la fila más poblada. |
| `--min-col-ratio` | 0.3 | Fracción de filas centrales con detección para dar por real una columna. |
| `--max-col-gap` | 2 | Salto máximo en columnas dentro de un mismo bloque. |
| `--channel-factor` | 1.5 | Salto vertical (× pitch) desde el cual se considera frontera de grupo. |
| `--hidden-row-tol` | 0.2 | Tolerancia para tratar un salto de 2 × pitch como una fila oculta. `0` lo desactiva. |
| `--rail-max-rows` | 2 | Un grupo extremo con este número de filas o menos se considera riel. |

## 3. Salidas

| Archivo | Contenido |
|---|---|
| `resultado_etiquetado.png` | Imagen original anotada (ver colores abajo). |
| `orificios_etiquetados.json` | Lista de celdas: `label`, `fila`, `columna`, `x`, `y`, `estado`. |
| `rejilla_meta.json` | Parámetros de la rejilla (`meta`) y lista de blobs `descartados` con su motivo. |

**Cambio de formato:** `orificios_etiquetados.json` ahora incluye también las celdas ocluidas. Cualquier programa que lo consuma debe filtrar por `estado == "detectado"` si solo quiere orificios realmente vistos.

Ejemplo de entrada del JSON:

```json
{ "label": "d9", "fila": "d", "columna": 9, "x": 233.4, "y": 190.1, "estado": "ocluido" }
```

**Estados:**

- `detectado`: hay un blob en esa celda; `x`, `y` son las coordenadas medidas.
- `ocluido`: no hay blob, pero la rejilla indica que ahí hay un orificio; `x`, `y` son la posición esperada, ya devuelta a coordenadas de la imagen original.

**Convención de etiquetas:**

- Bloque central: letra de fila + número de columna (`a1`, `j30`). Las filas se nombran `a, b, c, …` de arriba hacia abajo, incluyendo las filas ocultas. La columna 1 es la primera columna visible del bloque.
- Rieles: con exactamente 4 filas de riel se llaman `PWR_T+`, `PWR_T-`, `PWR_B-`, `PWR_B+`; con otra cantidad, `PWR1`, `PWR2`, … La etiqueta final es `nombre_columna` (por ejemplo `PWR1_5`).

**Colores en la imagen anotada:**

| Marca | Significado |
|---|---|
| Círculo verde + etiqueta azul | Orificio detectado. |
| Círculo rojo con X + etiqueta roja oscura | Orificio ocluido (posición esperada). |
| Círculo amarillo pequeño | Blob descartado (ver `rejilla_meta.json`). |

## 4. Diagrama de flujo

La rejilla (rotación, pitch y filas) se fija antes de asignar ningún blob. Después el bloque central y los rieles se ajustan por separado y se reúnen al asignar celdas: lo que no tiene blob queda como ocluido y lo que sobra se registra con su motivo.

```mermaid
flowchart TD
    A["Leer argumentos<br/>--input, --output-dir, parámetros"] --> B{"¿Imagen cargada?"}
    B -- no --> E1["FileNotFoundError y fin"]
    B -- sí --> C["Preprocesar la imagen<br/>Gris, CLAHE 8x8, gauss 11x11"]
    C --> D["Detectar orificios candidatos (blobs)<br/>30-150 px², circularidad ≥ 0.8"]
    D --> F{"¿8 blobs o más?"}
    F -- no --> E2["RuntimeError y fin"]
    F -- sí --> G["Estimar rotación y pitch<br/>media circular y mediana X/Y"]
    G --> H["Detectar filas<br/>picos en Y, descarta texto"]
    H --> I["Agrupar filas y rellenar ocultas<br/>2 × pitch = fila oculta"]
    I --> J["Separar rieles y bloque central<br/>grupo extremo de ≤ 2 filas = riel"]
    J --> K1["Bloque central<br/>soporte por columna + cadena principal"]
    J --> K2["Rieles<br/>ocluido solo si la fila pareja tiene orificio"]
    K1 --> L["Asignar blobs a celdas<br/>gana el más cercano a la rejilla"]
    K2 --> L
    L --> M["Marcar ocluidas y registrar descartes"]
    M --> N["Clasificar tipo de protoboard<br/>mini / estándar / full-size"]
    N --> O["Guardar imagen y 2 JSON"]
```

## 5. Funcionamiento paso a paso

### 5.1 Carga, preprocesamiento y blobs

Se carga la imagen (error `FileNotFoundError` si falla), se pasa a gris, se aplica CLAHE (`clipLimit=2.0`, cuadrícula 8×8) y un desenfoque gaussiano 11×11. Luego `cv2.SimpleBlobDetector` busca manchas oscuras (`blobColor=0`) con los límites de área, circularidad e inercia indicados en la sección 2; la convexidad no se exige. El resultado es un arreglo `pts` con las coordenadas (x, y) de cada blob.

Si hay menos de 8 blobs, el script termina con un `RuntimeError` explícito, porque no alcanza para modelar la rejilla.

### 5.2 Rotación y pitch

`estimate_rotation_and_pitch` usa los 4 vecinos más cercanos de cada blob y se queda con los vectores cuya longitud está entre 0.7 y 1.25 veces la distancia típica al vecino más cercano.

- **Rotación:** media circular de `4·θ` de esos vectores, dividida entre 4. Multiplicar por 4 hace que los cuatro ejes de la rejilla (0°, 90°, 180°, 270°) se refuercen entre sí, y el resultado queda definido módulo 90°.
- **Pitch X e Y:** tras enderezar los vectores, se conservan solo los axiales (el componente menor es menos del 35 % del mayor) y se toma la mediana de `|dx|` para los horizontales y de `|dy|` para los verticales.

Texto, patas y componentes aportan pocos vectores válidos, así que no mueven las medianas.

### 5.3 Enderezado de coordenadas

Los puntos se rotan alrededor de su centroide para que filas y columnas queden alineadas con los ejes. Toda la lógica posterior trabaja en este sistema, y al final las posiciones esperadas se devuelven a coordenadas de la imagen original.

### 5.4 Detección de filas

En lugar de agrupar por saltos consecutivos (donde un solo blob suelto puede fusionar dos filas), se construye un histograma de Y con bins de `pitch/6`, se suman 3 bins vecinos y se buscan picos con una separación mínima de 0.6 × pitch. Cada centro se refina con la mediana de los blobs a menos de 0.3 × pitch.

Una fila candidata solo se acepta si cumple:

1. Tiene al menos `--min-row-points` blobs.
2. Es **coherente con la rejilla horizontal**: con 3 o más puntos, al menos el 50 % de las separaciones en X entre vecinos es un múltiplo entero del pitch (±0.2). Esto descarta filas de texto serigrafiado.
3. Tiene al menos `--min-row-ratio` de los blobs de la fila más poblada (por defecto 25 %, frente al 75 % de la versión anterior).

### 5.5 Agrupación de filas y filas ocultas

`group_rows` mide el salto vertical entre filas consecutivas en unidades de pitch (`r`):

| Salto `r` | Interpretación |
|---|---|
| Menor que `--channel-factor` (1.5) | Filas contiguas del mismo grupo. |
| 2.0 ± `--hidden-row-tol` (0.2) | **Una fila completa oculta**: se inserta una fila con `hidden=True` a mitad de camino. |
| Cualquier otro valor mayor | Frontera de grupo (canal central, separación riel/bloque). |

Usar "ser un entero exacto" y no un umbral único evita confundir una fila tapada (2.0) con la separación riel/bloque (hacia 2.3) o con el canal central (hacia 3.0).

### 5.6 Rieles frente a bloque central

Se mantiene el criterio por **patrón de espaciado** y no por conteo de orificios: si hay más de un grupo y el primero (o el último) tiene `--rail-max-rows` filas o menos, se considera riel. Todo lo demás se fusiona como bloque central. Las filas ocultas cuentan para el tamaño del grupo.

### 5.7 Rejilla y columnas del bloque central

1. **Ajuste de la rejilla 1D** (`fit_lattice`): se modela `x = x0 + k·p`. El origen inicial sale de la media circular de la fase de todos los puntos y luego se refina por mínimos cuadrados usando solo los inliers (tolerancia 0.3 y después `--lattice-tol`). Los símbolos y el ruido quedan fuera del ajuste porque no son inliers.
2. **Asignación a columnas** (`assign_columns`): cada blob recibe el índice `k` más cercano. Si está a más de `--lattice-tol` × pitch, se rechaza. Si dos blobs caen en la misma celda, gana el más cercano a la rejilla.
3. **Soporte por columna:** número de filas reales (no ocultas) con blob en esa columna. Una columna se acepta con soporte de al menos `max(2, ceil(--min-col-ratio × filas reales))`.
4. **Cadena principal:** `largest_chain` toma la cadena de columnas aceptadas, separadas por no más de `--max-col-gap` celdas, con mayor soporte total. Su rango `kmin..kmax` define las columnas del bloque. Una columna con muchos orificios tapados sigue contando mientras tenga soporte mínimo, y una columna intermedia sin ninguna detección queda dentro del rango y se marca ocluida.
5. El número de columna de la etiqueta es `k − kmin + 1`.

### 5.8 Rieles

Cada grupo de riel tiene su propia rejilla X, porque su pitch y su desplazamiento pueden diferir del bloque central. Se necesitan al menos 3 blobs en el grupo; si no, se descartan con el motivo `riel_sin_datos_suficientes`.

Los rieles reales tienen huecos periódicos (grupos de 5 orificios). Para no inventar celdas en esos huecos, **una celda de riel solo se marca `ocluido` si la fila pareja del par (por ejemplo T+ y T−) sí tiene orificio en esa columna**. Si ninguna de las dos filas lo tiene, no se genera celda. Un grupo con una sola fila solo reporta lo detectado.

### 5.9 Blobs descartados

Cada blob que no termina en una celda se registra con su motivo:

| Motivo | Causa |
|---|---|
| `sin_fila_valida` | No pertenece a ninguna fila aceptada (texto, patas sueltas). |
| `sin_celda` | Pertenece a una fila pero no se pudo asignar a una celda. |
| `fuera_de_rejilla_x` | Está a más de `--lattice-tol` × pitch de cualquier columna. |
| `fuera_del_bloque_central` | Cae en una columna fuera del rango del bloque (letras laterales). |
| `fuera_del_riel` | Igual, para un riel. |
| `riel_sin_datos_suficientes` | Riel con menos de 3 blobs. |

Esto permite ver exactamente qué se está eliminando y por qué, que era la dificultad principal de la versión anterior.

### 5.10 Clasificación del tipo de protoboard

Según el número de columnas del bloque central: hasta 20 = MINI (~170 puntos); de 21 a 35 = ESTÁNDAR / half-size (~400); más de 35 = FULL-SIZE (~830). Se guarda en `rejilla_meta.json`.

### 5.11 Dibujo y guardado

Se dibuja sobre una copia de la imagen según los colores de la sección 3 y se guardan los tres archivos. Si `cv2.imwrite` falla, se lanza un `RuntimeError`.

`rejilla_meta.json` incluye: rotación en grados, pitch X (ajustado del bloque central) y pitch Y, filas centrales y cuántas son ocultas, columnas centrales, filas de riel, tipo, blobs crudos, detectados, ocluidos, descartados y el desglose de descartados por motivo.

## 6. Comparación con la versión anterior

| Aspecto | `detectar_orificios2-2.py` | `detectar_orificios3.py` |
|---|---|---|
| Modelo | Filtra blobs contra una rejilla hecha con los mismos blobs. | Estima la rejilla y asigna blobs a celdas. |
| Rotación | No la considera (imagen alineada). | La estima y corrige. |
| Filas | Agrupación por saltos en Y (se fusionan con blobs sueltos). | Picos de histograma en Y. |
| Filtro de fila | Al menos 75 % de la fila mayor. | 25 % + coherencia con la rejilla horizontal. |
| Columna válida | Soporte en todas las filas del bloque. | Soporte mínimo del 30 % + continuidad de la cadena. |
| Etiquetas | Por orden de supervivencia (se desplazan al perder filas o columnas). | Por posición en la rejilla. |
| Orificios no detectados | Se pierden. | Se conservan como `ocluido`. |
| Fila totalmente tapada | La fila se pierde y se renumera. | Se inserta como fila oculta. |
| Diagnóstico | Mensajes por consola. | Consola + `rejilla_meta.json` con motivo por blob descartado. |
| Estructura | Todo a nivel de módulo. | Funciones + `main()`. |

## 7. Parámetros ajustables

| Situación | Parámetro | Acción |
|---|---|---|
| Faltan orificios por perspectiva u oclusión parcial | `--min-circularity` | Bajar a 0.7 para recuperar blobs. |
| Cambia la resolución de la foto | `--min-area`, `--max-area` | Reescalar al tamaño del orificio. |
| Se pierden filas con muchos componentes | `--min-row-ratio` | Bajar (por ejemplo 0.15). |
| Se aceptan columnas falsas (letras) | `--min-col-ratio` | Subir. |
| Se pierden columnas reales con mucho tapado | `--min-col-ratio` | Bajar. |
| Separación riel/bloque de exactamente 2 × pitch | `--hidden-row-tol` | Poner 0. |
| Se asignan blobs a celdas equivocadas | `--lattice-tol` | Bajar (más estricto) o subir (más permisivo). |
| Rieles con muchos huecos en una columna | `--max-col-gap` | Subir. |

## 8. Validación

Se probó con imágenes sintéticas de una protoboard estándar de 30 columnas, con rieles, bloque central de 10 filas, canal central, letras y números serigrafiados, patas sueltas y componentes que tapan orificios. La verdad de referencia se comparó celda por celda con el resultado.

| Caso | Celdas evaluadas | Etiquetas incorrectas | Estado incorrecto |
|---|---|---|---|
| IC grande que cruza el canal, componente pequeño, pata sobre un riel, giro de 1.6° | 350 | 0 | 0 |
| Lo anterior más una fila completa tapada y giro de 4° | 350 | 0 | 0 |

Estas pruebas validan la lógica de rejilla, pero **no se ha probado con fotografías reales**, donde pueden aparecer perspectiva, reflejos y cambios de iluminación que ajustar con los parámetros de la sección 7.

## 9. Supuestos y limitaciones

- **Columnas del borde tapadas:** si una o más columnas extremas del bloque quedan completamente ocultas, el script no puede saber que existían y la primera columna visible pasa a llamarse `1`.
- **Fila oculta frente a frontera:** una fila totalmente tapada se reconoce por un salto de exactamente 2 × pitch. Dos filas contiguas totalmente tapadas producen un salto de 3 × pitch y se confunden con un canal.
- **Letras serigrafiadas alineadas:** una letra o símbolo que caiga sobre la rejilla a menos de `--max-col-gap` columnas del bloque podría entrar como columna. Aparecería como un grupo de celdas ocluidas en el borde.
- **Rieles:** una celda tapada en ambas filas de un par no se reporta como ocluida, porque no se distingue de un hueco físico.
- **Perspectiva:** el modelo es una rejilla rectangular con rotación. Una perspectiva fuerte deforma el pitch a lo largo de la imagen y reduce la precisión.
- **Pitch diferente en cada eje:** se estima por separado, pero se asume un único pitch por familia (bloque central o riel).
- **Detección de blobs:** sigue usando `SimpleBlobDetector` con los mismos filtros. Un orificio que no pase el filtro de circularidad se marca `ocluido`, no `detectado`, aunque esté visible.

## 10. Salida por consola

Durante la ejecución se imprimen: blobs crudos detectados, rotación estimada y pitch X/Y, tipo de protoboard con filas centrales (y cuántas ocultas), columnas y filas de riel, y el conteo de detectados, ocluidos y descartados con su desglose por motivo.
