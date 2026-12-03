# Documentación: preprocesamiento_proporcional.py

Preprocesado de imágenes de protoboards con escala física común y lienzo de salida fijo.

## 1. Propósito

El script toma fotos de protoboards (breadboards) y devuelve imágenes que cumplen tres condiciones a la vez:

1. **El fondo está eliminado**: solo queda la board, el resto es negro.
2. **Todas las salidas tienen exactamente el mismo tamaño** (ancho × alto configurable).
3. **La proporción entre modelos se conserva**: una board pequeña (por ejemplo, 170 puntos) ocupa menos lienzo que una grande (830 puntos). No se estira cada board hasta llenar la imagen, como hacía el script original.

Los espacios vacíos se rellenan con negro y la board queda centrada.

## 2. Diferencia frente al script original

| Aspecto | `preprocesamiento.py` (original) | `preprocesamiento_proporcional.py` |
|---|---|---|
| Tamaño de la board en la salida | Siempre llena todo el lienzo | Proporcional a su tamaño real |
| Relación de aspecto | Se deforma hasta el tamaño pedido | Se respeta la real de la board |
| Escala entre imágenes | Distinta en cada una | Una escala común (px/cm) para todas |
| Área mínima del contorno | 10 % de la imagen | 2 % (configurable con `--area-min`) |
| Entrada | Una imagen | Una imagen o una carpeta |
| Orientación | La que tenga en la foto | Lado largo siempre en horizontal |

## 3. Requisitos e instalación

- Python 3.8 o superior.
- Librerías: `opencv-python` y `numpy`.

```
pip install opencv-python numpy --break-system-packages
```

El flag `--break-system-packages` solo hace falta en sistemas Linux con Python gestionado por el sistema; en un entorno virtual no es necesario.

## 4. Uso rápido

```
# Una imagen, tamaño de salida por defecto (640x640), modelo detectado automáticamente
python preprocesamiento_proporcional.py foto.jpg salida.png

# Tamaño de salida personalizado
python preprocesamiento_proporcional.py foto.jpg salida.png --ancho 1024 --alto 1024

# Indicando el modelo para evitar confusiones del modo automático
python preprocesamiento_proporcional.py foto.jpg salida.png --modelo 400

# Carpeta completa con calibración de píxeles por cm
python preprocesamiento_proporcional.py carpeta_in/ carpeta_out/ --px-por-cm-entrada 38

# Guardar imágenes intermedias para depurar
python preprocesamiento_proporcional.py foto.jpg salida.png --debug
```

Si la entrada es una carpeta, la salida también debe ser una carpeta (se crea si no existe). Cada imagen se guarda como PNG con el mismo nombre base.

## 5. Parámetros de línea de comandos

| Parámetro | Tipo | Por defecto | Descripción |
|---|---|---|---|
| `entrada` | ruta | (obligatorio) | Imagen o carpeta con imágenes (`.jpg`, `.jpeg`, `.png`, `.bmp`, `.tif`, `.tiff`, `.webp`). |
| `salida` | ruta | (obligatorio) | Imagen de salida (`.png` recomendado) o carpeta de salida. |
| `--ancho` | entero | 640 | Ancho del lienzo de salida en píxeles. |
| `--alto` | entero | 640 | Alto del lienzo de salida en píxeles. |
| `--modelo` | 830, 400, 170 | ninguno | Usa las medidas del catálogo para ese modelo. |
| `--dims-cm L A` | dos números | ninguno | Dimensiones reales (largo y ancho, en cm). Se ordenan solas: el mayor es el largo. |
| `--px-por-cm-entrada` | número | ninguno | Calibración: píxeles por cm en la foto original. |
| `--ref-modelo` | 830, 400, 170 | 830 | Board que define la escala común (la más grande esperada). |
| `--margen` | 0 a 1 | 0.95 | Fracción del lienzo que ocupa la board de referencia. |
| `--area-min` | 0 a 1 | 0.02 | Área mínima del contorno, como fracción del área de la imagen. |
| `--debug` | bandera | desactivado | Guarda imágenes intermedias junto a la salida. |

## 6. Cómo funciona (flujo completo)

```mermaid
flowchart TD
    A["Foto de entrada"] --> B["Detectar contorno<br/>Canny + cuadrilátero"]
    B --> C["Quitar fondo<br/>máscara del contorno"]
    C --> D["Ordenar esquinas<br/>lado largo horizontal"]
    D --> E["Medir en píxeles<br/>largo y ancho en la foto"]
    E --> F["Tamaño real en cm<br/>4 fuentes, por prioridad"]
    F --> G["Escala común<br/>px por cm de salida"]
    G --> H["Enderezar y reescalar<br/>perspectiva + resize"]
    H --> I["Centrar en lienzo negro<br/>tamaño fijo ancho × alto"]
    I --> J["PNG de salida"]
```

Para cada imagen, `procesar_imagen` ejecuta estos pasos en orden:

1. **Lectura.** Carga la imagen con OpenCV. Si falla, informa el error y sigue con la siguiente (en modo carpeta).
2. **Detección del contorno.** Convierte a gris, suaviza, aplica Canny y cierra huecos con operaciones morfológicas. Entre los 10 contornos más grandes busca el primero que supere el área mínima y se aproxime a 4 vértices. Si ninguno lo cumple, usa el rectángulo rotado mínimo del contorno mayor.
3. **Eliminación de fondo.** Dibuja el contorno relleno como máscara, la suaviza y la binariza, y deja en negro todo lo que queda fuera.
4. **Ordenado y orientación de esquinas.** Ordena las 4 esquinas como superior-izquierda, superior-derecha, inferior-derecha e inferior-izquierda. Si la board está más alta que ancha en la foto, rota el orden de las esquinas para que el lado largo quede horizontal.
5. **Medición en píxeles.** Calcula el largo y el ancho de la board en la foto (promedio de lados opuestos, lo que compensa algo la perspectiva).
6. **Tamaño real en cm.** Lo determina según la prioridad de la sección 7.
7. **Escala común de salida.** Calcula cuántos píxeles de salida representan 1 cm (sección 8).
8. **Enderezado y reescalado.** Aplica la transformación de perspectiva a resolución nativa y luego redimensiona al tamaño final (`largo_cm × px/cm` por `ancho_cm × px/cm`).
9. **Composición.** Pega la board centrada sobre un lienzo negro de tamaño fijo.
10. **Guardado.** Escribe el PNG y muestra en consola el modelo usado, el tamaño de la board y la ruta.

## 7. Cómo se decide el tamaño real de la board

La función `determinar_dimensiones_cm` aplica esta prioridad, de la más a la menos explícita:

1. **`--dims-cm L A`**: medidas manuales. Útil para boards que no están en el catálogo.
2. **`--modelo`**: medidas del catálogo `CATALOGO_CM`.
3. **`--px-por-cm-entrada`**: el tamaño real se calcula como `píxeles medidos / px_por_cm`. Solo es válido si la distancia de captura es constante en todas las fotos.
4. **Modo automático** (si no se da nada de lo anterior): calcula la relación largo/ancho medida y elige el modelo del catálogo con la relación más cercana (comparando en escala logarítmica).

Catálogo por defecto:

| Modelo | Largo (cm) | Ancho (cm) | Relación |
|---|---|---|---|
| 830 | 16.5 | 5.5 | 3.00 |
| 400 | 8.5 | 5.5 | 1.55 |
| 170 | 4.7 | 3.5 | 1.34 |

Solo el modelo 830 viene de datos confirmados. Los valores del 400 y del 170 son típicos aproximados y deben verificarse con las boards reales. Se editan en el diccionario `CATALOGO_CM` al inicio del archivo.

## 8. Cálculo de la escala común

La escala de salida (px por cm) se calcula una sola vez para todo el lote, a partir de la board de referencia (`--ref-modelo`, por defecto la de 830 puntos) colocada en horizontal:

```
px_por_cm = min( ancho_lienzo × margen / largo_ref ,
                 alto_lienzo  × margen / ancho_ref )
```

Cada board se dibuja con `largo_cm × px_por_cm` por `ancho_cm × px_por_cm`.

Ejemplo con lienzo de 640×640, margen 0.95 y referencia 830 (16.5 × 5.5 cm):

- `px_por_cm = min(640 × 0.95 / 16.5, 640 × 0.95 / 5.5) = min(36.85, 110.5) = 36.85`
- Board 830: 16.5 × 36.85 ≈ 608 px de largo y 5.5 × 36.85 ≈ 203 px de ancho.
- Board 400: 8.5 × 36.85 ≈ 313 px de largo y 203 px de ancho.
- Board 170: 4.7 × 36.85 ≈ 173 px de largo y 3.5 × 36.85 ≈ 129 px de ancho.

Como la escala es la misma, las tres mantienen su tamaño relativo real: la de 830 mide aproximadamente 3.5 veces el largo de la de 170.

## 9. Referencia de funciones

| Función | Qué hace |
|---|---|
| `ordenar_puntos(pts)` | Ordena 4 puntos como sup-izq, sup-der, inf-der, inf-izq usando suma y diferencia de coordenadas. |
| `encontrar_contorno_protoboard(imagen, area_min_frac, ruta_debug)` | Detecta el cuadrilátero de la board con Canny + morfología + `approxPolyDP`. Devuelve 4 puntos o `None`. |
| `eliminar_fondo(imagen, contorno)` | Crea la máscara del contorno y deja el resto en negro. Devuelve imagen sin fondo y máscara. |
| `medir_cuadrilatero(puntos)` | Ancho y alto promedio, en píxeles, de un cuadrilátero ordenado. |
| `orientar_horizontal(puntos)` | Rota el orden de las esquinas para que el lado largo sea el horizontal. |
| `determinar_dimensiones_cm(...)` | Decide el tamaño real en cm según la prioridad de la sección 7 y devuelve también la fuente usada. |
| `escala_salida_px_por_cm(...)` | Calcula los px por cm del lienzo de salida (sección 8). |
| `enderezar_board(imagen, puntos, ancho_px, alto_px)` | Perspectiva a resolución nativa y luego resize (`INTER_AREA` si se reduce, `INTER_CUBIC` si se amplía). |
| `componer_lienzo(board, ancho, alto)` | Pega la board centrada en un lienzo negro. Si no cabe, la reduce y avisa. |
| `procesar_imagen(ruta_entrada, ruta_salida, args)` | Pipeline completo para una imagen. Devuelve `True` o `False`. |
| `main()` | Interpreta argumentos y decide entre modo imagen única y modo carpeta. |

Por qué el enderezado va en dos pasos: hacer la perspectiva directamente al tamaño final, partiendo de una foto grande, produce aliasing. Primero se endereza a la resolución nativa de la board y después se reduce con `INTER_AREA`, que promedia píxeles y conserva mejor los detalles (los orificios, por ejemplo).

## 10. Archivos de salida y de depuración

Salida normal: un PNG de 3 canales (BGR) con el tamaño exacto `--ancho` × `--alto`. El negro es negro real, no transparencia.

Con `--debug`, junto a cada salida se guardan (usando el nombre de la salida sin extensión como prefijo):

- `*_debug_bordes.png`: bordes de Canny tras el cierre morfológico.
- `*_debug_contorno.png`: la foto original con el contorno detectado en verde.
- `*_debug_mascara.png`: máscara binaria de la board.
- `*_debug_sin_fondo.png`: foto con el fondo eliminado, antes del enderezado.

En modo carpeta estos archivos caen dentro de la carpeta de salida.

## 11. Códigos de salida del programa

| Situación | Código |
|---|---|
| Imagen única procesada correctamente | 0 |
| Imagen única con error (no se leyó o no se detectó la board) | 1 |
| Carpeta: todas procesadas | 0 |
| Carpeta: alguna falló | 2 |
| Entrada inexistente o carpeta sin imágenes | 1 |

## 12. Limitaciones conocidas

- **Una board por imagen.** Se toma el contorno cuadrilátero más grande que cumple el área mínima.
- **Ambigüedad de 180°.** No distingue la board de su giro de 180°. Esto ya ocurría en el script original.
- **Detección por bordes.** Funciona mejor con buen contraste entre la board y el fondo. Con fondos con mucho patrón, sombras fuertes o boards del mismo color que la superficie puede fallar o tomar un contorno incorrecto.
- **Modo automático.** Puede confundir el 400 con el 170 por la cercanía de sus relaciones de aspecto.
- **Calibración aproximada.** El contorno detectado suele quedar ligeramente por dentro del borde real. En las pruebas, una board de 4.7 × 3.5 cm se midió como 4.5 × 3.3 cm, así que el error relativo es mayor en boards pequeñas.
- **Distancia de captura.** `--px-por-cm-entrada` supone el mismo px/cm en todas las fotos; si la distancia o el zoom varían, la proporción entre modelos se distorsiona. En ese caso conviene `--modelo` o `--dims-cm`.
- **Orientación fija.** La board siempre sale con el lado largo horizontal. En un lienzo vertical (alto mayor que ancho) se desaprovecha espacio.
- **Tope de seguridad.** Si una board (por ejemplo, con `--dims-cm` mayores que la referencia) no cabe en el lienzo, se reduce para que quepa. Esa imagen pierde la proporción común y el script lo avisa en consola.
- **Modo carpeta simple.** Solo procesa los archivos de la carpeta indicada, sin entrar en subcarpetas. Si hay dos archivos con el mismo nombre base y distinta extensión (por ejemplo, `x.jpg` y `x.png`), ambos producen `x.png` y el segundo sobrescribe al primero.
- **Eliminación de fondo y enderezado.** Como el enderezado mapea las 4 esquinas a un rectángulo completo, el recorte ya excluye el fondo. La eliminación explícita se conserva por fidelidad al script original y para las imágenes de depuración.
- **Pruebas.** Se validó con imágenes sintéticas (3 modelos, rotaciones y perspectiva leve). Falta validarlo con fotos reales.

## 13. Solución de problemas

| Síntoma | Causa probable | Qué hacer |
|---|---|---|
| "No se detectó la protoboard" | Poco contraste o board demasiado pequeña en el cuadro | Mejorar iluminación y fondo; bajar `--area-min` (por ejemplo, 0.01). |
| Se detecta algo que no es la board | Objetos grandes con borde nítido en el fondo | Usar fondo liso; subir `--area-min`; revisar `*_debug_contorno.png`. |
| El modelo detectado es incorrecto | Modo automático confundiendo relaciones de aspecto | Pasar `--modelo` o `--dims-cm`. |
| La board sale muy pequeña o muy grande | Referencia o margen no adecuados | Ajustar `--ref-modelo` y `--margen`. |
| La board sale girada 180° | Ambigüedad de orientación | Normalizar la orientación al tomar la foto o añadir un paso de detección de orientación. |
| La proporción entre modelos no coincide con la real | Distancia de captura variable con calibración | No usar `--px-por-cm-entrada`; usar `--modelo` o `--dims-cm`. |

## 14. Cómo extender el script

- **Agregar un modelo:** añadir una entrada a `CATALOGO_CM` (por ejemplo, `"1660": (21.7, 5.5)`). Aparece automáticamente como opción en `--modelo` y `--ref-modelo`.
- **Cambiar la posición en el lienzo:** modificar `x0` e `y0` en `componer_lienzo` (por ejemplo, alinear a una esquina en vez de centrar).
- **Mejorar la detección:** sustituir `encontrar_contorno_protoboard` por una segmentación por color, umbral adaptativo o un modelo de segmentación. El resto del pipeline solo necesita 4 esquinas.
- **Integrarlo como librería:** `procesar_imagen` recibe un objeto `args`; puede llamarse desde otro módulo pasando un `argparse.Namespace` con los campos `ancho`, `alto`, `modelo`, `dims_cm`, `px_por_cm_entrada`, `ref_modelo`, `margen`, `area_min` y `debug`.
