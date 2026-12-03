# Pipeline de detección de orificios en protoboards

Conjunto de scripts en Python que, a partir de fotos de protoboards (breadboards), recortan la placa, detectan sus orificios, los etiquetan al estilo protoboard (`a1`, `j30`, `PWR_T+_5`) y construyen un modelo geométrico de la placa.

> **Estado: en desarrollo.** Las pruebas realizadas hasta ahora no están completamente revisadas.

## Qué hace

El pipeline tiene tres etapas que se ejecutan en orden sobre cada imagen:

```mermaid
flowchart LR
    A["Foto de la<br/>protoboard"] --> B["1. Preprocesamiento<br/>recorte, fondo negro,<br/>escala común"]
    B --> C["2. Detección de orificios<br/>rejilla + etiquetas"]
    C --> D["3. Malla geométrica<br/>nodos fila-columna"]
```

1. **Preprocesamiento** (`preprocesamiento_proporcional.py`): detecta la placa, elimina el fondo, la endereza y la coloca centrada en un lienzo negro de tamaño fijo. Conserva la proporción real entre modelos (por ejemplo 830, 400 y 170 puntos), de modo que una placa pequeña ocupa menos lienzo que una grande.
2. **Detección de orificios** (`detectar_orificios3.py`): encuentra los orificios candidatos, estima la rejilla física de la placa (rotación, pitch y filas) y asigna cada orificio a una celda. Los orificios que no se ven (tapados por componentes, por ejemplo) se conservan como `ocluido`, con su posición esperada, para que las etiquetas no se desplacen.
3. **Malla geométrica** (`malla_geometrica.py`): construye un modelo de todos los nodos de la placa (bloque central y rieles de alimentación) con coordenadas en píxeles, marcando cada nodo como `detectado` o `inferido`.

## Estructura del proyecto

El ejecutor por lotes asume que se encuentra en la raíz del proyecto, con esta organización:

```
proyecto/
├── ejecutar_pipeline_lote.py
├── prepo/
│   └── preprocesamiento_proporcional.py
└── Deteccion/
    ├── detectar_orificios3.py
    └── malla_geometrica.py
```

## Requisitos

- Python 3.9 o superior.
- `opencv-python` y `numpy`.

```bash
pip install opencv-python numpy
```

En Linux con Python gestionado por el sistema puede ser necesario añadir `--break-system-packages`, o usar un entorno virtual.

## Uso

### Procesar una carpeta de imágenes

```bash
python ejecutar_pipeline_lote.py --input-dir "prepo/Tomadas" --output-dir "outputs_lote"
```

Cada imagen se procesa de forma independiente y sus resultados se guardan en una subcarpeta propia dentro de `--output-dir`, con el nombre de la imagen. Si una imagen falla, el lote continúa con la siguiente y al final se muestra un resumen de correctas y fallidas.

### Opciones del ejecutor

| Opción | Por defecto | Descripción |
|---|---|---|
| `--input-dir` | (obligatorio) | Carpeta con las imágenes de entrada. |
| `--output-dir` | (obligatorio) | Carpeta de salida; se crea una subcarpeta por imagen. |
| `--width` / `--height` | 640 / 640 | Tamaño del lienzo de salida del preprocesamiento. |
| `--extensions` | `.jpg,.jpeg,.png,.bmp,.tif,.tiff,.webp` | Extensiones admitidas, separadas por comas. |
| `--recursive` | desactivado | Busca imágenes también en las subcarpetas de la entrada. |
| `--debug` | desactivado | Guarda imágenes intermedias del preprocesamiento. |
| `--skip-preprocessing` | desactivado | Omite el preprocesamiento y usa una copia de la imagen original. |
| `--skip-detection` | desactivado | Omite la detección. Requiere un `orificios_etiquetados.json` previo en la subcarpeta de la imagen. |
| `--skip-mesh` | desactivado | Omite la construcción de la malla. |

### Omitir etapas

```bash
# Sin preprocesamiento (las imágenes ya están recortadas)
python ejecutar_pipeline_lote.py --input-dir "imagenes" --output-dir "outputs" --skip-preprocessing

# Solo preprocesamiento
python ejecutar_pipeline_lote.py --input-dir "imagenes" --output-dir "outputs" --skip-detection --skip-mesh
```

### Ejecutar cada etapa por separado

Cada script también puede usarse de forma independiente. Por ejemplo:

```bash
python prepo/preprocesamiento_proporcional.py foto.jpg salida.png --modelo 400
python Deteccion/detectar_orificios3.py --input salida.png --output-dir Deteccion
```

Consulta la documentación de cada script para ver todos sus parámetros.

## Resultados

Para cada imagen se genera una subcarpeta como esta:

```
outputs_lote/
└── imagen1/
    ├── imagen1.png                    # imagen preprocesada
    ├── resultado_etiquetado.png       # orificios detectados y ocluidos sobre la imagen
    ├── orificios_etiquetados.json     # celdas: etiqueta, fila, columna, x, y, estado
    ├── rejilla_meta.json              # parámetros de la rejilla y blobs descartados
    ├── malla_geometrica.json          # modelo de nodos (x, y, estado)
    └── malla_geometrica*.png          # visualizaciones de la malla
```

Con `--debug` se añaden imágenes intermedias del preprocesamiento (bordes, contorno, máscara y foto sin fondo).

## Limitaciones actuales

- **Una placa por imagen.**
- **Ambigüedad de 180°** en el preprocesamiento: no distingue la placa de su giro de 180°.
- **Modelo de placa en modo automático.** El ejecutor no pasa `--modelo` ni `--dims-cm` al preprocesamiento, por lo que el tamaño de la placa se detecta por su relación de aspecto y puede confundir el modelo 400 con el 170.
- **Parámetros de detección por defecto.** Los rangos de área de los orificios están pensados para el tamaño de lienzo por defecto (640×640); si cambias la resolución, habrá que reajustarlos.
- **La malla geométrica está en una fase temprana.** Tiene tolerancias en píxeles absolutos y suposiciones fijas (por ejemplo, filas `a`–`j` en el bloque central) que pueden fallar con otras placas.

## Documentación de cada script

- `preprocesamiento_proporcional.md`: preprocesamiento y escala común.
- `Documentacion_detectar_orificios3.md`: detección, rejilla y etiquetado.
- `malla_geometrica.md`: modelo geométrico de la placa.
