# Computer Vision Breadboard: segmentación de componentes con YOLO

Rama `yolo_dataset`. Contiene el flujo completo para segmentar componentes electrónicos sobre una protoboard: preparación del dataset, entrenamiento de modelos YOLO de segmentación e inferencia sobre imágenes y video.

## Clases

| ID | Clase      |
|----|------------|
| 0  | Breadboard |
| 1  | Capacitor  |
| 2  | Diode      |
| 3  | IC         |
| 4  | Jumper     |
| 5  | LED        |
| 6  | Resistor   |

## Estructura del repositorio

```text
.
├── Procesamiento del dataset/      # 1. Preparación del dataset
│   ├── Dataset/                    #    Dataset original (Roboflow, COCO)
│   ├── merged_dataset_yolo_seg/    #    Dataset final en formato YOLO-seg
│   ├── merge_component_legs/       #    Módulo que une las patas a los componentes
│   ├── main.py                     #    Paso 1: fusión de patas (COCO → COCO)
│   ├── convert_coco_to_yolo_seg.py #    Paso 2: conversión COCO → YOLO-seg
│   ├── config.json
│   ├── requirements.txt
│   └── README.md                   #    Detalle del algoritmo de fusión
├── ENTRENAMIENTOS_RESULTADOS/      # 2. Entrenamiento
│   ├── Final_Entrenamiento*.ipynb  #    Notebooks de entrenamiento (Colab)
│   ├── Resultados_YOLO11s-seg/     #    Curvas, matrices de confusión y best.pt
│   ├── ResultadosYOLO26m-seg/
│   ├── ResultadosYOLO26l-seg/
│   └── merged_dataset_yolo_seg/    #    Copia del dataset usada en el entrenamiento
└── YOLO_SEG/                       # 3. Inferencia
    ├── src/                        #    main.py, predict.py, visualization.py
    ├── modelo/                     #    Pesos entrenados listos para inferencia
    ├── imagenes_prueba/            #    Imágenes sueltas de prueba (HEIC/JPEG)
    ├── imagenes_validacion/        #    Fotos propias para validar
    ├── videos_prueba/
    └── resultados_YOLO*/           #    Overlays, JSON por imagen y resumen.csv
```

## 1. Procesamiento del dataset

**Dataset de origen:** [Component Detection – IntroducedNoise640x640](https://universe.roboflow.com/jbhepner/component-detection-e5wj9) (Roboflow, dominio público), en formato COCO de segmentación por instancias.

| Split | Imágenes |
|-------|----------|
| train | 455      |
| valid | 18       |
| test  | 9        |

El dataset original anota las patas metálicas (`Component Leg`) como objetos independientes. El preprocesamiento las une al componente al que pertenecen (Resistor, Capacitor, Diode o LED), así la máscara y la caja de cada componente incluyen sus terminales. Breadboard, IC y Jumper no se modifican.

```bash
cd "Procesamiento del dataset"
pip install -r requirements.txt

# Paso 1: unir las patas a su componente (COCO → COCO)
python main.py --input Dataset --output merged_dataset --config config.json
#   --debug genera imágenes de depuración en merged_dataset/debug/

# Paso 2: convertir a formato de segmentación YOLO
python convert_coco_to_yolo_seg.py --input merged_dataset --output merged_dataset_yolo_seg
```

El resultado de ambos pasos ya está incluido en `merged_dataset_yolo_seg/`. El algoritmo de fusión (dilatación e intersección de máscaras) se explica en [`Procesamiento del dataset/README.md`](Procesamiento%20del%20dataset/README.md).

## 2. Entrenamiento

Los modelos se entrenaron en Google Colab con los notebooks `Final_Entrenamiento*.ipynb`, todos con los mismos parámetros: 100 épocas, `imgsz=640`, `batch=8` y `optimizer=auto`.

Métricas de validación en la mejor época, la de mayor mAP50-95 de máscara:

| Modelo        | Mejor época | Box mAP50 | Box mAP50-95 | Mask mAP50 | Mask mAP50-95 |
|---------------|:-----------:|:---------:|:------------:|:----------:|:-------------:|
| YOLO11s-seg   | 66          | 0.946     | 0.816        | 0.914      | 0.627         |
| YOLO26m-seg   | 57          | 0.943     | 0.823        | 0.921      | **0.640**     |
| YOLO26l-seg   | 18          | 0.950     | 0.792        | 0.921      | 0.627         |

Cada carpeta `Resultados*/` incluye `results.csv`, `args.yaml`, las curvas P/R/F1/PR (de caja y de máscara), las matrices de confusión, ejemplos de lotes y `weights/best.pt`.

> El set de validación tiene solo 18 imágenes, así que las diferencias entre modelos son pequeñas frente a la variación esperada.

## 3. Inferencia (YOLO_SEG)

### Modelos

Los archivos de `YOLO_SEG/modelo/` son copias exactas de los `best.pt` de cada entrenamiento:

| Archivo        | Entrenamiento de origen                         |
|----------------|-------------------------------------------------|
| `YOLO11L.pt`   | `Resultados_YOLO11s-seg/train-6` (YOLO11**s**)  |
| `YOLO26m.pt`   | `ResultadosYOLO26m-seg/train`                   |
| `YOLO26L.pt`   | `ResultadosYOLO26l-seg/train-3`                 |

> Ojo: `YOLO11L.pt` es en realidad el modelo YOLO11**s**, no un modelo "L".

### Instalación

El entorno virtual no se sube al repositorio. Para crearlo (Python 3.10 o superior):

```bash
cd YOLO_SEG
python -m venv .venv
.venv\Scripts\activate          # Windows
pip install ultralytics opencv-python pi-heif
```

`pi-heif` hace falta para leer las fotos `.HEIC` de iPhone.

### Uso

Ejecuta desde la carpeta `YOLO_SEG`, porque las rutas de `src/main.py` son relativas a ella:

```bash
python src/main.py
```

Por defecto carga `modelo/YOLO26L.pt`, procesa `imagenes_validacion/` y escribe en `resultados_YOLO26L/`:

- `<imagen>_overlay.png`: la imagen con las máscaras dibujadas.
- `<imagen>_overlay.json`: las detecciones de esa imagen.
- `resumen.csv`: conteo y confianza (promedio, mínima y máxima) por imagen y clase.

`src/predict.py` también expone estas funciones:

```python
from predict import load_model, predict_image, predict_folder, predict_video
from visualization import save_prediction

model = load_model("modelo/YOLO26m.pt")

# Una imagen
result, overlay = predict_image(model, "imagenes_prueba/LED.HEIC", conf=0.5)
save_prediction(overlay, "resultados/LED_overlay.png")

# Carpeta completa
predict_folder(model, "imagenes_validacion/", "resultados_YOLO26m/")

# Video
predict_video(model, video_path="videos_prueba/video1.mp4",
              output_path="resultados/video1_overlay.mp4", conf=0.5)
```

## Notas

- Los pesos `.pt` pesan entre 20 y 60 MB. Los `last.pt` no se incluyen; solo `best.pt`.
- El `data.yaml` de `merged_dataset_yolo_seg` apunta a una ruta de Google Drive (`/content/drive/MyDrive/...`). Para entrenar en local, cambia `path:` a la ruta del dataset en tu equipo.
