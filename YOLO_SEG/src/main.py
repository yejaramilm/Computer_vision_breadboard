from predict import (
    load_model,
    predict_folder
)

from predict import load_model, predict_video


model = load_model("modelo/YOLO26L.pt")
results = predict_folder(
    model,
    "imagenes_validacion/",
    "resultados_YOLO26L/"
)

#para una sola imagen, se puede usar la función predict_image de la siguiente manera:
"""result, overlay = predict_image(
    model=model,
    source="imagenes_prueba/LED.HEIC",
    conf=0.5,
    draw_masks=True,
    draw_contours=False,
)

# `result`: objeto Results de Ultralytics
# `overlay`: imagen OpenCV (numpy.ndarray)

save_prediction(overlay, "resultados/LED_overlay.png")"""


"""model = load_model("modelo/best.pt")

output = predict_video(
    model=model,
    video_path="videos_prueba/video1.mp4",
    output_path="resultados/entrada_overlay.mp4",
    conf=0.5,
    draw_masks=True,
    draw_contours=False,
)

print(output)"""
