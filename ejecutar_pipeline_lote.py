#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Ejecutor por lotes del pipeline de protoboard.

Etapas:
    1. Preprocesamiento
    2. Deteccion de orificios
    3. Construccion de la malla geometrica

Cada imagen se procesa de forma independiente y sus resultados se guardan en
una subcarpeta propia dentro de --output-dir. Se conservan los nombres de los
archivos de imagen de entrada.

Estructura esperada del proyecto (este script debe estar en la raiz):
    proyecto/
    ├── ejecutar_pipeline_lote.py
    ├── prepo/
    │   └── preprocesamiento_proporcional.py
    └── Deteccion/
        ├── detectar_orificios3.py
        └── malla_geometrica.py

Ejemplo:
    python ejecutar_pipeline_lote.py --input-dir "prepo/Tomadas" --output-dir "outputs_lote"

Omitir una o varias etapas:
    python ejecutar_pipeline_lote.py --input-dir "imagenes" --output-dir "outputs" \
        --skip-preprocessing

    python ejecutar_pipeline_lote.py --input-dir "imagenes" --output-dir "outputs" \
        --skip-detection --skip-mesh

Nota:
    Si se omite la deteccion, debe existir previamente el archivo
    orificios_etiquetados.json en la subcarpeta de salida correspondiente a
    cada imagen. La malla utiliza ese archivo.
"""

import argparse
import shutil
import subprocess
import sys
from pathlib import Path


# Se asume que este archivo se encuentra en la raiz del proyecto.
PROJECT_ROOT = Path(__file__).resolve().parent
PREPROCESS_SCRIPT = PROJECT_ROOT / "prepo" / "preprocesamiento_proporcional.py"
DETECT_SCRIPT = PROJECT_ROOT / "Deteccion" / "detectar_orificios3.py"
MESH_SCRIPT = PROJECT_ROOT / "Deteccion" / "malla_geometrica.py"

DETECTIONS_FILENAME = "orificios_etiquetados.json"
MESH_FILENAME = "malla_geometrica.json"
DEFAULT_EXTENSIONS = ".jpg,.jpeg,.png,.bmp,.tif,.tiff,.webp"


def resolve_project_path(value: str) -> Path:
    """Resuelve rutas relativas desde la raiz del proyecto."""
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path.resolve()


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Procesa todas las imagenes de una carpeta mediante "
            "preprocesamiento, deteccion de orificios y malla geometrica."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    parser.add_argument(
        "--input-dir",
        required=True,
        help="Carpeta que contiene las imagenes de entrada.",
    )
    parser.add_argument(
        "--output-dir",
        required=True,
        help="Carpeta donde se creara una subcarpeta por cada imagen.",
    )
    parser.add_argument(
        "--width",
        type=int,
        default=640,
        help="Ancho de salida del preprocesamiento.",
    )
    parser.add_argument(
        "--height",
        type=int,
        default=640,
        help="Alto de salida del preprocesamiento.",
    )
    parser.add_argument(
        "--extensions",
        default=DEFAULT_EXTENSIONS,
        help=(
            "Extensiones admitidas, separadas por comas. "
            "Ejemplo: .jpg,.png,.bmp"
        ),
    )
    parser.add_argument(
        "--recursive",
        action="store_true",
        help="Busca imagenes tambien en las subcarpetas de la entrada.",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Activa la salida de depuracion del preprocesamiento.",
    )

    # Cada etapa se puede omitir de manera independiente.
    parser.add_argument(
        "--skip-preprocessing",
        action="store_true",
        help="Omite el preprocesamiento y utiliza una copia de la imagen original.",
    )
    parser.add_argument(
        "--skip-detection",
        action="store_true",
        help=(
            "Omite la deteccion. Requiere un archivo "
            f"{DETECTIONS_FILENAME} existente en la carpeta de salida de cada imagen."
        ),
    )
    parser.add_argument(
        "--skip-mesh",
        action="store_true",
        help="Omite la construccion de la malla geometrica.",
    )

    return parser.parse_args()


def run_step(name: str, command: list[str]) -> None:
    """Ejecuta una etapa y lanza una excepcion si el proceso falla."""
    print(f"\n--- {name} ---", flush=True)
    print(subprocess.list2cmdline(command), flush=True)
    subprocess.run(command, check=True, cwd=PROJECT_ROOT)


def parse_extensions(value: str) -> set[str]:
    extensions = set()
    for item in value.split(","):
        extension = item.strip().lower()
        if not extension:
            continue
        if not extension.startswith("."):
            extension = "." + extension
        extensions.add(extension)

    if not extensions:
        raise ValueError("Debes indicar al menos una extension valida en --extensions.")
    return extensions


def is_relative_to(path: Path, parent: Path) -> bool:
    """Compatibilidad con versiones de Python anteriores a Path.is_relative_to."""
    try:
        path.relative_to(parent)
        return True
    except ValueError:
        return False


def collect_images(input_dir: Path, output_dir: Path, extensions: set[str], recursive: bool):
    """Lista imagenes y evita volver a procesar archivos dentro de la salida."""
    pattern = "**/*" if recursive else "*"
    images = []

    for path in input_dir.glob(pattern):
        if not path.is_file():
            continue
        if path.suffix.lower() not in extensions:
            continue

        resolved = path.resolve()
        # Excluye los archivos generados solo cuando la carpeta de salida
        # esta dentro de la carpeta de entrada (especialmente con --recursive).
        if is_relative_to(output_dir, input_dir) and is_relative_to(resolved, output_dir):
            continue
        images.append(resolved)

    return sorted(images, key=lambda item: str(item).lower())


def make_output_folder_names(images: list[Path]) -> dict[Path, str]:
    """Crea nombres de subcarpeta unicos, incluso si hay nombres base repetidos."""
    stem_counts = {}
    for image_path in images:
        key = image_path.stem.lower()
        stem_counts[key] = stem_counts.get(key, 0) + 1

    result = {}
    used_names = set()

    for image_path in images:
        folder_name = image_path.stem
        if stem_counts[image_path.stem.lower()] > 1:
            folder_name = f"{image_path.stem}__{image_path.suffix.lstrip('.').lower()}"

        candidate = folder_name
        counter = 2
        while candidate.lower() in used_names:
            candidate = f"{folder_name}_{counter}"
            counter += 1

        used_names.add(candidate.lower())
        result[image_path] = candidate

    return result


def validate_project_files(args) -> None:
    """Comprueba que existan los scripts necesarios para las etapas seleccionadas."""
    required = []
    if not args.skip_preprocessing:
        required.append(PREPROCESS_SCRIPT)
    if not args.skip_detection:
        required.append(DETECT_SCRIPT)
    if not args.skip_mesh:
        required.append(MESH_SCRIPT)

    missing = [path for path in required if not path.is_file()]
    if missing:
        formatted = "\n".join(f"  - {path}" for path in missing)
        raise FileNotFoundError(
            "No se encontraron uno o mas scripts del pipeline:\n" + formatted
        )


def process_image(
    image_path: Path,
    image_output_dir: Path,
    args,
) -> None:
    """Ejecuta las etapas seleccionadas para una imagen."""
    image_output_dir.mkdir(parents=True, exist_ok=True)

    # Se conserva el nombre y la extension originales.
    image_for_pipeline = image_output_dir / image_path.name

    if args.skip_preprocessing:
        print("\n[INFO] Preprocesamiento omitido.")
        if image_path.resolve() != image_for_pipeline.resolve():
            shutil.copy2(image_path, image_for_pipeline)
        image_for_pipeline = image_for_pipeline.resolve()
    else:
        command = [
            sys.executable,
            str(PREPROCESS_SCRIPT),
            str(image_path),
            str(image_for_pipeline),
            "--ancho",
            str(args.width),
            "--alto",
            str(args.height),
        ]
        if args.debug:
            command.append("--debug")

        run_step("1. Preprocesamiento", command)
        if not image_for_pipeline.is_file():
            raise FileNotFoundError(
                "El preprocesamiento termino sin error, pero no genero la imagen "
                f"esperada: {image_for_pipeline}"
            )
        image_for_pipeline = image_for_pipeline.resolve()

    detections_json = image_output_dir / DETECTIONS_FILENAME

    if args.skip_detection:
        print("\n[INFO] Deteccion omitida.")
        # El JSON solo es necesario si la etapa de malla se va a ejecutar.
        if not args.skip_mesh and not detections_json.is_file():
            raise FileNotFoundError(
                "Se omitio la deteccion, pero no existe el JSON requerido: "
                f"{detections_json}\n"
                "Ejecuta primero la deteccion para esta imagen o coloca el JSON "
                "correspondiente en esa subcarpeta."
            )
    else:
        run_step(
            "2. Deteccion de orificios",
            [
                sys.executable,
                str(DETECT_SCRIPT),
                "--input",
                str(image_for_pipeline),
                "--output-dir",
                str(image_output_dir),
            ],
        )
        if not detections_json.is_file():
            raise FileNotFoundError(
                "La deteccion termino sin error, pero no genero el JSON esperado: "
                f"{detections_json}"
            )

    if args.skip_mesh:
        print("\n[INFO] Construccion de malla omitida.")
    else:
        run_step(
            "3. Malla geometrica",
            [
                sys.executable,
                str(MESH_SCRIPT),
                "--image",
                str(image_for_pipeline),
                "--detections-json",
                str(detections_json),
                "--output-dir",
                str(image_output_dir),
            ],
        )

        # El nombre coincide con el que esperaba el ejecutor original.
        if not (image_output_dir / MESH_FILENAME).is_file():
            print(
                "[AVISO] No se encontro el archivo esperado "
                f"'{MESH_FILENAME}'. Verifica el nombre de salida de malla_geometrica.py."
            )


def main() -> int:
    args = parse_args()

    if args.width <= 0 or args.height <= 0:
        print("[ERROR] --width y --height deben ser valores positivos.", file=sys.stderr)
        return 2

    try:
        extensions = parse_extensions(args.extensions)
        input_dir = resolve_project_path(args.input_dir)
        output_dir = resolve_project_path(args.output_dir)

        if not input_dir.is_dir():
            raise NotADirectoryError(f"La carpeta de entrada no existe: {input_dir}")
        if input_dir == output_dir:
            raise ValueError("La carpeta de entrada y la de salida deben ser diferentes.")

        validate_project_files(args)
        output_dir.mkdir(parents=True, exist_ok=True)

        images = collect_images(input_dir, output_dir, extensions, args.recursive)
        if not images:
            print(
                f"[AVISO] No se encontraron imagenes en {input_dir} "
                f"con estas extensiones: {', '.join(sorted(extensions))}"
            )
            return 0

        folder_names = make_output_folder_names(images)

        print("=" * 65)
        print("PIPELINE DE PROCESAMIENTO POR LOTES")
        print(f"Entrada : {input_dir}")
        print(f"Salida  : {output_dir}")
        print(f"Imagenes: {len(images)}")
        print("=" * 65)

        successful = []
        failed = []

        for index, image_path in enumerate(images, start=1):
            image_output_dir = output_dir / folder_names[image_path]
            print("\n" + "#" * 65)
            print(f"IMAGEN {index}/{len(images)}: {image_path.name}")
            print(f"Resultados: {image_output_dir}")
            print("#" * 65)

            try:
                process_image(image_path, image_output_dir, args)
                successful.append(image_path.name)
                print(f"\n[OK] Procesamiento terminado: {image_path.name}")
            except (subprocess.CalledProcessError, OSError, ValueError) as error:
                failed.append((image_path.name, str(error)))
                print(f"\n[ERROR] Fallo al procesar {image_path.name}: {error}", file=sys.stderr)
                print("[INFO] Se continuara con la siguiente imagen.")

        print("\n" + "=" * 65)
        print("RESUMEN DEL PROCESAMIENTO")
        print(f"Correctas: {len(successful)} de {len(images)}")
        print(f"Fallidas : {len(failed)} de {len(images)}")
        print(f"Resultados en: {output_dir}")

        if failed:
            print("\nImagenes con errores:")
            for filename, error in failed:
                print(f"  - {filename}: {error}")

        print("=" * 65)
        return 1 if failed else 0

    except (OSError, ValueError, FileNotFoundError) as error:
        print(f"[ERROR] {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
