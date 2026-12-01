from __future__ import annotations

import time
from pathlib import Path

import pytesseract
from PIL import Image, ImageDraw, ImageFont

try:
    import easyocr
except ImportError:
    easyocr = None  # type: ignore[assignment]

BENCHMARK_DIR = Path(__file__).resolve().parent


def _load_font(size: int = 28) -> ImageFont.ImageFont:
    candidate_fonts = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
        "/Library/Fonts/Arial.ttf",
    ]
    for font_path in candidate_fonts:
        if Path(font_path).exists():
            try:
                return ImageFont.truetype(font_path, size=size)
            except OSError:
                continue
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def create_sample_image(filename: Path | None = None) -> Path:
    output_path = filename or (BENCHMARK_DIR / "sample_test.png")
    img = Image.new("RGB", (1200, 300), color=(255, 255, 255))
    draw = ImageDraw.Draw(img)
    font = _load_font(size=32)

    draw.text((40, 70), "Document Intelligence Asynchronous Pipeline", fill=(0, 0, 0), font=font)
    draw.text(
        (40, 150),
        "Prueba de Benchmark OCR para justificacion tecnica",
        fill=(0, 0, 0),
        font=font,
    )

    img.save(output_path)
    img.close()
    return output_path


def run_benchmark() -> None:
    image_path = create_sample_image()
    results_path = BENCHMARK_DIR / "benchmark_results.txt"
    print(f"--- Iniciando Benchmark de OCR sobre {image_path} ---")

    tesseract_time: float | None = None
    tesseract_text = ""
    tesseract_error: str | None = None

    easyocr_init_time: float | None = None
    easyocr_time: float | None = None
    easyocr_text = ""
    easyocr_error: str | None = None

    try:
        # 1. Prueba con PyTesseract
        print("\n[1] Evaluando PyTesseract...")
        start_time = time.perf_counter()
        try:
            with Image.open(image_path) as img:
                tesseract_text = pytesseract.image_to_string(img).strip()
            tesseract_time = time.perf_counter() - start_time
            print(f"Tiempo: {tesseract_time:.4f} segundos")
            print(f"Texto extraído: '{tesseract_text}'")
        except Exception as exc:
            tesseract_error = str(exc)
            print(
                f"Error en PyTesseract: {exc}. "
                "(Asegúrate de ejecutar esto dentro de Docker o con Tesseract instalado)"
            )

        # 2. Prueba con EasyOCR
        print("\n[2] Evaluando EasyOCR...")
        if easyocr is None:
            easyocr_error = (
                "easyocr no está instalado. Instálalo con: "
                "pip install -r report_benchmarks/requirements-benchmark.txt"
            )
            print(f"Omitido: {easyocr_error}")
        else:
            start_time_init = time.perf_counter()
            try:
                reader = easyocr.Reader(["en", "es"], gpu=False)
                easyocr_init_time = time.perf_counter() - start_time_init
                print(f"(Tiempo de carga del modelo de IA: {easyocr_init_time:.4f} segundos)")

                start_read = time.perf_counter()
                easyocr_result = reader.readtext(str(image_path), detail=0)
                easyocr_text = " ".join(easyocr_result).strip()
                easyocr_time = time.perf_counter() - start_read
                print(f"Tiempo de lectura real: {easyocr_time:.4f} segundos")
                print(f"Texto extraído: '{easyocr_text}'")
            except Exception as exc:
                easyocr_error = str(exc)
                print(f"Error en EasyOCR: {exc}")

        # Generar resumen honesto según los resultados reales
        tess_line = (
            f"{tesseract_time:.4f}s (texto: '{tesseract_text}')"
            if tesseract_time is not None
            else f"ERROR ({tesseract_error})"
        )
        easy_line = (
            f"{easyocr_time:.4f}s lectura + {easyocr_init_time:.4f}s carga "
            f"(texto: '{easyocr_text}')"
            if easyocr_time is not None and easyocr_init_time is not None
            else f"NO COMPLETADO ({easyocr_error})"
        )

        if tesseract_time is not None and easyocr_time is not None:
            faster = "PyTesseract" if tesseract_time <= easyocr_time else "EasyOCR"
            summary = (
                f"En esta ejecución en CPU, {faster} obtuvo menor tiempo de inferencia "
                f"(PyTesseract={tesseract_time:.4f}s vs EasyOCR={easyocr_time:.4f}s, "
                f"sin contar {easyocr_init_time:.4f}s de inicialización de EasyOCR)."
            )
        else:
            summary = (
                "No se completaron ambos motores en esta ejecución; "
                "revisa los errores anteriores antes de usar estos números en un reporte."
            )

        report_text = f"""======================================================
RESULTADOS DEL BENCHMARK OCR
======================================================
PyTesseract: {tess_line}
EasyOCR:     {easy_line}

Resumen:
{summary}
======================================================
"""
        results_path.write_text(report_text, encoding="utf-8")
        print(report_text)
        print(f"Benchmark completado. Resultados guardados en '{results_path}'.")
    finally:
        if image_path.exists():
            image_path.unlink()


if __name__ == "__main__":
    run_benchmark()
