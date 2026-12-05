from pathlib import Path
from textwrap import wrap

from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "docs" / "figures" / "thesis_proposal_flow.png"

WIDTH, HEIGHT = 1800, 1580
BACKGROUND = "#FFFFFF"
INK = "#17202A"
MUTED = "#5B6573"
LINE = "#3F4B59"
BLUE = "#DCEAF7"
GREEN = "#DDEFE4"
YELLOW = "#F7EBC8"
GRAY = "#EEF1F4"
TEAL = "#D9EEEE"


def font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    name = "arialbd.ttf" if bold else "arial.ttf"
    return ImageFont.truetype(str(Path("C:/Windows/Fonts") / name), size)


TITLE = font(44, bold=True)
BOX_TITLE = font(28, bold=True)
BODY = font(24)
SMALL = font(20)


def centered_text(draw, box, title, lines, fill):
    x1, y1, x2, y2 = box
    draw.rounded_rectangle(box, radius=8, fill=fill, outline=LINE, width=3)
    title_box = draw.textbbox((0, 0), title, font=BOX_TITLE)
    title_width = title_box[2] - title_box[0]
    draw.text(((x1 + x2 - title_width) / 2, y1 + 23), title, font=BOX_TITLE, fill=INK)

    body_lines = []
    wrap_width = max(24, int((x2 - x1) / 15))
    for line in lines:
        body_lines.extend(wrap(line, width=wrap_width) or [""])
    line_height = 31
    total_height = len(body_lines) * line_height
    start_y = max(y1 + 70, (y1 + y2 - total_height) / 2 + 22)
    for index, line in enumerate(body_lines):
        bounds = draw.textbbox((0, 0), line, font=BODY)
        text_width = bounds[2] - bounds[0]
        draw.text(((x1 + x2 - text_width) / 2, start_y + index * line_height), line, font=BODY, fill=INK)


def arrow(draw, start, end):
    draw.line([start, end], fill=LINE, width=5)
    x, y = end
    if abs(end[0] - start[0]) > abs(end[1] - start[1]):
        direction = 1 if end[0] > start[0] else -1
        points = [(x, y), (x - 18 * direction, y - 11), (x - 18 * direction, y + 11)]
    else:
        direction = 1 if end[1] > start[1] else -1
        points = [(x, y), (x - 11, y - 18 * direction), (x + 11, y - 18 * direction)]
    draw.polygon(points, fill=LINE)


def main():
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    image = Image.new("RGB", (WIDTH, HEIGHT), BACKGROUND)
    draw = ImageDraw.Draw(image)

    title = "Esquema comparativo de la propuesta"
    title_width = draw.textbbox((0, 0), title, font=TITLE)[2]
    draw.text(((WIDTH - title_width) / 2, 35), title, font=TITLE, fill=INK)
    subtitle = "Clasificación binaria de esteatosis hepática en ecografías en modo B"
    subtitle_width = draw.textbbox((0, 0), subtitle, font=SMALL)[2]
    draw.text(((WIDTH - subtitle_width) / 2, 92), subtitle, font=SMALL, fill=MUTED)

    cohort = (410, 145, 1390, 335)
    prep = (410, 390, 1390, 575)
    classical = (105, 655, 820, 875)
    deep = (980, 655, 1695, 875)
    auxiliary = (1180, 910, 1720, 1065)
    validation = (410, 1095, 1390, 1270)
    results = (410, 1320, 1390, 1525)

    centered_text(draw, cohort, "Cohorte principal", [
        "Byra et al. (2018): 55 pacientes y 550 imágenes B-mode",
        "Referencia: porcentaje de grasa hepática determinado por biopsia",
    ], BLUE)
    centered_text(draw, prep, "Preparación común", [
        "Trazabilidad, control de duplicados y artefactos",
        "Preprocesamiento y particiones estrictas por paciente",
    ], GRAY)
    centered_text(draw, classical, "Modelos clásicos", [
        "LBP, HOG y radiómica 2D",
        "SVM, Random Forest y XGBoost",
    ], YELLOW)
    centered_text(draw, deep, "Aprendizaje profundo", [
        "ResNet-18, EfficientNet-B0 y MobileNetV3-Small",
        "Transferencia de aprendizaje y ajuste fino",
    ], GREEN)
    centered_text(draw, auxiliary, "Preentrenamiento exploratorio", [
        "LUS-7Seg y subconjunto ecográfico de TCIA",
    ], TEAL)
    centered_text(draw, validation, "Propuesta de validación", [
        "Validación cruzada anidada y agrupada por paciente",
        "Agregación de probabilidades y comparación pareada",
    ], BLUE)
    centered_text(draw, results, "Resultados comparativos", [
        "Discriminación, calibración, intervalos de confianza, estabilidad,",
        "explicabilidad, análisis de errores y costo computacional",
    ], GRAY)

    arrow(draw, (900, 335), (900, 390))
    arrow(draw, (900, 575), (460, 655))
    arrow(draw, (900, 575), (1340, 655))
    arrow(draw, (460, 875), (720, 1095))
    arrow(draw, (1060, 875), (1060, 1095))
    arrow(draw, (1450, 910), (1450, 875))
    arrow(draw, (900, 1270), (900, 1320))

    image.save(OUTPUT, dpi=(180, 180))
    print(OUTPUT)


if __name__ == "__main__":
    main()
