"""Generate HotelSigns logo assets from the shared application palette."""

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from app.config import COLORS


OUTPUT_DIR = Path(__file__).resolve().parents[1] / "assets"
WINDOWS_FONTS = Path("C:/Windows/Fonts")
LINUX_FONTS = Path("/usr/share/fonts/truetype/dejavu")
SUPERSAMPLE = 3


def _font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    filename = "segoeuib.ttf" if bold else "segoeui.ttf"
    candidates = (
        WINDOWS_FONTS / filename,
        LINUX_FONTS / ("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"),
    )
    for candidate in candidates:
        if candidate.exists():
            return ImageFont.truetype(str(candidate), size=size)
    return ImageFont.load_default(size=size)


def _draw_mark(size: int) -> Image.Image:
    image = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(image)
    unit = size / 200

    def rect(left: float, top: float, right: float, bottom: float) -> tuple[int, int, int, int]:
        return tuple(round(value * unit) for value in (left, top, right, bottom))

    draw.rounded_rectangle(
        rect(4, 4, 196, 196),
        radius=round(42 * unit),
        fill=COLORS["ink"],
    )
    draw.rounded_rectangle(
        rect(49, 88, 151, 174),
        radius=round(8 * unit),
        fill=COLORS["paper"],
    )
    draw.polygon(
        [
            (round(37 * unit), round(91 * unit)),
            (round(100 * unit), round(39 * unit)),
            (round(163 * unit), round(91 * unit)),
        ],
        fill=COLORS["teal_light"],
    )

    for left, top in ((66, 105), (119, 105), (66, 139), (119, 139)):
        draw.rounded_rectangle(
            rect(left, top, left + 18, top + 20),
            radius=round(3 * unit),
            fill=COLORS["gold"],
        )
    draw.rounded_rectangle(
        rect(88, 139, 112, 174),
        radius=round(8 * unit),
        fill=COLORS["ink"],
    )
    return image


def _draw_wordmark(width: int, height: int, inverse: bool = False) -> Image.Image:
    scale = width / 1200 * SUPERSAMPLE
    canvas_width = width * SUPERSAMPLE
    canvas_height = height * SUPERSAMPLE
    image = Image.new("RGBA", (canvas_width, canvas_height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(image)

    mark_size = round(height * 0.86 * SUPERSAMPLE)
    mark_x = round(height * 0.05 * SUPERSAMPLE)
    mark_y = (canvas_height - mark_size) // 2
    image.alpha_composite(_draw_mark(mark_size), (mark_x, mark_y))

    text_x = mark_x + mark_size + round(height * 0.08 * SUPERSAMPLE)
    word_size = round(145 * scale)
    word_font = _font(word_size, bold=True)
    primary = COLORS["paper"] if inverse else COLORS["ink"]
    accent = COLORS["teal_light"] if inverse else COLORS["teal"]
    word_box = draw.textbbox((0, 0), "HotelSigns", font=word_font)
    word_y = (canvas_height - (word_box[3] - word_box[1])) // 2 - word_box[1]

    hotel_box = draw.textbbox((0, 0), "Hotel", font=word_font)
    hotel_width = hotel_box[2] - hotel_box[0]
    draw.text((text_x, word_y), "Hotel", fill=primary, font=word_font)
    draw.text(
        (text_x + hotel_width + round(3 * scale), word_y),
        "Signs",
        fill=accent,
        font=word_font,
    )
    return image.resize((width, height), Image.Resampling.LANCZOS)


def create_professional_logo() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    _draw_wordmark(1200, 300).save(OUTPUT_DIR / "logo.png")
    _draw_wordmark(1600, 400).save(OUTPUT_DIR / "hotelsigns_header.png")
    _draw_wordmark(1200, 300, inverse=True).save(OUTPUT_DIR / "logo_dark.png")
    _draw_mark(512 * SUPERSAMPLE).resize(
        (512, 512),
        Image.Resampling.LANCZOS,
    ).save(OUTPUT_DIR / "hotelsigns_favicon.png")
    print("Generated HotelSigns logos in the shared light/dark palette.")


def create_inline_logo() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    _draw_mark(512 * SUPERSAMPLE).resize(
        (512, 512),
        Image.Resampling.LANCZOS,
    ).save(OUTPUT_DIR / "hotelsigns_inline.png")


if __name__ == "__main__":
    create_professional_logo()
