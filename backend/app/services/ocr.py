
import io
import pytesseract
from PIL import Image, ImageOps


def extract_text(content: bytes) -> str:
    with Image.open(io.BytesIO(content)) as source:
        image = ImageOps.exif_transpose(source)
        image.thumbnail((1600, 1600))
        image = image.convert("RGB")

        config = "--oem 1 --psm 6"
        text = pytesseract.image_to_string(
            image,
            lang="ben+eng",
            config=config
        )

    return text.strip()
