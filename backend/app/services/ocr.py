from functools import lru_cache
from PIL import Image
import io

@lru_cache(maxsize=1)
def reader():
    import easyocr
    return easyocr.Reader(["bn","en"], gpu=False)

def extract_text(content: bytes) -> str:
    import numpy as np
    image = Image.open(io.BytesIO(content)).convert("RGB")
    return "\n".join(reader().readtext(np.array(image), detail=0, paragraph=True)).strip()
