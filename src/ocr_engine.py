from paddleocr import PaddleOCR
import numpy as np
from typing import List, Tuple

class InvoiceOCR:
    def __init__(self, lang: str = "en"):
        self.ocr = PaddleOCR(lang=lang, use_angle_cls=True, show_log=False)

    def extract_lines(self, img: np.ndarray) -> List[Tuple[str, float, list]]:
        # Returns list of (text, confidence, bounding_box) per detected text line
        result = self.ocr.ocr(img, cls=True)
        lines = []

        if not result or result[0] is None:
            return lines

        for page_result in result:
            if page_result is None:
                continue
            for box, (text, conf) in page_result:
                lines.append((text, conf, box))
        return lines