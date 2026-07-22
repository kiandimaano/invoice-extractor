from paddleocr import PaddleOCR
import numpy as np
from typing import List, Tuple

def get_bounding_rect(box: list) -> Tuple[float, float, float, float]:
    """Calculates the standard bounding rectangle for a 4-point OCR box."""
    x_coords = [p[0] for p in box]
    y_coords = [p[1] for p in box]
    return min(x_coords), min(y_coords), max(x_coords), max(y_coords)

def compute_iou(box1: list, box2: list) -> float:
    """Computes Intersection over Union (IoU) to determine if two boxes overlap."""
    xmin1, ymin1, xmax1, ymax1 = get_bounding_rect(box1)
    xmin2, ymin2, xmax2, ymax2 = get_bounding_rect(box2)

    x_left = max(xmin1, xmin2)
    y_top = max(ymin1, ymin2)
    x_right = min(xmax1, xmax2)
    y_bottom = min(ymax1, ymax2)

    if x_right < x_left or y_bottom < y_top:
        return 0.0

    intersection_area = (x_right - x_left) * (y_bottom - y_top)
    box1_area = (xmax1 - xmin1) * (ymax1 - ymin1)
    box2_area = (xmax2 - xmin2) * (ymax2 - ymin2)

    return intersection_area / float(box1_area + box2_area - intersection_area)


class InvoiceOCR:
    def __init__(self, lang: str = "en"):
        self.ocr = PaddleOCR(
            lang=lang, 
            use_angle_cls=True, 
            show_log=False,
            det_db_box_thresh=0.3,  
            det_db_unclip_ratio=1.6 
        )

    def extract_lines(self, img: np.ndarray) -> List[Tuple[str, float, list]]:
        """Original single-pass extraction method[cite: 3]."""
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

    def multipass_extract(self, images: List[np.ndarray], iou_threshold: float = 0.5) -> List[Tuple[str, float, list]]:
        """
        Runs OCR on multiple image variations. Only keeps the text with the 
        highest confidence score for overlapping bounding boxes.
        """
        best_results = []
        
        for img in images:
            current_results = self.extract_lines(img)
            
            for current_text, current_conf, current_box in current_results:
                matched = False
                
                for idx, (best_text, best_conf, best_box) in enumerate(best_results):
                    if compute_iou(current_box, best_box) > iou_threshold:
                        matched = True
                        
                        if current_conf > best_conf:
                            best_results[idx] = (current_text, current_conf, current_box)
                        break
                
                if not matched:
                    best_results.append((current_text, current_conf, current_box))
                    
        return best_results