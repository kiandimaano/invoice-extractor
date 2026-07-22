import cv2
import numpy as np
from typing import List

def deskew(img: np.ndarray) -> np.ndarray:
    # Retaining original deskewing logic
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 50, 150, apertureSize=3)
    lines = cv2.HoughLinesP(edges, 1, np.pi/180, 100, minLineLength=100, maxLineGap=10)
    
    if lines is None:
        return img
        
    angles = []
    for line in lines:
        x1, y1, x2, y2 = line[0]
        angle = np.degrees(np.arctan2(y2 - y1, x2 - x1))
        
        if -45 < angle < 45:
            angles.append(angle)
            
    if not angles:
        return img
        
    median_angle = np.median(angles)
    (h, w) = img.shape[:2]
    center = (w // 2, h // 2)
    matrix = cv2.getRotationMatrix2D(center, median_angle, 1.0)
    
    return cv2.warpAffine(img, matrix, (w, h),
                           flags=cv2.INTER_CUBIC,
                           borderMode=cv2.BORDER_REPLICATE)

def generate_image_variations(img: np.ndarray) -> List[np.ndarray]:
    """Generates three specific preprocessing variations for multipass OCR."""
    deskewed = deskew(img)
    
    gray = cv2.cvtColor(deskewed, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    contrast_enhanced = clahe.apply(gray)
    var1 = cv2.cvtColor(contrast_enhanced, cv2.COLOR_GRAY2BGR)

    # Variation 2: Heavy Denoise + Otsu's Binarization
    denoised = cv2.fastNlMeansDenoising(gray, h=5)
    _, binarized = cv2.threshold(denoised, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    var2 = cv2.cvtColor(binarized, cv2.COLOR_GRAY2BGR)
    
    # Variation 3: Baseline Deskewed Image 
    var3 = deskewed

    return [var1, var2, var3]