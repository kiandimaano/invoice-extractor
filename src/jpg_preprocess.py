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
    
    # Variation 1: CLAHE Contrast Enhancement
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    var1 = cv2.cvtColor(clahe.apply(gray), cv2.COLOR_GRAY2BGR)

    # Variation 2: Sharpening Filter (enhances digits and faint characters)
    kernel = np.array([[0, -1, 0], 
                       [-1, 5, -1], 
                       [0, -1, 0]])
    sharpened = cv2.filter2D(gray, -1, kernel)
    var2 = cv2.cvtColor(sharpened, cv2.COLOR_GRAY2BGR)
    
    # Variation 3: Original Deskewed Baseline
    var3 = deskewed

    return [var1, var2, var3]