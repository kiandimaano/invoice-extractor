from typing import List
import fitz
import numpy as np

def pdf_to_images(pdf_path: str, dpi: int = 300) -> List[np.ndarray]:
    # render every page of a scanned PDF to a BGR numpy array (open cv format)
    images = [] 
    zoom = dpi / 72
    matrix = fitz.Matrix(zoom, zoom)

    with fitz.open(pdf_path) as doc:
        for page in doc:
            pix = page.get_pixmap(matrix=matrix)

            img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)
            if pix.n == 4: # RGBA -> BGR
                img = img[:, :, [2, 1, 0]]
            elif pix.n == 3: # RGB -> BGR
                img = img[:, :, ::-1]
            images.append(np.ascontiguousarray(img))
        return images