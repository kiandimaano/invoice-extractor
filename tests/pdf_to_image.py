import cv2
import os
import sys
import glob

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.pdf_converter import pdf_to_images
from src.jpg_preprocess import preprocess
from src.ocr_engine import InvoiceOCR 

def run_test():
    print("Initializing PaddleOCR engine...")
    ocr_engine = InvoiceOCR(lang="en")

    # Look for PDF files in the data directory
    pdf_files = glob.glob("../data/*.pdf")

    if not pdf_files:
        print("No PDF files found in data folder")
        return
    
    print(f"Found {len(pdf_files)} PDF(s). Starting batch test...\n" + "-"*40)

    # Iterate through all discovered PDF files
    for test_pdf in pdf_files:
        print(f"\nTesting file: {test_pdf}")

        print("Converting PDF to OpenCV format...")
        try:
            images = pdf_to_images(test_pdf, dpi=300)
        except Exception as e:
            print(f"Conversion failed for {test_pdf} with error: {e}")
            continue # Skip to the next file if this one fails

        if not images:
            print(f"Error: The function returned an empty list for {test_pdf}")
            continue

        # Grab the first page for testing
        first_page = images[0]
        
        # Print out the technical matrix details to confirm it is OpenCV-ready
        print(f"Success! Converted {len(images)} page(s).")
        print(f"Array Data Type: {type(first_page)}")
        print(f"Image Shape (Height, Width, Channels): {first_page.shape}")

        base_name = os.path.basename(test_pdf).replace(".pdf", "")
        
        print("Running OpenCV cleanup and deskewing...")
        try:
            # Pass the first page into the preprocess function
            cleaned_page = preprocess(first_page)
            print("Preprocessing complete!")
        except Exception as e:
            print(f"Preprocessing failed for {test_pdf} with error: {e}")
            continue
        
        # Save the cleaned image
        cleaned_name = f"{base_name}_cleaned_test.jpg"
        cv2.imwrite(cleaned_name, cleaned_page)
        print(f"💾 Saved the CLEANED page as: '{cleaned_name}'")
        
        print("\nTesting OCR Engine on cleaned page...")
        try:
            # Extract lines from the preprocessed image using InvoiceOCR
            extracted_lines = ocr_engine.extract_lines(cleaned_page)
            
            if extracted_lines:
                print(f"OCR Success! Detected {len(extracted_lines)} lines of text.")
                print("Sample output (first 5 lines):")
                # Iterate through the returned list of (text, confidence, bounding_box)
                for idx, (text, conf, box) in enumerate(extracted_lines[:5]):
                    print(f"  Line {idx + 1}: '{text}' (Confidence: {conf:.2f})")
            else:
                print("OCR completed but no text was found on this page.")
        except Exception as e:
            print(f"OCR extraction failed for {test_pdf} with error: {e}")
            
    print("\n" + "-"*40)
    print("Batch processing complete!")

if __name__ == "__main__":
    run_test()