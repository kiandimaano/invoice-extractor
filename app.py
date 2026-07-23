import cv2
import os
import glob

from src.pdf_converter import pdf_to_images
from src.jpg_preprocess import generate_image_variations
from src.ocr_engine import InvoiceOCR
from src.llm_processor import clean_receipt_data_to_csv

def run_test():
    print("Initializing PaddleOCR engine...")
    ocr_engine = InvoiceOCR(lang="en")

    pdf_files = glob.glob("data/*.pdf")

    if not pdf_files:
        print("No PDF files found in data folder")
        return
    
    print(f"Found {len(pdf_files)} PDF(s). Starting batch test...\n" + "-"*40)

    for test_pdf in pdf_files:
        print(f"\nTesting file: {test_pdf}")

        print("Converting PDF to OpenCV format...")
        try:
            images = pdf_to_images(test_pdf, dpi=300)
        except Exception as e:
            print(f"Conversion failed for {test_pdf} with error: {e}")
            continue

        if not images:
            print(f"Error: The function returned an empty list for {test_pdf}")
            continue

        first_page = images[0]

        print(f"Success! Converted {len(images)} page(s).")
        print(f"Success! Converted {len(images)} page(s).")
        
        for page_index, page_image in enumerate(images, start=1):
            print(f"\n--- Processing Page {page_index} ---")
            print(f"Array Data Type: {type(page_image)}")
            print(f"Image Shape (Height, Width, Channels): {page_image.shape}")

            base_name = os.path.basename(test_pdf).replace(".pdf", "")
            
            print("Generating multiple image variations for multipass OCR...")
            try:
                image_passes = generate_image_variations(page_image)
                print(f"Generated {len(image_passes)} variations successfully!")
                
                cv2.imwrite(f"{base_name}_page_{page_index}_cleaned_primary.jpg", image_passes[0])
                
            except Exception as e:
                print(f"Preprocessing failed for page {page_index} of {test_pdf} with error: {e}")
                continue
            
            print("\nTesting Multipass OCR Engine...")
            try:
                extracted_lines = ocr_engine.multipass_extract(image_passes)
                
                if extracted_lines:
                    print(f"OCR Success! Detected {len(extracted_lines)} lines of high-confidence text.")

                    text_only_list = [text for text, conf, box in extracted_lines]

                    print("\n=== RAW OCR OUTPUT ===")
                    for line in text_only_list:
                        print(line)
                    print("======================\n")
                    
                    clean_receipt_data_to_csv(text_only_list, page_num=page_index, output_csv=" Invoice_Extract.csv")
                else:
                    print(f"OCR completed but no text was found on page {page_index}.")
            except Exception as e:
                print(f"OCR extraction failed for page {page_index} of {test_pdf} with error: {e}")
            
    print("\n" + "-"*40)
    print("Batch processing complete!")

run_test()