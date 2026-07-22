import ollama
import json
import csv
import os

from src.regex_cleaner import strict_formatting

def clean_receipt_data_to_csv(ocr_lines: list, page_num: int, output_csv: str = "processed_receipts.csv"):
    """
    Take raw OCR text lines, use local LLM to extract fields, append result to CSV file.
    """

    raw_text = "\n".join(ocr_lines)

    prompt = f"""
    You are a meticulous Medical Data Proofreader. I am providing you with raw text extracted from a medical receipt via an OCR (Optical Character Recognition) engine. 
    
    OCR engines frequently make specific types of mistakes. You must detect and correct these mistakes using your knowledge of the English and Filipino language, medical terminology, and common Philippine names.
    
    APPLY THESE CORRECTION RULES BEFORE EXTRACTING:
    1. The "Merged Word" Error: OCR often deletes spaces between words. If you see a long string of characters that contains multiple valid words, you MUST insert spaces (e.g., if you see "MEDICALCENTER", output "Medical Center").
    2. The "Fractured Word" Error: OCR sometimes inserts spaces in the middle of a word. If a name or word is broken incorrectly, merge it back together.
    3. The "Visual Typo" Error: OCR misreads shapes. Watch out for 'n' misread as 'u', '5' misread as 'S', or random letters appended to the ends of names. Fix these to form common, valid names and words.
    4. Format Cleanup: Convert all names and hospitals to Title Case. Add proper spacing after punctuation (e.g., "April30,2024" should be "April 30, 2024").

    Extract the corrected information into a strict JSON object. If a field is not found, use "".

    Use EXACTLY these JSON keys:
    - "receipt_no": The receipt number (e.g., "OR-12345").
    - "doctor_name": The name of the physician.
    - "prc_license": The full PRC License string including text.
    - "hospital": ONLY the name of the medical facility in Title Case. Do NOT include the address.
    - "date": The date of the receipt.
    - "patient_name": The name of the patient (Remove prefixes like "Patient ").
    - "total_amount_php": The total amount billed (numbers only).
    - "signature": "Yes" if there is a mention of a signature or sign, otherwise "No".

    Raw OCR Text:
    {raw_text}
    """

    print(f"Processing page {page_num} with local LLM...")

    try:
        response = ollama.chat(
            model='phi3',
            messages=[{'role': 'user', 'content': prompt}],
            format='json',
            options={'temperature': 0.1}
        )

        data = json.loads(response['message']['content'])

        data = strict_formatting(data)

        csv_row = {
            'Page': page_num,
            'Receipt No.': data.get('receipt_no', ''),
            'Doctor Name': data.get('doctor_name', ''),
            'PRC License': data.get('prc_license', ''),
            'Hospital': data.get('hospital', ''),
            'Date': data.get('date', ''),
            'Patient Name': data.get('patient_name', ''),
            'Total Amount (PHP)': data.get('total_amount_php', ''),
            'Signature': data.get('signature', '')
        }

        file_exists = os.path.isfile(output_csv)

        with open(output_csv, mode='a', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=csv_row.keys())

            if not file_exists:
                writer.writeheader()

            writer.writerow(csv_row)
        
        print(f"Successfully appended Page {page_num} to '{output_csv}'")

    except Exception as e:
        print(f"LLM Processing failed: {e}'")
        return None

# if __name__ == "__main__":
#     # Simulating the messy OCR output from a sample receipt
#     messy_ocr_output = [
#         "Philippine General Hospitale",
#         "Taft Avenue, Ermita, Manila.",
#         "Dr. Melchora Aquino",
#         "PRC Lic. No. 00000",
#         "OFFICIAL RECEIPT",
#         "OR-12345",
#         "January 01, 2026",
#         "Patient Donald Trump",
#         "1000",
#         "Sign"
#     ]
    
#     # Test the function (this will create 'cleaned_receipts.csv' in your directory)
#     clean_receipt_data_to_csv(messy_ocr_output, page_num=1)