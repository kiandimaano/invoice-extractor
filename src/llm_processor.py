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
    4. Format Cleanup: Convert all names and hospitals to Title Case. Add proper spacing for dates (e.g., "MonthDD,YYYY" should be "Month DD, YYYY").
    5. Signature Detection: Signatures are handwritten and rarely read correctly by OCR. They often appear as random clusters of symbols (e.g., "~~~", "_/.", "---", "J.D.", ".,/"), isolated cursive remnants, or gibberish text near the bottom of the document or near the doctor's name.

    Extract the corrected information into a strict JSON object. If a field is not found, use "".

    Use EXACTLY these JSON keys:
    - "receipt_no": The receipt number (e.g., "OR-12345").
    - "doctor_name": The name of the physician.
    - "prc_license": The full PRC License string including text.
    - "hospital": ONLY the name of the medical facility in Title Case. Do NOT include the address.
    - "date": The date of the receipt. Fix typos in the month name (e.g., "Augus" becomes "August").
    - "patient_name": The name of the patient (Remove prefixes like "Patient ").
    - "total_amount_php": The total amount billed (numbers only).
    - "signature": "Yes" if you detect the word "signature", "sign", OR if you detect random gibberish, stray letters, or clustered symbols (e.g., "~~", "_/", "///") typically representing a handwritten signature. Otherwise, "No".

    Raw OCR Text:
    {raw_text}
    """

    print(f"Processing page {page_num} with local LLM...")

    try:
        response = ollama.chat(
            model='qwen2.5:7b',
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