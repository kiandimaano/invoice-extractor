import re

def strict_formatting(extracted_data: dict) -> dict:
    # enforces strict data types on LLM's json output using regex

    cleaned = extracted_data.copy()

    if cleaned.get('total_amount_php'):
        raw_amount = str(cleaned['total_amount_php'])
        numeric_only = re.sub(f'[^\d.]', '', raw_amount)
        cleaned['total_amount_php'] = numeric_only
    
    if cleaned.get('prc_license'):
        raw_prc = str(cleaned['prc_license'])
        digits = re.sub(r'[^\d]', '', raw_prc)
        if digits:
            cleaned['prc_license'] = f"PRC Lic. No. {digits}"
        else:
            cleaned['prc_license'] = ''
    
    for key in ['patient_name', 'doctor_name']:
        if cleaned.get(key):
            raw_name = str(cleaned[key])
            fixed_name = re.sub(r'\b([a-zA-Z])\s+([a-zA-Z]{2,})\b', r'\1\2', raw_name)
            cleaned[key] = fixed_name

    if cleaned.get('receipt_no'):
        raw_receipt = str(cleaned['receipt_no'])
        match = re.search(r'OR\s*[-_]?\s*(\d+)', raw_receipt, re.IGNORECASE)
        if match:
            cleaned['receipt_no'] = f"OR-{match.group(1)}"
        
    return cleaned