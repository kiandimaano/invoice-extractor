import re
import json
import os
from difflib import get_close_matches

BASE_DIR = os.path.dirname(os.path.dirname(__file__))
REFERENCE_FILE = os.path.join(BASE_DIR, 'entities', 'reference_data.json')

def load_reference_data():
    if os.path.exists(REFERENCE_FILE):
        with open(REFERENCE_FILE, 'r', encoding='utf-8') as f:
            return json.load(f)
    return {"hospitals": [], "doctor_names": [], "patient_names": []}

REFERENCE_DATA = load_reference_data()

def fuzzy_match_entity(val: str, category_list: list, cutoff: float = 0.5) -> str:
    """Matches raw extracted string against canonical reference values using fuzzy search."""
    if not val or not category_list:
        return val
    
    matches = get_close_matches(val, category_list, n=1, cutoff=cutoff)
    return matches[0] if matches else val

def strict_formatting(extracted_data: dict) -> dict:

    cleaned = extracted_data.copy()

    if cleaned.get('total_amount_php'):
        raw_amount = str(cleaned['total_amount_php'])
        numeric_only = re.sub(r'[^\d.]', '', raw_amount)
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

    if cleaned.get('hospital'):
        cleaned['hospital'] = fuzzy_match_entity(
            cleaned['hospital'], 
            REFERENCE_DATA.get('hospitals', []), 
            cutoff=0.4
        )
        
    if cleaned.get('doctor_name'):
        cleaned['doctor_name'] = fuzzy_match_entity(
            cleaned['doctor_name'], 
            REFERENCE_DATA.get('doctor_names', []), 
            cutoff=0.5
        )
        
    if cleaned.get('patient_name'):
        cleaned['patient_name'] = fuzzy_match_entity(
            cleaned['patient_name'], 
            REFERENCE_DATA.get('patient_names', []), 
            cutoff=0.5
        )
        
    return cleaned