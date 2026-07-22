
# OCR Medical Receipt Processing System

## Overview
This project extracts structured information from scanned medical receipt PDFs using PaddleOCR, image preprocessing, rule-based cleaning, and a local LLM. The final output is a CSV containing normalized receipt fields.

## System Architecture

```mermaid
flowchart TD
    A[PDF Receipts]
    B["pdf_converter.py<br/>(Convert PDF pages to images)"]
    C["jpg_preprocess.py<br/>(Deskew & image enhancement)"]
    D["ocr_engine.py<br/>(PaddleOCR + merge OCR results)"]
    E["llm_processor.py<br/>(Local LLM field extraction)"]
    F["regex_cleaner.py<br/>(Regex validation + fuzzy correction)"]
    G[final_output.csv]

    A --> B
    B --> C
    C --> D
    D --> E
    E --> F
    F --> G
```

## Modules

| File | Purpose |
|------|---------|
| app.py | Main entry point. Finds PDFs, converts pages, preprocesses images, performs OCR, extracts structured data, and saves CSV. |
| src/pdf_converter.py | Converts PDF pages into OpenCV images using PyMuPDF. |
| src/jpg_preprocess.py | Performs deskewing and image preprocessing to improve OCR accuracy. |
| src/ocr_engine.py | Initializes PaddleOCR, performs OCR, merges overlapping detections, and returns ordered text. |
| src/llm_processor.py | Sends OCR text to a local Ollama LLM for structured extraction and writes CSV output. |
| src/regex_cleaner.py | Cleans extracted values using regex validation and fuzzy matching against known entities. |
| entities/reference_data.json | Dictionary containing known hospitals, doctors, and patients for OCR correction. |
| data/*.pdf | Sample scanned medical receipts used for testing. |

## Data Flow

1. User places scanned PDFs inside `data/`.
2. `app.py` scans every PDF.
3. `pdf_converter.py` converts each page to an image.
4. `jpg_preprocess.py` improves image quality.
5. `ocr_engine.py` extracts text using PaddleOCR.
6. `llm_processor.py` prompts a local LLM to extract receipt fields.
7. `regex_cleaner.py` validates and corrects extracted entities.
8. Cleaned records are appended to `final_output.csv`.

## Dependencies

Create a venv file.

```bash
python -m venv venv
```

Activate venv before installing dependencies
```bash
 ./venv/Scripts/activate   
```

- Python 3.8.10
- PaddleOCR
- PaddlePaddle
- OpenCV
- PyMuPDF
- NumPy
- Ollama
- difflib
- JSON
- ...

Example:

```bash
pip install -r requirements.txt
```

Install Ollama separately and pull the required model.

## Install Ollama

The project uses Ollama to run a local Large Language Model (LLM) for information extraction.
Unlike cloud services (OpenAI, Claude, Gemini), Ollama runs completely offline.

## Windows

Download Ollama from

https://ollama.com/download

Run the installer.

After installation, restart the computer.

Open Windows Powershell.

Verify installation.

```bash
ollama --version
```

Expected output

```
ollama version 0.xx.x
```

## Download the Required Language Model
The application requires an LLM capable of structured information extraction.

```bash
ollama pull qwen2.5.7:b
```

Verify installed models.
```bash
ollama list
```

```
NAME           SIZE

qwen2.5:7b     4.7 GB
```

## Test the LLM
Enter in terminal
```bash
ollama run llama3
```

Type

```
Hello
```

Expected response

```
Hello! How can I help you today?
```

Exit

```
/bye
```


## Project Structure

```text
project/
│
├── app.py
├── data/
├── entities/
│   └── reference_data.json
└── src/
    ├── pdf_converter.py
    ├── jpg_preprocess.py
    ├── ocr_engine.py
    ├── llm_processor.py
    └── regex_cleaner.py
```

## Setup

1. Install Python.
2. Clone the repository.
3. Install dependencies.
4. Install and start Ollama.
5. Download the LLM used by `llm_processor.py`.
6. Place scanned PDFs inside the `data/` folder.

## Running

```bash
python app.py
```

The application automatically:

- Detects PDF files
- Converts each page
- Preprocesses images
- Executes OCR
- Extracts structured fields
- Writes results to `final_output.csv`

## Expected Output

Console:

```text
Initializing PaddleOCR...
Found 5 PDF(s)
Processing...
Completed.
```

Generated output:

```text
final_output.csv
```

containing normalized receipt information.

## Design Notes

- Image preprocessing improves OCR robustness.
- PaddleOCR performs multilingual text recognition.
- Local LLM compensates for OCR mistakes and converts free text into structured fields.
- Regex and fuzzy matching provide deterministic post-processing and entity normalization.
