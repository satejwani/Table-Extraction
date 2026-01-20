# 🎯 Table Extraction Using OCR

Extract tables from images and export them to CSV / JSON formats. This repository provides a simple, extensible Python-based toolkit for detecting table regions, extracting cell text, and converting tabular data into machine-readable formats.

## 🚀 Features
- Detect table regions in images (photos or scans)
- Extract table data from images using OCR
- Extract tables from PDFs using PDF table-parsing libraries
- Export results to CSV, JSON, and Excel (.xlsx)
- Command-line interface for batch processing
- Optional lightweight Flask REST API / web UI for interactive use
- Extensible pipeline: swap OCR or PDF parsers as needed

## 🛠 Tech Stack
- Language: Python
- Image processing: OpenCV
- OCR: Tesseract (pytesseract)
- PDF table extraction (optional): Camelot, tabula-py (requires additional system deps)
- Data handling: pandas
- Web UI / API (optional): Flask
- Output formats: CSV, JSON, Excel

## **Installation**

### **Prerequisites**
- Python 3.8+
- Conda

### **Setup**

1. **Clone the Repository**

   Clone the repository to your local machine:

   ```bash
   git clone https://github.com/satejwani/Table-Extraction.git
   cd table-transformer
   ```

2. **Create and Activate Conda Environment**

   Create a new conda environment and activate it:

   ```bash
   conda create --name myenv python=3.12.7
   conda activate myenv
   ```

3. **Install PaddlePaddle**

   Install PaddlePaddle in the conda environment:

   ```bash
   python -m pip install paddlepaddle==3.0.0rc1 -i https://www.paddlepaddle.org.cn/packages/stable/cpu/
   ```

4. **Install PaddleOCR**

   Install PaddleOCR:

   ```bash
   pip install paddleocr
   ```

5. **Install Additional Dependencies**

   Install other required packages:

   ```bash
   pip install pytorch
   pip install ultralytics pandas
   pip install streamlit
   ```



## 📂 Project Structure
```
project/
├── src/
│   ├── streamlit_app.py       # Streamlit application
│   ├── table_creator/
│   │   └── processing.py      # Core processing logic
│   ├── models/
│   │   └── text.py            # table detection and text recognition
│
├── requirements.txt           # Dependencies
├── README.md                  # Project documentation
└── .gitignore                 # Git ignore configuration
```


### **Usage**
Run the Streamlit app to interact with the tool:

```bash
streamlit run src/streamlit_app.py
```

## 🧩 Notes & Tips
- OCR quality depends heavily on image quality and preprocessing (deskewing, denoising, thresholding).
- For native PDFs, prefer Camelot/tabula-py as they can read table structures more reliably than OCR.
- Tune OpenCV table-detection parameters (line detection, morphology) for different document styles.

### **Contributions**
Contributions are welcome! Please fork the repository and submit a pull request with your improvements or new features.

## 📜 License
MIT License

## 👨‍💻 Author
<<<<<<< HEAD
Satej
=======
Satej
>>>>>>> 2160fd1c622b0e329e7826c294bb93caed5f8489
