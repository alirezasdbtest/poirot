# Poirot NER
### Persian Named Entity Recognition

Poirot NER is a Persian Named Entity Recognition (NER) application built with **Streamlit** and powered by an optimized **ONNX INT8** model.

The application identifies and extracts named entities from Persian text, highlights them in context, and provides a structured summary of the detected entities.

## Features

- **Persian NER:** Detects named entities in Persian text.
- **ONNX INT8 Inference:** Uses an optimized quantized model for efficient CPU inference.
- **Long Text Support:** Processes texts longer than the model's maximum sequence length using overlapping chunks.
- **Entity Highlighting:** Highlights detected entities directly within the original text.
- **Entity Statistics:** Displays the frequency and distribution of detected entity types.
- **Detailed Results:** Provides entity labels, extracted text, and character positions.
- **CSV Export:** Allows users to download detection results.
- **Interactive Web Interface:** Built with Streamlit, featuring a Persian-friendly interface.
- **Background Music:** Includes an optional Poirot-inspired theme audio player.

## Model

The application uses the following Hugging Face model:

**[alireza380/poirot-persian-ner](https://huggingface.co/alireza380/poirot-persian-ner)**

The model is loaded in ONNX format and uses INT8 quantization to reduce inference overhead.

## Tech Stack

- Python
- Streamlit
- Hugging Face Transformers
- ONNX Runtime
- ONNX
- PyTorch
- NumPy
- Pandas
- Matplotlib

## Project Structure

```text
Poirot-NER/
│
├── app.py                  # Main Streamlit application
├── requirements.txt        # Python dependencies
├── README.md               # Project documentation
│
├── assets/
│   └── poirot_theme.mp3    # Background music
│
└── .gitignore
```

The ONNX model and tokenizer files are downloaded from Hugging Face when the application starts.

## Installation

### 1. Clone the Repository

```bash
git clone https://github.com/alirezasdb/Poirot-NER.git
cd Poirot-NER
```

### 2. Create a Virtual Environment

```bash
python -m venv .venv
```

Activate it on Windows:

```powershell
.venv\Scripts\activate
```

On Linux or macOS:

```bash
source .venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

## Running the Application

Start the Streamlit application:

```bash
streamlit run app.py
```

Then open the local URL displayed in the terminal, usually:

```text
http://localhost:8501
```

## How to Use

1. Open the application in your browser.
2. Enter or paste Persian text into the input area.
3. Click the analysis button.
4. View the highlighted named entities.
5. Explore entity statistics and detailed extraction results.
6. Export the results as a CSV file if needed.

## Long Text Processing

Transformer-based token classification models have a maximum input sequence length.

To support longer Persian texts, Poirot NER divides the input into smaller token chunks with overlapping regions. Predictions are then mapped back to the original character positions and duplicate detections are removed.

This approach helps preserve entity boundaries across chunk transitions.

## Performance

The application uses ONNX Runtime with an INT8-quantized model to make inference more practical on CPU-based systems.

Actual performance depends on the hardware, input length, and runtime environment.

## Deployment

The application can be deployed using [Streamlit Community Cloud](https://share.streamlit.io/).

Basic deployment steps:

1. Push the project to a public GitHub repository.
2. Open Streamlit Community Cloud.
3. Connect your GitHub account.
4. Select the repository and `app.py` as the entry point.
5. Deploy the application.

## License

This repository is intended for educational and research purposes. Please check the model repository and its license before redistributing or using the model commercially.

---

**Poirot NER** — Finding the names hidden in Persian text.