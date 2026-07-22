# DocMind AI · Chat With Your PDFs Using AI

DocMind AI is a Streamlit application that lets you upload PDF documents and chat with them using AI. It can answer questions about your documents, and generate summaries, practice questions, MCQs, and study notes — each downloadable as a formatted PDF.

## Overview

The app uses Google Gemini for language reasoning, LangChain for text processing, and FAISS for vector search. Uploaded PDFs are chunked, embedded, and indexed locally, so questions are answered using only the relevant parts of your documents rather than the whole file at once.

## Key Features

* Upload and process multiple PDF files at once
* Ask natural-language questions about your documents
* Vector search (FAISS) to retrieve the most relevant context before answering
* Chat history for the current session
* One-click generation of:
  * Document summaries
  * Practice questions
  * Multiple-choice questions (MCQs)
  * Structured study notes
* Download any generated content as a clean, formatted PDF
* Friendly error handling and progress feedback throughout

## Architecture (high level)

* **UI**: Streamlit
* **PDF parsing**: PyPDF2 (text extraction)
* **Text chunking**: LangChain recursive character text splitter
* **Embeddings & vector store**: Google Generative AI embeddings + FAISS
* **LLM**: Google Gemini (via `google-generativeai` and `langchain-google-genai`)
* **PDF export**: ReportLab
* **Config**: `.env` for secrets

## Quick Start

### 1) Set up the environment

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2) Configure your API key

Create a `.env` file in the project root:

```env
GOOGLE_API_KEY=your_google_ai_api_key
```

Get a free API key from [Google AI Studio](https://makersuite.google.com/app/apikey).

### 3) Run the app

```bash
streamlit run app.py
# or, if streamlit isn't on your PATH:
python -m streamlit run app.py
```

Then open [http://localhost:8501](http://localhost:8501) in your browser.

## Usage

1. Upload one or more PDF files from the sidebar.
2. Click **Process Documents** to build the vector index.
3. Use the AI-powered feature buttons (Summarize, Generate Questions, Create MCQs, Generate Notes), or type a question directly to chat with your documents.
4. Download any generated content as a PDF from the **Download Generated Content** section.

## Requirements

* Python 3.9 or later
* A valid Google AI API key

## Troubleshooting

* **`GOOGLE_API_KEY not found`** — make sure `.env` exists in the project root and contains a valid key, or set the variable directly on your host platform.
* **Streamlit command not found** — run with `python -m streamlit run app.py` and confirm dependencies are installed.
* **PDF text not extracting** — the file may be scanned/image-only or password protected. This app does not include OCR.
* **Slow or failed processing on large files** — try splitting large PDFs or uploading fewer files at once.

## Security and Privacy

* PDFs are processed in memory during your session and indexed locally via FAISS.
* Never commit your real `.env` file or API key to version control.
* Review your organization's data handling policies before uploading sensitive documents.

## Acknowledgements

Built with Google Gemini, LangChain, FAISS, ReportLab, and Streamlit.

---

Developed by Ashutosh.
