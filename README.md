# Medical Assistant AI Chatbot

**An AI-powered Medical Assistant combining RAG (Retrieval-Augmented Generation) over medical PDFs, specialty-scoped vector namespaces, and disease-symptom analysis.**

Built by **Aryan Khatri** (`@aryan1307`) with **Streamlit**, **FastAPI**, **LangChain**, and **Python**.

---

## Features

- **Medical Document Q&A (RAG)**: Upload medical PDFs into specialty-scoped namespaces (e.g., Diabetes, General Medicine) and query them with grounded citations.
- **Interactive Chat UI**: Clean Streamlit interface with document uploader, namespace/specialty tag selectors, and chat history export.
- **Disease & Symptoms Catalog**: Browse and query structured symptom/disease datasets alongside uploaded medical literature.
- **Evaluation & Diagnostics**: Includes classification evaluation metrics and confusion matrix visualizations in `medicalAssistant-main 2/assets/`.

---

## Screenshots

### Medical Assistant Chat UI
![Medical Assistant Chat UI](docs/screenshots/chatbot-ui.png)

### Architecture

```mermaid
flowchart LR
    U[Streamlit Chat UI] -->|REST API| B[FastAPI Backend]
    B --> RAG[LangChain RAG Pipeline]
    RAG --> V[(Vector Store / Specialty Namespaces)]
    RAG --> LLM[LLM Reasoning]
```

### Evaluation
![Classification Confusion Matrix](docs/screenshots/confusion-matrix.png)

---

## Project Structure

```text
Medical-Chatbot/
├── datasets/
│   └── Training_schema.md
├── docs/
│   └── screenshots/
└── medicalAssistant-main 2/
    ├── assets/                 # Sample PDFs (DIABETES.pdf) & evaluation plots
    ├── client/                 # Streamlit frontend (app.py)
    ├── server/                 # FastAPI backend (main.py, routes, modules)
    └── pyproject.toml
```

---

## Quick Start

### 1. Start the Backend (`server`)
```bash
cd "medicalAssistant-main 2/server"
pip install -r requirements.txt
cp .env.example .env   # Configure your API keys / vector DB settings
uvicorn main:app --reload --port 8000
```

### 2. Start the Frontend (`client`)
```bash
cd "medicalAssistant-main 2/client"
pip install -r requirements.txt
streamlit run app.py
```

Open **http://localhost:8501** in your browser.

---

## Disclaimer

This project is for educational and research purposes only and is **not** a substitute for professional medical advice, diagnosis, or treatment.
