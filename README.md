# mRNA-VIP – mRNA Vaccine Information and Prediction System

An educational AI/ML project demonstrating the integration of Machine Learning, Self-Attention, Retrieval-Augmented Generation (RAG), and Large Language Models (LLMs).

## 1. Project Overview

mRNA-VIP is an educational AI/ML prototype that demonstrates how multiple artificial intelligence techniques can be integrated into a single pipeline.

The project combines:
- Machine Learning for synthetic risk classification.
- Nucleotide sequence encoding and self-attention.
- Semantic search and guideline retrieval using RAG.
- Local LLM integration for structured report generation.
- Pydantic-based validation of AI-generated responses.
- Dashboard visualization of project results.

**Disclaimer:** This is an educational prototype only. It is not a clinically validated system and must not be used for real-world medical, vaccination eligibility, or dosage decisions.

## 2. Project Objectives

- Build a structured machine learning data pipeline.
- Train and evaluate classification models.
- Implement nucleotide sequence encoding and self-attention.
- Retrieve relevant information using semantic search.
- Integrate a locally running Large Language Model.
- Validate generated responses using Pydantic.
- Visualize project results through a combined dashboard.

## 3. Technologies Used

| Category | Technologies |
|---|---|
| Programming Language | Python 3.11 |
| Data Processing | Pandas, NumPy |
| Machine Learning | Scikit-learn |
| Deep Learning / Attention | NumPy |
| Embeddings | Sentence Transformers |
| Vector Database | ChromaDB |
| LLM Integration | Ollama, Llama 3.2:1B |
| Data Validation | Pydantic |
| Visualization | Matplotlib |
| Model Persistence | Joblib |
| Version Control | Git and GitHub |

## 4. Project Modules

### Module 1 – Data Pipeline and Risk Classification

- Validates required dataset columns.
- Handles missing values using median and mode imputation.
- Standardizes numerical features.
- Performs stratified train-test splitting.
- Trains Logistic Regression and Random Forest classifiers.
- Evaluates models using precision, recall, F1-score, and confusion matrices.
- Saves the selected model using Joblib.

### Module 2 – Sequence Encoding and Attention

- Validates nucleotide sequences containing A, C, G, and U.
- Encodes nucleotide sequences into numerical representations.
- Implements Query, Key, and Value projections.
- Calculates self-attention weights.
- Generates an attention heatmap.

### Module 3 – Guideline Retrieval using RAG

- Processes the safety guideline text.
- Splits documents into overlapping text chunks.
- Generates dense vector embeddings.
- Stores embeddings in a persistent ChromaDB collection.
- Retrieves relevant guideline chunks using semantic similarity.
- Records retrieval latency.

### Module 4 – Local LLM Integration and Report Generation

- Defines structured output using Pydantic.
- Constructs prompts using outputs from Modules 1 and 3.
- Integrates a locally running Ollama model.
- Validates LLM responses against the required schema.
- Implements one retry when response validation fails.
- Applies a demonstration-only dose-bound check.
- Saves validated reports in JSON and Markdown formats.

### Module 5 – Dashboard Visualization

Combines project visualizations into a single dashboard containing:

1. Machine Learning ROC curve.
2. Nucleotide sequence attention heatmap.
3. Retrieval latency comparison chart.

## 5. Project Structure

```text
mRNA-VIP/
│
├── data/
│   ├── patient_records.csv
│   ├── patient_records_clean.csv
│   └── mrna_safety_guidelines.txt
│
├── src/
│   ├── data_pipeline.py
│   ├── risk_model.py
│   ├── attention.py
│   ├── rag_index.py
│   ├── schemas.py
│   ├── prompt_builder.py
│   ├── report_generator.py
│   ├── dashboard.py
│   ├── llm_client.py
│   └── run_module4.py
│
├── outputs/
│   ├── figures/
│   ├── reports/
│   ├── chroma_db/
│   ├── risk_model.joblib
│   └── retrieval_latency.csv
│
├── tests/
├── requirements.txt
├── .gitignore
└── README.md
```

## 6. Installation and Setup

### Prerequisites

- Python 3.11
- Git
- Ollama

### Step 1 – Clone the repository

```bash
git clone https://github.com/snehalshandilya25/mRNA-VIP.git
```

```bash
cd mRNA-VIP
```

### Step 2 – Create a virtual environment

```bash
python -m venv venv
```

Activate it on Windows:

```powershell
.\venv\Scripts\Activate.ps1
```

### Step 3 – Install dependencies

```bash
pip install -r requirements.txt
```

### Step 4 – Set up Ollama

Install Ollama and download the model:

```bash
ollama pull llama3.2:1b
```

Make sure the Ollama service is running before executing the LLM integration.

## 7. Running the Project

Run the following commands from the project root directory.

### Train the machine learning models

```bash
python src/risk_model.py
```

### Run the attention module

```bash
python src/attention.py
```

### Build the guideline retrieval index

```bash
python src/rag_index.py
```

### Run Module 4 validation tests

```bash
python src/schemas.py
```

### Run the integrated LLM demonstration

```bash
python src/run_module4.py
```

The integrated demonstration uses a synthetic profile and retrieved guideline text to generate a structured educational report.

## 8. Generated Outputs

The project generates several outputs, including:

- Trained machine learning model.
- Classification reports.
- Confusion matrices.
- ROC curve data.
- Attention heatmap.
- Persistent ChromaDB vector collection.
- Retrieval latency records.
- Structured JSON and Markdown reports.
- Combined project dashboard.

## 9. Key Learning Outcomes

Through this project, I gained practical experience with:

- End-to-end machine learning pipelines.
- Data preprocessing and feature standardization.
- Classification model evaluation.
- Attention mechanisms.
- Text embeddings and semantic search.
- Vector databases and RAG architecture.
- Local LLM integration using Ollama.
- Structured AI response validation.
- Python project organization and GitHub version control.

## 10. Limitations and Disclaimer

This project is intended strictly for educational and demonstration purposes.

- The classification model is not clinically validated.
- The dataset and demonstration profile must not be interpreted as real patient assessments.
- Retrieved guideline text is not a substitute for authoritative clinical guidance.
- Generated reports are not medical recommendations.
- No real-world vaccine eligibility or dosage decisions should be made using this project.

## 11. Author

**Snehal Shandilya**

GitHub: [snehalshandilya25](https://github.com/snehalshandilya25)

Project Repository: [mRNA-VIP](https://github.com/snehalshandilya25/mRNA-VIP)
