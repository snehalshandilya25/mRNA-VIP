# mRNA-VIP – mRNA Vaccine Information and Prediction System

## 1. Project Overview

mRNA-VIP is an educational AI/ML project that demonstrates the integration of Machine Learning, Attention Mechanisms, Retrieval-Augmented Generation (RAG), and Large Language Models (LLMs).

The project combines synthetic risk classification, nucleotide sequence attention, guideline retrieval, structured AI report generation, and dashboard visualization.

**Disclaimer:** This is an educational prototype only. It is not a clinically validated system and must not be used for real-world medical, vaccination eligibility, or dosage decisions.

## 2. Project Objectives

- Develop a machine learning data pipeline.
- Train and evaluate classification models.
- Implement nucleotide sequence encoding and self-attention.
- Retrieve relevant guideline information using semantic search.
- Generate structured reports using a local LLM.
- Validate LLM responses using Pydantic.
- Visualize results using a combined dashboard.

## 3. Project Modules

### Module 1 – Data Pipeline and Risk Classifier
- Dataset validation and missing-value handling.
- Numerical feature standardization.
- Training and testing data splitting.
- Logistic Regression and Random Forest training.
- Model evaluation using classification reports and confusion matrices.
- Saving the selected model using Joblib.

### Module 2 – Sequence Encoding and Attention
- Encode RNA sequences containing A, C, G, and U.
- Generate Query, Key, and Value projections.
- Calculate self-attention weights.
- Generate an attention heatmap.

### Module 3 – Guideline Retrieval
- Split guideline documents into overlapping chunks.
- Generate embeddings using Sentence Transformers.
- Store embeddings in persistent ChromaDB.
- Retrieve relevant guideline chunks.
- Record retrieval latency.

### Module 4 – Local AI Integration
- Construct prompts using Module 1 and Module 3 outputs.
- Connect to a local Ollama model.
- Generate structured JSON responses.
- Validate responses using Pydantic.
- Retry once if validation fails.
- Apply the configured demonstration dose rule.
- Save JSON and Markdown reports.

### Module 5 – Dashboard
- ROC curve visualization.
- Attention heatmap visualization.
- Retrieval latency comparison.
- Save a combined dashboard at a minimum of 150 DPI.

## 4. Technologies Used

- Python 3.11
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Sentence Transformers
- ChromaDB
- Pydantic
- Joblib
- Ollama

## 5. Project Folder Structure

```text
mRNA-VIP/
│
├── data/
├── notebooks/
├── outputs/
│   ├── figures/
│   ├── reports/
│   └── chroma_db/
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
├── tests/
├── requirements.txt
├── .gitignore
└── README.md
```

## 6. Installation

### Step 1: Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd mRNA-VIP
```

### Step 2: Create a virtual environment

```bash
python -m venv venv
```

### Step 3: Activate the environment

```powershell
.\venv\Scripts\Activate.ps1
```

### Step 4: Install dependencies

```bash
pip install -r requirements.txt
```

### Step 5: Set up Ollama

Install Ollama and download the local model:

```bash
ollama pull llama3.2:1b
```

Make sure the Ollama service is running before executing Module 4.

## 7. Running the Project

Run these commands from the main project directory.

**Module 1:**

```bash
python src/risk_model.py
```

**Module 2:**

```bash
python src/attention.py
```

**Module 3:**

```bash
python src/rag_index.py
```

**Module 4:**

```bash
python src/run_module4.py
```

**Module 5:**

```bash
python src/dashboard.py
```

Run Module 1 and build the Module 3 index before running the integrated Module 4 script.

## 8. Sample Development Results

Observed results during project testing:

| Metric | Result |
|---|---|
| ROC AUC | 0.79 |
| Retrieval latency | Approximately 0.02–0.19 seconds |
| LLM response validation | Successful |
| Report generation | Successful |
| Dashboard resolution | Approximately 300 DPI |
| Dashboard panels | 3 |

These are observed development results, not guaranteed performance benchmarks.

## 9. Generated Output Files

- `outputs/risk_model.joblib`
- `outputs/figures/attention_heatmap.png`
- `outputs/figures/dashboard.png`
- `outputs/retrieval_latency.csv`
- `outputs/reports/integrated_demo_report.json`
- `outputs/reports/integrated_demo_report.md`

## 10. Future Improvements

- Improve retrieval relevance and chunking.
- Add automated end-to-end tests.
- Develop a web-based user interface.
- Improve logging and error handling.
- Add additional evaluation metrics.
- Improve deployment and reproducibility.

## 11. Disclaimer

mRNA-VIP is an educational software prototype. Its machine learning predictions and LLM-generated outputs are not clinically validated and must not be used to make real-world medical, vaccination eligibility, or dosage decisions.

## 12. Author

Developed as an AI/ML learning project.