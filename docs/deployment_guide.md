# Deployment Guide
## Sales Prediction using Machine Learning

This guide outlines how to run and deploy the FastAPI web service and Streamlit dashboard locally and using Docker containers.

---

## 💻 Local Deployment

### 1. Requirements Setup
Make sure you have python 3.10+ and a virtual environment set up:
```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### 2. Run Data Pipeline & Training
Generate datasets and train model pickles:
```bash
python src/load_data.py
python src/train.py
```

### 3. Start FastAPI Service
```bash
uvicorn src.api:app --host 127.0.0.1 --port 8000 --reload
```
Test using: `curl http://127.0.0.1:8000/`

### 4. Start Streamlit Dashboard
```bash
streamlit run src/dashboard.py
```
Open `http://localhost:8501` to view.

---

## 🐳 Docker Deployment

To build and run both services using Docker Compose:

### 1. Build and Run Container Services
```bash
docker-compose up --build
```
This builds:
- **FastAPI prediction API**: Exposed on port `8000`
- **Streamlit dashboard UI**: Exposed on port `8501`

### 2. Stop Containers
```bash
docker-compose down
```
All training artifacts (`models/best_model.pkl`, etc.) are mounted/copied into containers at build time.
