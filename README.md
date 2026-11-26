# AI-Based Defect Prediction and Bug Detection in an E-Commerce Platform

Python simulation with two engines:
- Defect prediction using software metrics and scikit-learn.
- Bug detection using static analysis (Bandit/Pylint) and automated tests (pytest).
- Business analytics through Streamlit.

## Setup
```bash
python -m venv .venv
# Windows: .venv\\Scripts\\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

## Run
```bash
python -m src.data.generate_dataset
python -m src.models.train
python -m src.analysis.run_checks
streamlit run app.py
```
Or use the Streamlit sidebar buttons in order.

## Interpretation
Synthetic data is for demonstration only. A model risk score is not a verified real-world probability. Static-analysis findings are potential issues; failed tests show observed behaviour that differs from expectations. The payment example intentionally contains a negative-amount validation bug and a test that exposes it.

## Structure
```text
ecommerce_ai_quality/
├── app.py
├── requirements.txt
├── README.md
├── data/raw/
├── models/
├── reports/
├── sample_app/ecommerce/
├── src/
│   ├── config.py
│   ├── data/generate_dataset.py
│   ├── features/schema.py
│   ├── models/train.py
│   └── analysis/run_checks.py
└── tests/test_ecommerce.py
```
