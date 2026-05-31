# 🏭 Industrial Digital Twin — Predictive Maintenance

> AI-Powered · Real-Time Streaming · Explainable AI

---

## Overview

A full-stack Digital Twin framework for industrial machinery that:
- Predicts **Remaining Useful Life (RUL)** with uncertainty quantification
- Detects **anomalies** before failure occurs
- Explains predictions with **SHAP-based XAI**
- Streams live sensor data via **Kafka / MQTT**
- Visualizes everything in a **real-time Streamlit dashboard**

**Dataset:** NASA C-MAPSS (FD001–FD004)
**Paper target:** Machines (MDPI) · IEEE Access

---

## Roadmap

| فاز | عنوان | وضعیت |
|-----|--------|--------|
| 0 | Architecture & Setup | ✅ Done |
| 1 | Data & EDA | 🔄 In Progress |
| 2a | Anomaly Detection | ⏳ Pending |
| 2b | RUL Prediction | ⏳ Pending |
| 3 | Digital Twin Engine | ⏳ Pending |
| 4 | Explainability (XAI) | ⏳ Pending |
| 5 | Real-Time Streaming | ⏳ Pending |
| 6 | Dashboard | ⏳ Pending |

---

## Project Structure

```
digital_twin_v2/
│
├── data/
│   ├── raw/                  # NASA C-MAPSS فایل‌های خام
│   └── processed/            # داده پردازش‌شده
│
├── notebooks/
│   ├── 01_EDA.ipynb
│   ├── 02a_anomaly.ipynb
│   ├── 02b_rul.ipynb
│   └── 03_xai.ipynb
│
├── src/
│   ├── data/                 # data pipeline
│   │   ├── loader.py
│   │   ├── preprocessor.py
│   │   └── sequences.py
│   ├── models/               # ML / DL models
│   │   ├── anomaly.py
│   │   ├── rul_ml.py
│   │   └── rul_lstm.py
│   ├── twin/                 # Digital Twin Engine
│   │   ├── state.py
│   │   ├── engine.py
│   │   └── alerts.py
│   ├── xai/                  # Explainability
│   │   └── shap_explainer.py
│   └── streaming/            # Kafka / MQTT
│       ├── producer.py
│       └── consumer.py
│
├── dashboard/
│   └── app.py                # Streamlit dashboard
│
├── models/
│   └── checkpoints/          # ذخیره مدل‌ها
│
├── results/
│   ├── figures/              # نمودارها
│   └── logs/                 # لاگ آموزش
│
├── tests/
│   └── test_pipeline.py
│
├── requirements.txt
├── config.yaml
└── README.md
```

---

## Tech Stack

| Component | Technology |
|-----------|-----------|
| Data Processing | pandas, numpy, scikit-learn |
| ML Models | XGBoost, Isolation Forest |
| DL Models | TensorFlow/Keras (LSTM, BiLSTM, TCN) |
| Uncertainty | Conformal Prediction, MC Dropout |
| XAI | SHAP |
| Streaming | Apache Kafka / MQTT (paho-mqtt) |
| Dashboard | Streamlit, Plotly |
| Experiment Tracking | MLflow |

---

## Installation

```bash
git clone https://github.com/YOUR_USERNAME/digital_twin_v2.git
cd digital_twin_v2
pip install -r requirements.txt
```

---

## Quick Start

```bash
# فاز ۱: پردازش داده
python src/data/loader.py

# فاز ۲b: آموزش مدل RUL
python src/models/rul_lstm.py

# فاز ۶: داشبورد
streamlit run dashboard/app.py
```

---

## Author

**Paniz Taravati** — Computer Engineering, University of Tabriz
`taravatipaniz@gmail.com`
