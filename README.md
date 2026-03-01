# Behavioural Escalation Intelligence System (BEIS)

A Multi-Platform Behavioural Analytics & Escalation Prediction Framework for Conflict Discourse.

This project ingests multi-platform social media data (YouTube, X, Instagram, Reddit) related to the Israel-Iran conflict, extracts advanced behavioural signals using Neural Networks, and models digital cascade behavior to predict an aggregated War Behavioural Escalation Index (WBEI).

---

## 🏗️ Technical Architecture & Pipeline

The ecosystem is segmented into three primary analytical modules (`src/`) alongside a user-interface wrapper (`app.py`).

### 1. Data Preprocessing (`src/data_preprocessing.py`)
Transforms raw textual inputs and erratic engagement statistics into a standardized chronological sequence. 
*   **Text Cleansing**: Uses Regular Expressions to strip URLs and excessive whitespace.
*   **Emoji Normalization**: Employs the `emoji` library to translate raw emojis into semantic text representations.
*   **MinMaxScaler (scikit-learn)**: Restricts the unbounded integers from platform engagements into a clean normalized space of `[0, 1]`.

### 2. Signal Engineering (`src/signal_engineering.py`)
The central NLP engine quantifying psychological behavior.
*   **HuggingFace Pipeline (`distilroberta-base`)**: Evaluates comment blocks to extract floating-point probability distributions for **Fear**, **Anger**, and Joy.
*   **SentenceTransformers (`all-MiniLM-L6-v2`)**: Generates 384-dimensional dense semantic vectors for topic modeling.
*   **HDBSCAN Clustering**: Takes the semantic vectors and groups them automatically to identify distinct polarization echo-chambers (e.g. "Proactive Escalation" or "Fear/Defensive Posturing").
*   **Lexical Engines**: Rule-based matching scripts parsing out Misinformation indicators and Loss-Framing triggers.

### 3. Predictive Modelling (`src/modeling.py`)
Aggregates atomic signals into the proprietary global index (WBEI) and builds 5-day predictive forecasts.
*   **War Behavioural Escalation Index (WBEI)**: Bounded 0-100 metric weighing Fear Surge, Anger Acceleration, Polarization Growth, Misinformation, and Cascade Velocity.
*   **XGBoost Classifiers**: 
    1. A binary classifier forecasting the general probability of Crisis Escalation in 5 days.
    2. A Multi-Class Softmax framework interpolating the specific future behavioural state (e.g. `Tension Accumulation`).
*   **LabelEncoder**: Maps textual states to machine readable integer targets to compute cross-entropy loss.

### 4. Interactive Dashboard (`app.py`)
A fast, dynamic front-end reporting interface.
*   **Streamlit**: Boots local Python visualization servers natively caching the XGBoost models in memory for 0-latency inference.
*   **Plotly**: Renders vector-sharp interactable Gauges (WBEI tracking) and Distribution Pie Charts.
*   **SHAP (Explainable AI)**: Employs `TreeExplainer` game theory upon XGBoost to explicitly reveal the underlying fractional feature percentages driving an escalation warning.

---

## 🚀 Installation & Execution

### 1. Environment Setup

Ensure you possess a valid `python 3.9` installation. Build a clean virtual environment and install the heavily pinned ML libraries:

```bash
python3.9 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### 2. Pipeline Execution (Sequential)

If you are feeding a fresh dataset iteration named `advanced_realistic_social_war_dataset.xlsx` into the root folder, execute the data flow natively:

```bash
# 1. Cleanse text and normalize engagement stats
python src/data_preprocessing.py

# 2. Extract emotional signals (Fear, Anger, Polarization) -- Requires high memory
python src/signal_engineering.py

# 3. Compute WBEI indices and train XGBoost forecasters
python src/modeling.py
```

### 3. Running the Visualization Dashboard

Boot the Streamlit GUI locally to view the analytical output:

```bash
streamlit run app.py
```

You can view the interface actively parsing the `models/` endpoints at **http://localhost:8501/**
