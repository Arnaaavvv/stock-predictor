# 📈 Stock Price Predictor

A deep learning-powered web app built with **Streamlit** that predicts stock closing prices using an LSTM trained on historical price data. Trained on **Apple Stocks**

---
![Streamlit App](https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white)

## 📸 Preview

> A moving-average chart and a predicted-vs-actual price chart on a held-out test period.

| Section | What you see |
|---|---|
| Summary Stats | `describe()` of the Close price series |
| Trend Chart | Close price with 100-day and 200-day moving averages overlaid |
| Prediction Chart | Predicted vs. actual Close price on the last 30% of the timeline (test set) |

---

### Model Details

| Property | Value |
|---|---|
| Algorithm | Stacked LSTM (4 layers) |
| Architecture | LSTM(50) → Dropout(0.2) → LSTM(60) → Dropout(0.3) → LSTM(80) → Dropout(0.4) → LSTM(120) → Dropout(0.5) → Dense(1) |
| Input | 100-day rolling window of scaled Close price |
| Output | Predicted next-day Close price (single value, inverse-scaled) |
| Params | ~178,761 |
| Loss / Optimizer | MSE / Adam |
| Trained on | AAPL Close price only, 2010–2025 |

---

## 🗂️ Project Structure

```
stock-predictor/
├── main.py                           
├── LSTM_model.ipynb          
├── requirements.txt          
└── README.md                 
```

---

## ⚙️ Setup & Installation

### 1. Clone the repository
```bash
git clone https://github.com/Arnaaavvv/stock-predictor.git
cd stock-predictor
```

### 2. Create a virtual environment (recommended)
```bash
python -m venv venv

# Windows
venv\Scripts\activate

# macOS / Linux
source venv/bin/activate
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Run the app
```bash
streamlit run main.py
```

---

## 🖥️ Features

- **Moving average overlay** : 100-day and 200-day MA plotted against Close price to visualize trend
- **Instant prediction** : Pretrained LSTM runs on button-free page load and returns a predicted-vs-actual chart

---

## 🔧 Retraining the Model

If you want to retrain on updated data or a different ticker:

1. Open `LSTM_model.ipynb`
2. Update the `start` / `end` dates in the `yf.download()` call
3. Run all cells 
4. Save the new weights and replace `keras_model.keras` in the project root:
```python
model.save('keras_model.keras')
```

---

## 📁 Data

Data is not stored locally — it's pulled live at runtime via `yfinance`:

| Field | Description |
|---|---|
| `Date` | Trading day |
| `Open` / `High` / `Low` / `Close` | Daily price points (only `Close` is used by the model) |
| `Volume` | Daily traded volume  |

Date range used for training/testing: **2010-01-01 to 2025-12-31**.

---

Check the live app here : [`link`](https://stock-predictor07.streamlit.app/)

## 🌐 Data Source & Credits

Price data is sourced live from **Yahoo Finance** via the [`yfinance`](https://github.com/ranaroussi/yfinance) Python package. No proprietary or licensed dataset is bundled with this repo.