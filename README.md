# Task 2: Unemployment Analysis with Python

Internship project analyzing **unemployment rate data** for Indian states, with focus on **COVID-19 impact**, **seasonal patterns**, and **policy-oriented insights**.

**Dataset:** [Unemployment in India (Kaggle)](https://www.kaggle.com/datasets/gokulrajkmv/unemployment-in-india)

## Project structure

```
Unemployment_CODEALPHA/
├── data/                          # CSV files (see download below)
├── notebooks/
│   └── unemployment_analysis.ipynb   # Main analysis
├── outputs/                       # Saved charts from the notebook
├── requirements.txt
└── README.md
```

## Setup

```bash
cd Unemployment_CODEALPHA
python3 -m venv venv
source venv/bin/activate   # Windows: venv\Scripts\activate
pip install -r requirements.txt
jupyter notebook notebooks/unemployment_analysis.ipynb
```

## Dataset files

This repo includes sample CSVs aligned with the Kaggle dataset. To use the official files:

1. Download from [Kaggle](https://www.kaggle.com/datasets/gokulrajkmv/unemployment-in-india) (requires a free account).
2. Place these files in `data/`:
   - `Unemployment in India.csv` → rename or copy as `Unemployment_in_India.csv`
   - `Unemployment_Rate_upto_11_2020.csv`

| File | Description |
|------|-------------|
| `Unemployment_in_India.csv` | State × Rural/Urban × monthly rates (2019–2020) |
| `Unemployment_Rate_upto_11_2020.csv` | State-level monthly rates with geographic zone & coordinates |

## What the analysis covers

- Data cleaning (dates, column names, missing values)
- Exploratory statistics and visualizations
- **COVID-19 / lockdown** impact (Apr–May 2020 vs pre-pandemic baseline)
- **Seasonal** monthly trends
- State and rural–urban comparisons
- Summary **insights for economic and social policy**

## Author

Add your name and internship details here before submission.
