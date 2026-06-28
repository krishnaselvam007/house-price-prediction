# Chennai House Price Prediction

A cleaned and modular Python project based on the original notebook.

## Project structure

```text
house-price-prediction/
├── data/
├── notebooks/
├── src/
│   ├── data_preprocessing.py
│   ├── train.py
│   ├── predict.py
│   └── utils.py
├── models/
├── README.md
├── requirements.txt
└── main.py
```

## What it does

- Loads the Chennai house price dataset from the original CSV URL or a local CSV file
- Cleans and preprocesses the raw data
- Trains a regression model and saves it to `models/`
- Predicts a sale price from a raw JSON sample

## Installation

```bash
pip install -r requirements.txt
```

## Train a model

```bash
python main.py train
```

You can also train from a local CSV:

```bash
python main.py train --data-source data/chennai-hpp-proj-1.csv
```

## Predict

Create a JSON file with the raw house fields, then run:

```bash
python main.py predict --input-file data/sample_house.json
```

Example JSON payload:

```json
{
  "AREA": "Karapakkam",
  "INT_SQFT": 1000,
  "DATE_SALE": "01-01-2020",
  "DATE_BUILD": "01-01-2010",
  "DIST_MAINROAD": 100,
  "N_BEDROOM": 2,
  "N_BATHROOM": 2,
  "N_ROOM": 4,
  "SALE_COND": "Normal",
  "PARK_FACIL": "Yes",
  "BUILDTYPE": "Commercial",
  "UTILITY_AVAIL": "AllPub",
  "STREET": "Paved",
  "MZZONE": "RL",
  "QS_ROOMS": 4,
  "QS_BATHROOM": 4,
  "QS_BEDROOM": 4,
  "QS_OVERALL": 4
}
```

## Notes

- The original notebook is still available in the project root.
- The notebook-focused exploratory libraries such as `plotly` and `xgboost` are not required for the production-ready pipeline.

