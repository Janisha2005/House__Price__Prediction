# House Price Prediction — USA Housing Dataset

A supervised regression project that estimates house prices from area-level demographic and property features. The repository contains a Jupyter notebook for exploratory analysis and model training, plus a Streamlit interface for interactive predictions.

## Problem statement

Explore whether household income, house age, room count, bedroom count, and area population can explain variation in the target house price in the USA Housing dataset.

## Dataset

- Dataset: USA Housing
- Rows: 5,000
- Target: `Price`
- Input features:
  - `Avg. Area Income`
  - `Avg. Area House Age`
  - `Avg. Area Number of Rooms`
  - `Avg. Area Number of Bedrooms`
  - `Area Population`
- `Address` is present in the source data but is not used by the app's prediction form.

The notebook expects the source CSV at `dataset/USA_Housing.csv`. The dataset is not included in the current repository snapshot; obtain the permitted source copy and place it at that path before running the notebook.

## Workflow

1. Load and inspect the dataset.
2. Explore distributions and relationships among the numerical variables.
3. Separate the five predictor variables from the `Price` target.
4. Split the data into training and test subsets.
5. Scale the feature values with `StandardScaler`.
6. Train a Linear Regression model.
7. Evaluate predictions using regression metrics and visualisations.
8. Save the fitted model and scaler for use by the Streamlit application.

## Application

The Streamlit script is `house_price_prediction_app.py`. It accepts the five model input features and passes the values through the saved scaler and regression model.

The app expects these files in the repository root:

- `model.pkl`
- `scaler.pkl`

Those artefacts are not present in the current repository snapshot. A fresh clone therefore cannot run predictions until compatible model and scaler files are generated from the notebook and saved to the expected paths.

Start the app after the required artefacts and dependencies are available:

```bash
streamlit run house_price_prediction_app.py
```

## Technology

- Python
- Pandas and NumPy
- Matplotlib and Seaborn
- Scikit-learn
- Streamlit
- Jupyter Notebook
- Pickle model serialization

## Reproduce the project

1. Clone this repository.
2. Create and activate a Python virtual environment.
3. Install the required packages: `pip install pandas numpy matplotlib seaborn scikit-learn streamlit jupyter`.
4. Place `USA_Housing.csv` in `dataset/USA_Housing.csv`.
5. Open and run `house_price_prediction.ipynb` from top to bottom.
6. Ensure the notebook exports `model.pkl` and `scaler.pkl` to the repository root, matching the app's expected filenames.
7. Run the Streamlit command shown above.

## Important limitation: currency

The source is the **USA Housing** dataset, whose price values are in the dataset's original currency (USD). The current Streamlit interface labels its output with the rupee symbol (₹). That label is not a currency conversion and is misleading. Treat model outputs as being in the dataset's original currency unless the app's display is corrected; no exchange-rate conversion is implemented.

## Model evaluation

Use the notebook's held-out test results when reporting MAE, RMSE, or R². This README does not claim a performance score because it has not been independently re-run against the current repository snapshot. Outlier handling and the train/test split should also be reviewed before interpreting the reported metrics.

## Scope and limitations

This is an educational regression project based on a public, synthetic-style USA housing dataset. It is not a real-estate valuation service. Predictions do not account for current market conditions, property-specific details, location-level dynamics, or changes in currency and purchasing power.

## Author

Janisha S · [GitHub](https://github.com/Janisha2005) · [LinkedIn](https://www.linkedin.com/in/s-janisha) · [Portfolio](https://janisha2005.github.io/Janisha-S-Portfolio/)
