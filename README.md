# 🏡 House Price Prediction

A machine learning project designed to predict house prices using regression techniques. This repository includes a Jupyter Notebook for data exploration and model training, as well as a Streamlit application for interactive predictions.

## 📁 Project Structure

- ├── house_price_prediction.ipynb # Data analysis and model training
- ├── house_price_prediction_app.py # Streamlit web application
- ├── model.pkl # Serialized trained model

## 🚀 Features

- **Data Analysis**: Exploratory data analysis to understand the dataset.
- **Model Training**: Implementation of regression models to predict house prices.
- **Interactive App**: A user-friendly Streamlit application for real-time predictions.

## 📊 Model Training

The house_price_prediction.ipynb notebook includes:
- Data preprocessing steps.
- Feature engineering.
- Model training using regression algorithms.
- Evaluation metrics to assess model performance.
- Saving the trained model using pickle.

## Dependencies

Install the project packages with `python -m pip install -r requirements.txt`.

## Reproducibility note
The current repository snapshot does not contain the expected `dataset/USA_Housing.csv`, `model.pkl`, or `scaler.pkl`. Run the notebook with the source CSV to generate both artifacts before starting the app. The app reports a clear setup error when artifacts are absent. Outlier filtering currently occurs before the train/test split and should be revisited to avoid preprocessing leakage.

## Author
Janisha S · [GitHub](https://github.com/Janisha2005) · [LinkedIn](https://www.linkedin.com/in/s-janisha) · [Portfolio](https://janisha2005.github.io/Janisha-S-Portfolio/)
