# AQI Prediction using Machine Learning

A Streamlit web application that estimates the Air Quality Index (AQI) and predicts its AQI category from pollutant measurements.

## Models
- **Linear Regression** predicts the numerical AQI value.
- **Decision Tree Classifier** predicts the AQI_Bucket category.

The app uses the same core model settings, pollutant features, median imputation, and random 80/20 train-test split as the accompanying academic notebook.

## Dataset
Place `city_day.csv` in the same folder as `app.py`. The dataset should contain:
- Pollutant columns: PM2.5, PM10, NO, NO2, NOx, NH3, CO, SO2, O3, Benzene, Toluene, Xylene
- Target columns: AQI and AQI_Bucket

## Run locally

1. Install Python.
2. Open a terminal in this folder.
3. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

4. Start the app:

   ```bash
   streamlit run app.py
   ```

## Deploy on Streamlit Community Cloud

1. Upload `app.py`, `city_day.csv`, `requirements.txt`, and `README.md` to a GitHub repository.
2. Sign in at https://share.streamlit.io/ using GitHub.
3. Create an app, select your repository and the `main` branch.
4. Set the main file path to `app.py`.
5. Deploy.

## Important note
This is an educational ML prediction tool. It does not fetch live pollutant measurements and its outputs are model estimates, not official AQI readings. Model performance on unseen cities or future dates may differ from the displayed holdout metrics.
