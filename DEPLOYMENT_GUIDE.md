# AQI Prediction App — Step-by-step deployment guide

## What is included?

- `app.py` — Streamlit website and model prediction code.
- `city_day.csv` — your AQI dataset.
- `requirements.txt` — Python packages needed by the website.
- `README.md` — project overview.
- `.gitignore` — excludes temporary Python files.

Your original Google Colab notebook is not modified.

## A. Run the app on your Windows laptop

1. Extract `AQI-Prediction-Deployment.zip` to a folder you can find easily, such as Desktop.
2. Install Python from https://www.python.org/downloads/ if it is not already installed.
   - During installation, select **Add Python to PATH**.
3. Open the extracted `AQI-Prediction-Deployment` folder in File Explorer.
4. Click the folder address bar, type `cmd`, and press Enter.
5. In the Command Prompt window, check Python:
   `python --version`
6. Install the required packages:
   `python -m pip install -r requirements.txt`
7. Start the website:
   `python -m streamlit run app.py`
8. A browser should open at `http://localhost:8501`.
9. Change the pollutant values if desired and click **Predict AQI**.

If `python` is not recognized, try `py` instead:
- `py -m pip install -r requirements.txt`
- `py -m streamlit run app.py`

To stop the local website, return to Command Prompt and press Ctrl+C.

## B. Upload the project to GitHub

1. Sign in at https://github.com/.
2. Click the **+** icon near the top-right and choose **New repository**.
3. Repository name: `AQI-Prediction-ML-Project`
4. Description: `Air Quality Index Prediction using Machine Learning`
5. Choose **Public** (needed for the simplest public Streamlit deployment).
6. Click **Create repository**.
7. On the new repository page, choose **Add file → Upload files**.
8. Extract the ZIP first. Upload these files from the extracted folder:
   - `app.py`
   - `city_day.csv`
   - `requirements.txt`
   - `README.md`
   - `.gitignore` (optional but recommended)
9. Click **Commit changes**.

Do not upload the ZIP itself in place of the individual files. Streamlit needs to see `app.py` and `requirements.txt` in the repository.

## C. Deploy on Streamlit Community Cloud

1. Open https://share.streamlit.io/.
2. Sign in using the GitHub account that owns the repository.
3. Choose **Create app** / **Deploy an app**.
4. Select repository `AQI-Prediction-ML-Project`.
5. Select branch `main`.
6. Main file path: `app.py`.
7. Click **Deploy**.
8. Wait while Streamlit installs packages and starts the app.
9. When deployment completes, copy the public app URL and test it.

If the app fails to start, open **Manage app → Logs** in Streamlit and inspect the error. Common causes are a missing file or a filename that does not exactly match `city_day.csv`.

## D. Important project notes

- The app trains the Linear Regression and Decision Tree models from the included dataset when it starts. It uses the pollutant features and model settings from the notebook.
- It predicts from values manually entered by the visitor; it does not fetch live AQI measurements.
- The displayed outputs are educational model estimates, not official AQI readings.
- The evaluation metrics use the notebook's random 80/20 test split. Performance on future dates or unseen cities may differ.
- The first startup can take a little time because the models are trained when the app loads.
