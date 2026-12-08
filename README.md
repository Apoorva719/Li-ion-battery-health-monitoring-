# Battery Intelligence — Streamlit Dashboard

This dashboard is built around the battery-analysis code in your uploaded Colab notebook.

## 1. What the uploaded notebook contains
The notebook has a generic Colab welcome template plus battery-analysis code in cells 22–25.
The battery code expects NASA-style `.mat` files named B0005, B0006, B0007 and B0018 in `/content/`.
Those data files were not embedded in the uploaded notebook. The dashboard therefore asks you to upload the `.mat` files.

## 2. Features
- Fleet overview and capacity degradation
- Individual battery capacity, SOH, operating-feature and cycle analysis
- Interactive prediction form for capacity, SOH, RUL and health class
- Leave-one-battery-out model comparison (Linear Regression, Random Forest, and XGBoost if installed)
- Feature importance
- Synthetic battery generation and real-vs-synthetic comparison

## 3. Install and run (Windows)
1. Install Python 3.10 or newer.
2. Extract this ZIP.
3. Open Command Prompt or PowerShell in the extracted folder.
4. Create and activate a virtual environment (recommended):

   ```powershell
   py -m venv .venv
   .venv\Scripts\activate
   ```

5. Install dependencies:

   ```powershell
   pip install -r requirements.txt
   ```

6. Start the dashboard:

   ```powershell
   streamlit run app.py
   ```

7. Your browser should open the local dashboard. Upload the four `.mat` files in the sidebar.

## 4. Data source
Use the same NASA battery `.mat` files that your Colab notebook expects. Upload them directly in the dashboard.
Do not upload unrelated CSVs in place of the `.mat` files.

## 5. Important modelling notes
- The notebook defines SOH as capacity divided by the first recorded capacity for that battery, multiplied by 100.
- The notebook defines EOL at capacity <= 1.4 Ah; its health bins are End-of-life <= 1.4 Ah, Degraded from 1.4 to 1.7 Ah, and Healthy above 1.7 Ah.
- RUL is computed from the first observed cycle at or below 1.4 Ah. If a battery never reaches that threshold in the observed file, the notebook uses its final observed cycle as the EOL cycle. This is a retrospective dataset label and may understate true remaining life.
- The Prediction Lab is a research/demo estimator trained on all uploaded records. Its displayed estimates are not validated for real battery safety or operational control.
- Model performance uses leave-one-battery-out testing, matching the approach in the notebook. Results depend on which batteries are uploaded.
- Synthetic records are generated from simple fitted feature-capacity relationships and should be treated as simulated data, not measured battery behaviour.
