# FraudShield AI
Python 3.11 recommended. Open this folder in VS Code. In its terminal:

```
python -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements.txt
python train_model.py
python -m streamlit run app.py
```
The bundled CSV files are synthetic demonstration data, not real bank records. Regenerate using `python generate_demo.py`. For real-data evaluation, download https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud and place creditcard.csv in data, then run `python train_model.py --data data/creditcard.csv`. Use matching real-data samples for batch inference. The synthetic sample is not appropriate for a real-data-trained model.

The training script uses stratified 60/20/20 splits, scaling and SMOTE on supervised training only, Isolation Forest on legitimate training rows, and validation-selected F1 thresholds. Test metrics are not production guarantees. Scores are not calibrated probabilities. Alerts are review suggestions, not proof of fraud. No live bank connection or persistent alert database. Only load trusted joblib files. Retrain locally to avoid package version mismatch.
