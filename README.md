# Next-month credit default study

A small academic prototype that estimates whether a credit-card customer defaults in the following month. It uses the public UCI Default of Credit Card Clients dataset (30,000 cardholders in Taiwan, 2005), stores the study in SQLite, and presents it in a Streamlit dashboard.

This is not a lending system. Do not use it to approve or refuse credit, and do not type a real person's details into the score form.

## What it does

- Cleans the public file: renames the mislabelled `PAY_0` column to the most recent month, and recodes undocumented education and marriage codes.
- Builds repayment features (late months, utilisation, payment-to-bill ratios, bill and payment trends).
- Compares a majority-class baseline, logistic regression, a decision tree, and a random forest.
- Calibrates the chosen model on a validation split and sets a threshold that treats a missed default as five times as costly as a false alarm, while keeping validation default recall at or above 60%.
- Checks the held-out test set once. The score does not use sex, education, marital status, or age. A side-by-side run reports the AUC if those fields are added.
- Shows portfolio patterns, customer history, a fictional scoring form, model metrics, subgroup tables, and the data dictionary.

The published target in the project brief is a test ROC-AUC of at least 0.75. The overview page states the figure this build actually reached.

## Run it

Python 3.12 is enough.

```bash
python -m venv .venv #Create virtual environment
.\.venv\Scripts\Activate.ps1 #Activate Virtual Environment

pip install -r requirements.txt
python -m src.pipeline            # clean, train, calibrate, build credit.db (~20 s)
python -m src.extra_evaluation    # bootstrap, McNemar, permutation (~80 s)
streamlit run app.py              # open the dashboard (port 8765)
pytest                            # run the 53 tests
```

The pipeline reads `data/raw/default_of_credit_card_clients.xls` (already included; it is also downloaded from UCI if missing), writes `data/credit.db`, and writes `data/model.joblib`. Training usually finishes in under a minute.

A built database and model are already in `data/`, so you can start the dashboard without training. Run the pipeline only when you want to rebuild them.

Open the app at [http://127.0.0.1:8765](http://127.0.0.1:8765).

Re-running `python -m src.pipeline` rebuilds the database and deletes fictional cases saved from the form.

## Tests

```bash
pytest
```

## Scope

The brief also mentions repeated cross-validation, SMOTE, gradient boosting, SHAP, a long scripted test pass, and a dissertation. Those are left out so the working piece stays small: one 60/20/20 stratified split, five-fold cross-validation on the fit set, class weights, and the four models above.

Dataset: Yeh, I.-C. (2016). *Default of credit card clients*. UCI Machine Learning Repository. https://doi.org/10.24432/C55S3H
