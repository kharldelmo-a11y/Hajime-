# Smart Electric Vehicle Failure Prediction Using Machine Learning

This educational prototype estimates the EVIoT dataset's **overall EV failure
label** from battery, motor, drivetrain, braking, tire, suspension,
environmental, and vehicle-use readings. It also provides a separate
**battery-only estimate** from a synthetic dataset with a `battery_failure`
label, and a **Motor DTC-pattern estimate** from four user-provided vehicle
profiles. The Motor model classifies DTC-associated Motor patterns recorded at
the same timestamp; it does not forecast future failures or establish a
diagnosis. Drivetrain, braking, tire, and suspension failures are not
predicted. Environment and vehicle-use readings are inputs only, not a
separate predicted risk.

## Features

- Data inspection and numeric missing-value imputation
- Chronological train, validation, and test splits
- Comparison of Logistic Regression, Decision Tree, and Random Forest
- Accuracy, precision, recall, F1, ROC-AUC, and confusion matrices
- Streamlit interface for individual and batch predictions
- Separate battery-only estimate based on battery-specific labeled data
- Separate Motor DTC estimate and profile-CSV batch predictions
- Explicit warnings for the dataset's near-chance holdout results

## Important limitations

The application uses the [EVIoT-PredictiveMaint dataset](https://www.kaggle.com/datasets/datasetengineer/eviot-predictivemaint-dataset).
Its Kaggle page describes it as real-world data, but its collection provenance
has not been independently verified. The CSV has no vehicle identifier, and
the current chronological test evaluation is near chance-level. Its prediction
probability is not calibrated; do not use the output for vehicle maintenance
or safety decisions. The EVIoT dataset has one general failure label, not
separate motor, drivetrain, braking, tire, or suspension failure labels. The
battery-only model uses a separate synthetic dataset; its evaluation does not
establish real-world battery diagnostic performance.

In the current run, the selected Logistic Regression model had test ROC-AUC
0.493, precision 0.097, recall 0.505, and F1 0.163. The Random Forest had
accuracy 0.884 but failure recall 0.021, illustrating why accuracy alone is
misleading for this imbalanced dataset. The Motor model's chronological
holdout metrics were all 1.000 on the four supplied profiles. This is not
external validation: the label mapping and data provenance have not been
independently verified, and no independent-vehicle test set was available.
See `outputs/motor_model_metadata.json` for split details and per-profile
metrics.

The battery-only model's vehicle-held-out test ROC-AUC was 0.960, with precision
0.510 and recall 0.868. Those metrics measure performance on synthetic data
only, not on real vehicles; about 49% of positive flags did not match a battery
failure label in that synthetic test set. A battery alert is not a confirmed
fault.

See [data/README.md](data/README.md) for attribution and license requirements.
The EVIoT dataset is licensed CC BY-NC-SA 4.0 (non-commercial use, attribution,
and share-alike requirements). The separate battery dataset is licensed CC
BY-SA 4.0.

## Training data

The public repository does not include the large dataset CSVs. To train or
retrain the active model, download the EVIoT-PredictiveMaint dataset from the
Kaggle link above and save it as
`data/EV_Predictive_Maintenance_Dataset_15min.csv`. The existing saved model is
included, so the app can run without downloading the training dataset. See
`data/README.md` for dataset details and license terms.

To retrain the battery-only model, download the battery dataset from the source
listed in `data/README.md`, save the cleaned file as
`data/ev_battery_failure_dataset_cleaned.csv`, then run:

```powershell
python train_battery_model.py
```

The trained battery model and its metadata are included with the app; the
dataset CSV itself is excluded from the public repository.

To retrain the Motor DTC model, place `daily_user.csv`, `moderate_user.csv`,
`rare_user.csv`, and `heavy_user.csv` in the project root, then run:

```powershell
python train_motor_model.py
```

These user-provided profile files are excluded from the public repository.
Check their provenance and redistribution terms before sharing them. The
training script uses P0MR/P0MT as Motor DTC labels, DTC exactly 0 as normal,
and excludes other DTC values. Its target is recorded at the same timestamp,
not a future-failure horizon.

To build current fault identification for more components, use
`data/component_failure_labels_template.csv` to collect timestamped sensor
readings and verified status for battery, motor, drivetrain, braking, tire,
and suspension. Set a component label to `1` only when it is confirmed faulty
at that timestamp, to `0` only when it has been checked and confirmed healthy,
and leave it blank when its status is unknown. Several component labels may be
`1` at once. `Observed_Diagnostic_Codes`, `label_source`, and `label_reference`
record evidence and must not be used as sensor predictors. Environment and
vehicle-use readings remain inputs, not separate failure outputs.

The available data does not provide verified current-fault labels for all six
components in a compatible EV dataset. The existing Motor profile files
support only the limited same-timestamp DTC classifier described above; they
do not enable separate drivetrain, braking, tire, or suspension predictions.

## Setup

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app.py
```

Open the URL printed by Streamlit, usually `http://localhost:8501`.

After downloading the active training dataset, run `python train_models.py`
before launching the app if you want to retrain the model.

To open the Jupyter notebook:

```powershell
python -m notebook EV_Failure_Prediction.ipynb
```

The notebook is a **legacy battery-only analysis** using the older synthetic
dataset. It saves outputs under `models/legacy_battery/` and
`outputs/legacy_battery/`; use `train_models.py` for the overall model and
`train_battery_model.py` for the battery-only model. The dataset CSV is not
included in the public repository and must be downloaded separately to retrain
the battery model or run the notebook.

## Local demo login

The app uses a local username/password login for classroom demonstrations; it
does not use Google OAuth. This login is intended only for local use and should
not be treated as protection for a publicly deployed app.

1. Copy the example secrets file:

   ```powershell
   Copy-Item .streamlit\secrets.toml.example .streamlit\secrets.toml
   ```

2. Generate a bcrypt password hash. Enter a password when prompted and copy the
   resulting hash:

   ```powershell
   python -c "import getpass, streamlit_authenticator as auth; print(auth.Hasher.hash(getpass.getpass('Choose a password: ')))"
   ```

3. Generate a random cookie key:

   ```powershell
   python -c "import secrets; print(secrets.token_urlsafe(32))"
   ```

4. Open `.streamlit\secrets.toml`, replace `REPLACE_WITH_BCRYPT_HASH` and
   `REPLACE_WITH_RANDOM_COOKIE_KEY`, and change the demo username if desired.
   Keep this file private; `.gitignore` excludes it.

## Project structure

- `sample_cleaned.csv`: one-row batch-upload example
- `data/README.md`: dataset attribution, license, and limitations
- `data/data_dictionary.csv` and `data/feature_descriptions.md`: legacy dataset documentation
- `data/data_dictionary_cleaned.csv`: basic-cleanup copy of the data dictionary
- `static/Premiun_HEHE_Login_Background.mp4`: compressed login-screen background video
- `train_models.py`: preprocessing, training, chronological evaluation, and charts
- `train_battery_model.py`: training and vehicle-held-out evaluation for the battery model
- `battery_prediction.py`: maps application battery readings to battery-model inputs
- `train_motor_model.py`: training and chronological evaluation for the Motor DTC model
- `motor_prediction.py`: Motor profile mapping, DTC labels, and model feature schema
- `app.py`: Streamlit individual and batch prediction interface
- `EV_Failure_Prediction.ipynb`: legacy battery-only exploration notebook
- `models/`: saved model and feature metadata
- `outputs/`: current metrics and charts
- `PRESENTATION_GUIDE.md`: presentation outline and Q&A preparation
