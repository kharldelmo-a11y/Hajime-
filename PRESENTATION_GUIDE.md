# Presentation and Q&A Guide

## Suggested presentation (7–9 minutes)

1. **Title and team** — Smart Electric Vehicle Failure Prediction Using Machine Learning.
2. **Problem** — Unexpected EV failures can cause downtime and repair costs. This
   prototype demonstrates how sensor readings might support earlier inspection.
3. **Dataset** — The EVIoT-PredictiveMaint Kaggle CSV has 175,393 timestamped rows
   and 30 columns, including battery, motor, drivetrain, braking, tire,
   suspension, environment, and vehicle-use measurements. The target is
   `Failure_Probability` (0 = no failure, 1 = failure).
   Cite the dataset and its CC BY-NC-SA 4.0 license. Kaggle describes it as
   real-world data, but its collection provenance has not been independently
   verified. The app also uses a separate synthetic battery dataset with a
   `battery_failure` label; cite its CC BY-SA 4.0 license.
4. **Preparation and method** — Sort by timestamp; exclude `Timestamp`,
   `RUL`, `TTF`, `Maintenance_Type`, `Component_Health_Score`, and the target
   from model inputs; compare Logistic Regression, Decision Tree, and Random
   Forest. Use the first 70% of records for training, the next 15% for model
   selection, and the final 15% as a chronological test set. The separate
   battery model uses state of charge, state of health, average cell
   temperature, and cycle count, with vehicle-held-out evaluation. A separate
   Motor model uses four user-provided profiles and a chronological split by
   timestamp; other DTC codes are excluded.
5. **Evaluation** — Report the test metrics honestly. The current run selected
   Logistic Regression by validation F1, but its test ROC-AUC was **0.493**,
   with **0.097 precision**, **0.505 recall**, and **0.163 F1**. All three
   models had ROC-AUC near 0.50, so they did not demonstrate useful separation
   between failure and no-failure records. Random Forest accuracy was 0.884,
   but its failure recall was only 0.021; the high accuracy is misleading because
   about 90% of records are labeled no-failure. The battery-only model had
   **0.960 ROC-AUC**, **0.510 precision**, and **0.868 recall** on its synthetic
   vehicle-held-out test set; about 49% of positive flags did not match its
   battery labels. The Motor model's chronological profile holdout had ROC-AUC,
   precision, recall, and F1 of **1.000**. This perfect result applies only to
   the supplied files; it is not external validation because the DTC mapping,
   data provenance, and vehicle-level independence are unverified.
6. **Prototype demonstration** — Show the overall estimate and the separate
   battery-only estimate. In the Motor prediction tab, explain that P0MR/P0MT
   are treated as Motor DTC labels and DTC exactly 0 as normal, based on the
   user-provided mapping. This is a same-timestamp DTC-pattern classification,
   not a future-failure prediction or a diagnosis. Drivetrain, braking, tire,
   and suspension failures remain unsupported. Environment and vehicle-use
   readings are inputs only, not a separate risk output.
7. **Limitations and next steps** — The overall model's performance is near
   chance. The battery model's stronger scores come from synthetic data and are
   not evidence of real-world accuracy. Obtain documented, representative
   vehicle telemetry with verified component labels, then validate across
   vehicles and time before making operational claims.

## Demonstration checklist

- Run `python train_models.py` to retrain the overall model and
  `python train_battery_model.py` to retrain the battery-only model.
- Run `python train_motor_model.py` to retrain the Motor DTC model when all
  four profile CSVs are available.
- Run `streamlit run app.py` and sign in with the locally configured demo account.
- Enter values from the observed ranges and show the overall and battery
  estimates; use the Motor prediction tab for the separate Motor DTC estimate.
- Explain the near-chance warning and synthetic battery data before interpreting
  any output.
- The overall/battery batch tab expects all 24 EVIoT model inputs. The separate
  Motor tab accepts the profile CSV schema and ignores any uploaded DTC column.
- Explain that the Motor test metrics apply only to the supplied profiles and
  do not mean the model can forecast future failure.
- Show `outputs/metrics.json` and the confusion matrices.

## Sample Q&A

**What does the app predict?**  
It predicts the EVIoT dataset's overall `Failure_Probability` label and also
provides a separate battery-only estimate for the `battery_failure` label.
The Motor tab classifies same-timestamp Motor DTC patterns using the
user-provided P0MR/P0MT mapping. It does not predict future Motor failures.
Drivetrain, braking, tire, and suspension failures are not predicted.
Environment and vehicle-use readings are inputs only.

**Why use three models?**  
Logistic Regression is a baseline; Decision Tree and Random Forest can represent
nonlinear patterns. They are compared using the same chronological data periods.

**Why is Random Forest accuracy high when its performance is poor?**  
About 90% of rows are labeled no-failure. A model can therefore have high
accuracy while missing nearly all failures. Its current test failure recall is
0.021, so accuracy alone would be misleading.

**Can these predictions be used to service real vehicles?**  
No. The selected model's time-based holdout ROC-AUC is 0.493, near chance.
The source is a classroom prototype dataset, its collection provenance has not
been independently verified, and its probabilities are not calibrated. Safety
concerns require inspection by a qualified technician. The Motor profile
holdout scores are perfect on those files, but no independent-vehicle
validation has been done.

**Does the Motor tab forecast a future breakdown?**  
No. Its target is whether the same-timestamp row carries a DTC classified as
Motor-related under the user-provided mapping. The mapping and profile
provenance have not been independently verified, so it is only a prototype
classification and must not guide maintenance or safety decisions.

**What are the dataset terms?**  
The Kaggle page lists CC BY-NC-SA 4.0. Attribute the source, use it only
non-commercially, and share adaptations under the same license. The separate
user-provided Motor profile files have no independently verified source or
redistribution terms; check before sharing them.
