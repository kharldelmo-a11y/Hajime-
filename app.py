import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st
import streamlit_authenticator as stauth

from battery_prediction import (
    BATTERY_MODEL_FEATURES,
    prepare_battery_features,
)
from motor_prediction import (
    MOTOR_INPUT_GROUPS,
    MOTOR_MODEL_FEATURES,
    MOTOR_PROFILE_INPUTS,
    prepare_motor_features,
    prepare_motor_profile_features,
)


@st.cache_resource
def load_model():
    return joblib.load("models/ev_failure_model.joblib")


@st.cache_resource
def load_feature_columns():
    return joblib.load("models/feature_columns.joblib")


@st.cache_resource
def load_input_ranges():
    return joblib.load("models/input_ranges.joblib")


@st.cache_data
def load_model_metadata():
    with open("outputs/model_metadata.json", encoding="utf-8") as file:
        return json.load(file)


@st.cache_resource
def load_battery_model():
    return joblib.load("models/battery_failure_model.joblib")


@st.cache_resource
def load_battery_feature_columns():
    return joblib.load("models/battery_feature_columns.joblib")


@st.cache_data
def load_battery_model_metadata():
    with open("outputs/battery_model_metadata.json", encoding="utf-8") as file:
        return json.load(file)


@st.cache_resource
def load_motor_model():
    return joblib.load("models/motor_failure_model.joblib")


@st.cache_resource
def load_motor_feature_columns():
    return joblib.load("models/motor_feature_columns.joblib")


@st.cache_resource
def load_motor_input_ranges():
    return joblib.load("models/motor_input_ranges.joblib")


@st.cache_data
def load_motor_model_metadata():
    with open("outputs/motor_model_metadata.json", encoding="utf-8") as file:
        return json.load(file)


INPUT_GROUPS = (
    ("Battery system", (
        ("SoC", "State of charge (%)", 100.0),
        ("SoH", "State of health (%)", 100.0),
        ("Battery_Voltage", "Battery voltage (dataset units)", 1.0),
        ("Battery_Current", "Battery current (dataset units)", 1.0),
        ("Battery_Temperature", "Battery temperature (dataset units)", 1.0),
        ("Charge_Cycles", "Charge cycles (dataset scale)", 1.0),
    )),
    ("Motor and drivetrain", (
        ("Motor_Temperature", "Motor temperature (dataset units)", 1.0),
        ("Motor_Vibration", "Motor vibration (dataset units)", 1.0),
        ("Motor_Torque", "Motor torque (dataset units)", 1.0),
        ("Motor_RPM", "Motor speed (RPM)", 1.0),
        ("Power_Consumption", "Power consumption (dataset units)", 1.0),
    )),
    ("Braking system", (
        ("Brake_Pad_Wear", "Brake pad wear (dataset scale)", 1.0),
        ("Brake_Pressure", "Brake pressure (dataset units)", 1.0),
        ("Reg_Brake_Efficiency", "Regenerative braking efficiency (%)", 100.0),
    )),
    ("Tires and suspension", (
        ("Tire_Pressure", "Tire pressure (source unit unspecified)", 1.0),
        ("Tire_Temperature", "Tire temperature (dataset units)", 1.0),
        ("Suspension_Load", "Suspension load (dataset units)", 1.0),
    )),
    ("Environment and vehicle use", (
        ("Ambient_Temperature", "Ambient temperature (dataset units)", 1.0),
        ("Ambient_Humidity", "Ambient humidity (%)", 1.0),
        ("Load_Weight", "Load weight (dataset units)", 1.0),
        ("Driving_Speed", "Driving speed (dataset units)", 1.0),
        ("Distance_Traveled", "Distance traveled (dataset units)", 1.0),
        ("Idle_Time", "Idle time (dataset units)", 1.0),
        ("Route_Roughness", "Route roughness (dataset scale)", 1.0),
    )),
)


def render_feature_input(
    feature,
    label,
    display_scale,
    input_ranges,
    key_prefix="",
):
    bounds = input_ranges[feature]
    minimum = bounds["minimum"] * display_scale
    maximum = bounds["maximum"] * display_scale
    value = bounds["median"] * display_scale
    step = 1.0 if display_scale != 1.0 else max((maximum - minimum) / 100, 0.01)
    entered_value = st.number_input(
        label,
        min_value=minimum,
        max_value=maximum,
        value=value,
        step=step,
        format="%.2f",
        key=f"{key_prefix}{feature}",
        help=(
            "The allowed range is based on values in the model's training data. "
            "Source units are not specified where noted."
        ),
    )
    return entered_value / display_scale


def get_failure_probability(model, features):
    classes = list(model.classes_)
    if 1 not in classes:
        raise ValueError("The loaded model does not contain the failure class.")
    return float(model.predict_proba(features)[0, classes.index(1)])


def render_login_background():
    video_path = Path("static/Premiun_HEHE_Login_Background.mp4")
    if not video_path.is_file():
        st.warning("Login background video is missing from the static folder.")
        return

    st.html(
        """
        <style>
        html,
        body,
        .stApp {
            background: transparent !important;
        }

        #login-background-video {
            position: fixed;
            inset: 0;
            width: 100vw;
            height: 100vh;
            object-fit: cover;
            filter: brightness(0.38) saturate(0.8);
            z-index: -1;
            pointer-events: none;
        }

        @media (prefers-reduced-motion: reduce) {
            #login-background-video {
                display: none;
            }
        }
        </style>
        <video
            id="login-background-video"
            autoplay
            muted
            loop
            playsinline
            preload="metadata"
            aria-hidden="true"
        >
            <source
                src="/app/static/Premiun_HEHE_Login_Background.mp4"
                type="video/mp4"
            />
        </video>
        """
    )


st.set_page_config(
    page_title="Smart EV Failure Prediction",
    page_icon="EV",
    layout="wide",
)

if not Path(".streamlit/secrets.toml").is_file():
    st.title("Local login setup required")
    st.error(
        "Create `.streamlit/secrets.toml` from the provided example and configure "
        "your local login before using the prediction app."
    )
    st.stop()

login_config = st.secrets.get("login", {})
required_login_settings = (
    "username",
    "first_name",
    "last_name",
    "email",
    "password_hash",
    "cookie_name",
    "cookie_key",
)
missing_login_settings = [
    setting for setting in required_login_settings if not login_config.get(setting)
]
unconfigured_login = (
    not str(login_config.get("password_hash", "")).startswith("$2")
    or login_config.get("cookie_key") == "REPLACE_WITH_RANDOM_COOKIE_KEY"
)

if missing_login_settings or unconfigured_login:
    st.title("Local login setup required")
    st.error(
        "Set a username, user details, bcrypt password hash, and random cookie "
        "key in `.streamlit/secrets.toml` before using the prediction app."
    )
    st.stop()

credentials = {
    "usernames": {
        login_config["username"]: {
            "email": login_config["email"],
            "first_name": login_config["first_name"],
            "last_name": login_config["last_name"],
            "password": login_config["password_hash"],
            "failed_login_attempts": 0,
            "logged_in": False,
        }
    }
}
authenticator = stauth.Authenticate(
    credentials,
    login_config["cookie_name"],
    login_config["cookie_key"],
    login_config.get("cookie_expiry_days", 0),
    auto_hash=False,
)

if st.session_state.get("authentication_status") is not True:
    render_login_background()
    _, login_column, _ = st.columns([1, 1.15, 1])
    with login_column:
        with st.container(border=True):
            st.markdown(":material/electric_car:  EV FAILURE PREDICTION")
            st.title("Welcome back")
            st.caption("Sign in to continue to the vehicle failure prediction prototype.")
            authenticator.login(
                location="main",
                max_login_attempts=5,
                fields={
                    "Form name": "Sign in",
                    "Username": "Username",
                    "Password": "Password",
                    "Login": "Sign in",
                },
            )
            if st.session_state.get("authentication_status") is True:
                st.rerun()
            if st.session_state.get("authentication_status") is False:
                st.error("The username or password is incorrect.")
            st.caption("Local demo access only. Not for public deployment.")
    st.stop()

with st.sidebar:
    st.caption(f"Signed in as {login_config['username']}")
    authenticator.logout(location="sidebar")

if st.session_state.get("authentication_status") is not True:
    st.rerun()

st.title("Smart Electric Vehicle Failure Prediction")
st.caption(
    "Prototype that estimates the dataset's overall EV failure label from "
    "battery, motor, drivetrain, braking, tire, suspension, environment, and "
    "vehicle-use readings, with separate battery and Motor DTC estimates."
)

model = load_model()
feature_columns = load_feature_columns()
input_ranges = load_input_ranges()
metadata = load_model_metadata()
battery_model = load_battery_model()
battery_feature_columns = load_battery_feature_columns()
battery_metadata = load_battery_model_metadata()
battery_test_metrics = battery_metadata["test_metrics"]
motor_model = load_motor_model()
motor_feature_columns = load_motor_feature_columns()
motor_input_ranges = load_motor_input_ranges()
motor_metadata = load_motor_model_metadata()
motor_test_metrics = motor_metadata["test_metrics"]
if battery_feature_columns != list(BATTERY_MODEL_FEATURES):
    st.error(
        "The battery model feature columns do not match the application. "
        "Run `python train_battery_model.py` again or correct the battery model."
    )
    st.stop()
if motor_feature_columns != list(MOTOR_MODEL_FEATURES):
    st.error(
        "The Motor model feature columns do not match the application. "
        "Run `python train_motor_model.py` again or correct the Motor model."
    )
    st.stop()
test_roc_auc = metadata["test_metrics"]["roc_auc"]
configured_features = [
    feature
    for _, group_features in INPUT_GROUPS
    for feature, _, _ in group_features
]
if set(configured_features) != set(feature_columns):
    st.error(
        "The prediction form does not match the trained model's feature columns. "
        "Run `python train_models.py` again or correct the form configuration."
    )
    st.stop()
configured_motor_features = [
    feature
    for _, group_features in MOTOR_INPUT_GROUPS
    for feature, _, _ in group_features
]
if set(configured_motor_features) != set(motor_feature_columns):
    st.error(
        "The Motor prediction form does not match the trained model's feature "
        "columns. Run `python train_motor_model.py` again or correct the form."
    )
    st.stop()

if test_roc_auc < 0.55:
    st.warning(
        f"The selected model scored ROC-AUC {test_roc_auc:.3f} on a chronological "
        "holdout, which is near chance-level. Treat predictions as a software "
        "demonstration only, not a reliable maintenance or safety estimate."
    )
else:
    st.warning(
        "This is an educational prototype, not a validated vehicle diagnostic. "
        "Do not use its outputs for safety or maintenance decisions."
    )
st.info(
    "The overall predictor estimates one general failure outcome. A separate "
    "model estimates only battery failure using synthetic battery data. "
    "The Motor model recognizes same-timestamp patterns associated with the "
    "user-provided P0MR/P0MT DTC mapping; it does not forecast future failures "
    "or confirm a diagnosis. Drivetrain, braking, tire, and suspension failures "
    "remain unsupported. Environment and vehicle-use readings are inputs only."
)

tab_predict, tab_motor, tab_batch, tab_about = st.tabs(
    ["Individual prediction", "Motor prediction", "Batch prediction", "About"],
    on_change="rerun",
)

with tab_predict:
    st.subheader("Enter vehicle sensor and operating readings")
    st.caption(
        "Values are constrained to the ranges observed in the training data. "
        "Where the dataset does not specify a unit, the original scale is used."
    )
    input_values = {}
    with st.form("individual_prediction"):
        for group_name, group_features in INPUT_GROUPS:
            with st.container(border=True):
                st.markdown(f"#### {group_name}")
                columns = st.columns(3)
                for index, (feature, label, display_scale) in enumerate(group_features):
                    with columns[index % len(columns)]:
                        input_values[feature] = render_feature_input(
                            feature,
                            label,
                            display_scale,
                            input_ranges,
                        )
        submitted = st.form_submit_button(
            "Predict overall failure",
            type="primary",
            key="predict_overall_failure",
        )

    if submitted:
        input_df = pd.DataFrame([input_values], columns=feature_columns)
        probability = get_failure_probability(model, input_df)
        prediction = int(model.predict(input_df)[0])
        predicted_label = "Failure indicated" if prediction == 1 else "No failure indicated"

        result_column, probability_column = st.columns(2)
        result_column.metric("Predicted result", predicted_label)
        probability_column.metric("Model-estimated failure probability", f"{probability:.1%}")
        st.progress(probability)
        st.caption(
            "This probability is not calibrated and the model's holdout performance "
            "is near chance. A qualified technician must assess any safety concern."
        )

        battery_input = prepare_battery_features(input_df)
        battery_probability = get_failure_probability(battery_model, battery_input)
        battery_prediction = int(battery_model.predict(battery_input)[0])
        st.subheader("Battery-specific estimate")
        if battery_prediction == 1:
            st.warning(
                "The model flagged a battery failure pattern. This is not a "
                "confirmed defect.",
                title="Battery estimate",
            )
        else:
            st.info(
                "The model did not flag a battery failure pattern. This does not "
                "rule out a battery problem.",
                title="Battery estimate",
            )
        st.metric(
            "Model-estimated battery failure probability",
            f"{battery_probability:.1%}",
        )
        st.caption(
            "This estimate uses state of charge, state of health, battery "
            "temperature, and charge cycles. On synthetic held-out data, "
            f"precision was {battery_test_metrics['precision']:.0%}; about "
            f"{1 - battery_test_metrics['precision']:.0%} of positive flags did "
            "not match a battery failure label. The probability is not calibrated "
            "and real-vehicle performance is unknown."
        )

if tab_motor.open:
    with tab_motor:
        st.subheader("Estimate a Motor fault-code pattern")
        st.warning(
            "This model classifies DTC-associated Motor patterns recorded at "
            "the same timestamp. It is not a forecast of future failure or a "
            "confirmed vehicle diagnosis.",
            title="Motor model limitation",
        )
        if motor_test_metrics["roc_auc"] < 0.55:
            st.warning(
                f"The chronological holdout ROC-AUC was "
                f"{motor_test_metrics['roc_auc']:.3f}, near chance-level. "
                "Treat the estimate as a software demonstration only.",
                title="Low holdout performance",
            )
        else:
            st.caption(
                "The holdout scores describe only the supplied profile CSVs; "
                "they do not establish real-world diagnostic performance."
            )

        st.caption(
            "Motor DTC = P0MR or P0MT; normal = DTC exactly 0; all other DTC "
            "values were excluded. The code mapping and data provenance have "
            "not been independently verified."
        )
        test_period = motor_metadata["split_periods"]["test"]
        st.caption(
            f"Chronological holdout ({test_period['start']} to "
            f"{test_period['end']}): ROC-AUC "
            f"{motor_test_metrics['roc_auc']:.3f}, precision "
            f"{motor_test_metrics['precision']:.3f}, recall "
            f"{motor_test_metrics['recall']:.3f}."
        )

        motor_input_values = {}
        with st.form("motor_prediction"):
            for group_name, group_features in MOTOR_INPUT_GROUPS:
                with st.container(border=True):
                    st.markdown(f"#### {group_name}")
                    columns = st.columns(3)
                    for index, (feature, label, display_scale) in enumerate(
                        group_features
                    ):
                        with columns[index % len(columns)]:
                            motor_input_values[feature] = render_feature_input(
                                feature,
                                label,
                                display_scale,
                                motor_input_ranges,
                                key_prefix="motor_",
                            )
            motor_submitted = st.form_submit_button(
                "Estimate Motor fault-code pattern",
                type="primary",
                key="predict_motor_fault_pattern",
            )

        if motor_submitted:
            motor_input = prepare_motor_features(
                pd.DataFrame([motor_input_values])
            )
            motor_score = get_failure_probability(motor_model, motor_input)
            motor_prediction = int(motor_model.predict(motor_input)[0])
            if motor_prediction == 1:
                st.warning(
                    "The model matched a Motor fault-code pattern. This is not "
                    "a confirmed defect.",
                    title="Motor DTC pattern indicated",
                )
            else:
                st.info(
                    "The model did not match a Motor fault-code pattern. This "
                    "does not rule out a Motor problem.",
                    title="No Motor DTC pattern indicated",
                )
            st.metric("Motor DTC-match score", f"{motor_score:.1%}")
            st.caption(
                "The score is not a calibrated probability. Ask a qualified "
                "technician to investigate safety concerns."
            )

        st.subheader("Batch Motor DTC estimate")
        st.caption(
            "Upload one of the Motor profile CSVs. Only its nine sensor inputs "
            "are used; any DTC column in the upload is ignored."
        )
        with st.form("motor_batch_prediction"):
            uploaded_motor_csv = st.file_uploader(
                "Motor profile CSV",
                type=["csv"],
                key="motor_batch_upload",
            )
            motor_batch_submitted = st.form_submit_button(
                "Estimate uploaded Motor rows",
                type="primary",
                key="predict_motor_batch",
            )
        if motor_batch_submitted and not uploaded_motor_csv:
            st.error("Select a Motor profile CSV before requesting estimates.")
        if motor_batch_submitted and uploaded_motor_csv:
            try:
                motor_batch = pd.read_csv(uploaded_motor_csv)
            except (
                pd.errors.EmptyDataError,
                pd.errors.ParserError,
                UnicodeDecodeError,
            ) as error:
                st.error(f"Could not read this Motor profile CSV: {error}")
            else:
                required_profile_columns = list(dict.fromkeys(
                    source
                    for source, _ in MOTOR_PROFILE_INPUTS.values()
                ))
                missing = [
                    column for column in required_profile_columns
                    if column not in motor_batch.columns
                ]
                if missing:
                    st.error(
                        "The Motor profile CSV is missing required sensor "
                        "columns: " + ", ".join(missing)
                    )
                elif motor_batch.empty:
                    st.error("The Motor profile CSV contains no prediction rows.")
                else:
                    raw_motor_features = motor_batch[
                        required_profile_columns
                    ].apply(pd.to_numeric, errors="coerce")
                    motor_batch_features = prepare_motor_profile_features(
                        raw_motor_features
                    ).replace([np.inf, -np.inf], np.nan)
                    missing_values = int(
                        motor_batch_features.isna().sum().sum()
                    )
                    if missing_values:
                        st.warning(
                            f"{missing_values} empty or non-numeric sensor "
                            "values will be imputed using Motor training-data "
                            "medians."
                        )

                    motor_batch_features = prepare_motor_features(
                        motor_batch_features
                    )
                    motor_failure_index = list(motor_model.classes_).index(1)
                    motor_scores = motor_model.predict_proba(
                        motor_batch_features
                    )[:, motor_failure_index]
                    motor_predictions = motor_model.predict(
                        motor_batch_features
                    )
                    motor_result = pd.DataFrame({
                        "motor_dtc_pattern": np.where(
                            motor_predictions == 1,
                            "Motor fault-code pattern indicated",
                            "No Motor fault-code pattern indicated",
                        ),
                        "motor_dtc_match_score": motor_scores,
                    })
                    if "Unnamed: 0" in motor_batch.columns:
                        motor_result.insert(
                            0,
                            "timestamp",
                            motor_batch["Unnamed: 0"].astype(str),
                        )
                    st.dataframe(
                        motor_result,
                        hide_index=True,
                        alt="Motor DTC pattern estimates for uploaded profile rows",
                    )
                    st.download_button(
                        "Download Motor estimates",
                        motor_result.to_csv(index=False).encode("utf-8"),
                        "motor_dtc_estimates.csv",
                        "text/csv",
                    )

with tab_batch:
    st.subheader("Upload sensor readings")
    st.caption(
        "Results include the overall estimate and a separate battery-only "
        "estimate. This upload path does not run the separate Motor model; use "
        "the Motor prediction tab for profile-format CSVs. Drivetrain, braking, "
        "tire, and suspension failures remain unsupported."
    )
    uploaded = st.file_uploader(
        "CSV containing all model input columns",
        type=["csv"],
    )
    if uploaded and tab_batch.open:
        try:
            batch = pd.read_csv(uploaded)
        except (pd.errors.EmptyDataError, pd.errors.ParserError, UnicodeDecodeError) as error:
            st.error(f"Could not read this CSV: {error}")
        else:
            missing = [column for column in feature_columns if column not in batch.columns]
            if missing:
                st.error(
                    "The CSV is missing required sensor columns: "
                    + ", ".join(missing)
                )
            elif batch.empty:
                st.error("The CSV contains no prediction rows.")
            else:
                if "Failure_Probability" in batch.columns:
                    st.caption(
                        "The uploaded Failure_Probability label is ignored; "
                        "predictions use sensor columns only."
                    )
                batch_features = batch[feature_columns].apply(
                    pd.to_numeric,
                    errors="coerce",
                )
                batch_features = batch_features.replace([np.inf, -np.inf], np.nan)
                missing_values = int(batch_features.isna().sum().sum())
                if missing_values:
                    st.warning(
                        f"{missing_values} empty or non-numeric sensor values will "
                        "be imputed using training-data medians."
                    )

                failure_index = list(model.classes_).index(1)
                probabilities = model.predict_proba(batch_features)[:, failure_index]
                predictions = model.predict(batch_features)
                battery_input = prepare_battery_features(batch_features)
                battery_failure_index = list(battery_model.classes_).index(1)
                battery_probabilities = battery_model.predict_proba(
                    battery_input
                )[:, battery_failure_index]
                battery_predictions = battery_model.predict(battery_input)
                result = pd.DataFrame({
                    "prediction": np.where(
                        predictions == 1,
                        "Failure indicated",
                        "No failure indicated",
                    ),
                    "failure_probability": probabilities,
                    "battery_prediction": np.where(
                        battery_predictions == 1,
                        "Battery failure pattern indicated",
                        "No battery failure pattern indicated",
                    ),
                    "battery_failure_probability": battery_probabilities,
                })
                st.dataframe(result, hide_index=True)
                st.download_button(
                    "Download predictions",
                    result.to_csv(index=False).encode("utf-8"),
                    "ev_failure_predictions.csv",
                    "text/csv",
                )

with tab_about:
    st.markdown(
        f"""
        ### Project objective
        Estimate the EVIoT dataset's overall EV failure label and a separate
        battery-only label. The Motor tab classifies a same-timestamp DTC pattern
        from the supplied profiles; it does not forecast a future breakdown or
        establish a diagnosis. Drivetrain, braking, tire, and suspension
        failures are not predicted. Environmental and vehicle-use readings are
        inputs only, not a separate output.

        ### Models
        The training script compares Logistic Regression, Decision Tree, and
        Random Forest models. The app uses **{metadata["selected_model"]}**,
        selected using validation F1.

        The battery estimate uses **{battery_metadata["selected_model"]}** and
        four readings: state of charge, state of health, battery temperature,
        and charge cycles. It is trained from a separate synthetic battery
        dataset. On a vehicle-held-out test split its ROC-AUC was
        **{battery_test_metrics["roc_auc"]:.3f}**, precision
        **{battery_test_metrics["precision"]:.3f}**, and recall
        **{battery_test_metrics["recall"]:.3f}**. These synthetic-data results do
        not establish real-world diagnostic performance.

        The Motor estimate uses **{motor_metadata["selected_model"]}** and
        the user-provided mapping P0MR/P0MT = Motor DTC, DTC exactly 0 = normal.
        Other codes were excluded. On a chronological holdout of these profile
        CSVs, ROC-AUC was **{motor_test_metrics["roc_auc"]:.3f}**, precision
        **{motor_test_metrics["precision"]:.3f}**, and recall
        **{motor_test_metrics["recall"]:.3f}**. These results have not been
        independently validated and are not future-failure predictions.

        ### Dataset and evaluation
        The dataset is the [EVIoT-PredictiveMaint Dataset](https://www.kaggle.com/datasets/datasetengineer/eviot-predictivemaint-dataset)
        (175,393 records; 30 columns; CC BY-NC-SA 4.0). The Kaggle page describes
        it as real-world data, but its collection provenance has not been
        independently verified. The dataset contains one general failure label,
        not separate motor, drivetrain, braking, tire, or suspension failure
        labels. Separate user-provided profile CSVs supply Motor DTC labels only.

        Chronological holdout ROC-AUC: **{test_roc_auc:.3f}**.

        ### Ethical and safety note
        The overall model's near-chance holdout performance, the battery
        model's synthetic data, and the unverified Motor profiles mean none of
        these outputs are validated vehicle diagnoses. Motor results describe
        same-timestamp DTC patterns only, not future failures. This prototype
        must not replace professional EV inspection or diagnostics.
        """
    )
