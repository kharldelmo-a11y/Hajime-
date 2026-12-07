from typing import Optional

import pandas as pd


MOTOR_MODEL_FEATURES = (
    "SoC",
    "SoH",
    "Charge_Cycles",
    "Battery_Temperature",
    "Motor_Temperature",
    "Motor_RPM",
    "Motor_Torque",
    "Brake_Pad_Wear",
    "Tire_Pressure",
)

MOTOR_PROFILE_INPUTS = {
    "SoC": ("SOC", 0.01),
    "SoH": ("SOH", 0.01),
    "Charge_Cycles": ("Charging_Cycles", 1.0),
    "Battery_Temperature": ("Battery_Temp", 1.0),
    "Motor_Temperature": ("Motor_Temp", 1.0),
    "Motor_RPM": ("Motor_RPM", 1.0),
    "Motor_Torque": ("Motor_Torque", 1.0),
    "Brake_Pad_Wear": ("Brake_Pad_Wear", 0.01),
    "Tire_Pressure": ("Tire_Pressure", 1.0),
}

MOTOR_INPUT_GROUPS = (
    ("Battery readings", (
        ("SoC", "State of charge (%)", 100.0),
        ("SoH", "State of health (%)", 100.0),
        ("Charge_Cycles", "Charging cycles (profile dataset scale)", 1.0),
        ("Battery_Temperature", "Battery temperature (profile dataset units)", 1.0),
    )),
    ("Motor readings", (
        ("Motor_Temperature", "Motor temperature (profile dataset units)", 1.0),
        ("Motor_RPM", "Motor speed (RPM)", 1.0),
        ("Motor_Torque", "Motor torque (profile dataset units)", 1.0),
    )),
    ("Supporting readings", (
        ("Brake_Pad_Wear", "Brake pad wear (%)", 100.0),
        ("Tire_Pressure", "Tire pressure (source unit unspecified)", 1.0),
    )),
)

MOTOR_DTC_CODES = frozenset({"P0MR", "P0MT"})
NORMAL_DTC_CODES = frozenset({"0"})


def prepare_motor_features(vehicle_features: pd.DataFrame) -> pd.DataFrame:
    missing = [
        feature for feature in MOTOR_MODEL_FEATURES
        if feature not in vehicle_features.columns
    ]
    if missing:
        raise ValueError(
            "The vehicle readings are missing motor model inputs: "
            + ", ".join(missing)
        )

    return vehicle_features.loc[:, list(MOTOR_MODEL_FEATURES)].copy()


def prepare_motor_profile_features(profile_readings: pd.DataFrame) -> pd.DataFrame:
    missing = [
        source for source, _ in MOTOR_PROFILE_INPUTS.values()
        if source not in profile_readings.columns
    ]
    if missing:
        raise ValueError(
            "The motor profile is missing required sensor columns: "
            + ", ".join(missing)
        )

    return pd.DataFrame(
        {
            model_feature: (
                pd.to_numeric(profile_readings[source], errors="raise") * scale
            )
            for model_feature, (source, scale) in MOTOR_PROFILE_INPUTS.items()
        },
        index=profile_readings.index,
    )


def motor_dtc_label(value: object) -> Optional[int]:
    if pd.isna(value):
        return None

    codes = {
        code.strip().upper()
        for code in str(value).split(",")
        if code.strip()
    }
    if codes & MOTOR_DTC_CODES:
        return 1
    if codes == NORMAL_DTC_CODES:
        return 0
    return None
