import pandas as pd


BATTERY_MODEL_FEATURES = (
    "state_of_charge",
    "state_of_health",
    "cell_temperature_avg",
    "cycle_count",
)
# The EVIoT state fields are fractions; the battery dataset stores percentages.
BATTERY_INPUTS = {
    "state_of_charge": ("SoC", 100),
    "state_of_health": ("SoH", 100),
    "cell_temperature_avg": ("Battery_Temperature", 1),
    "cycle_count": ("Charge_Cycles", 1),
}


def prepare_battery_features(vehicle_features: pd.DataFrame) -> pd.DataFrame:
    missing = [
        source for source, _ in BATTERY_INPUTS.values()
        if source not in vehicle_features.columns
    ]
    if missing:
        raise ValueError(
            "The vehicle readings are missing battery model inputs: "
            + ", ".join(missing)
        )

    return pd.DataFrame(
        {
            model_feature: vehicle_features[source] * scale
            for model_feature, (source, scale) in BATTERY_INPUTS.items()
        },
        index=vehicle_features.index,
    )
