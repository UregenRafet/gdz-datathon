import pandas as pd
import numpy as np

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error


def determine_date_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add calendar-based features."""
    df = df.copy()
    df["year"] = df["tarih"].dt.year
    df["month"] = df["tarih"].dt.month
    df["day"] = df["tarih"].dt.day
    df["dayofweek"] = df["tarih"].dt.weekday
    df["is_weekend"] = df["dayofweek"].isin([5, 6]).astype(int)
    return df


def main():
    # Load data
    train = pd.read_csv("train.csv")
    test = pd.read_csv("test.csv")
    holidays = pd.read_csv("holidays.csv")
    weather = pd.read_csv("weather.csv").rename(columns={"date": "tarih"})
    sample_sub = pd.read_csv("sample_submission.csv")

    print("Train shape:", train.shape)
    print("Test shape:", test.shape)
    print("Weather shape:", weather.shape)
    print("Holidays shape:", holidays.shape)

    # Date parsing
    train["tarih"] = pd.to_datetime(train["tarih"])
    test["tarih"] = pd.to_datetime(test["tarih"])
    weather["tarih"] = pd.to_datetime(weather["tarih"])

    # Reduce weather to daily resolution
    weather["tarih"] = pd.to_datetime(weather["tarih"].dt.date)

    weather_numeric_cols = [
        "t_2m:C",
        "effective_cloud_cover:p",
        "global_rad:W",
        "relative_humidity_2m:p",
        "wind_dir_10m:d",
        "wind_speed_10m:ms",
        "prob_precip_1h:p",
        "t_apparent:C",
    ]

    weather_daily = (
        weather
        .groupby(["ilce", "tarih"], as_index=False)[weather_numeric_cols]
        .mean()
    )

    # Holidays
    holidays["tarih"] = pd.to_datetime(
        dict(
            year=holidays["Yıl"],
            month=holidays["Ay"],
            day=holidays["Gün"],
        )
    )

    holiday_days = holidays[["tarih"]].assign(is_holiday=1)

    # Merge datasets
    train_merged = train.merge(weather_daily, on=["ilce", "tarih"], how="left")
    test_merged = test.merge(weather_daily, on=["ilce", "tarih"], how="left")

    train_merged = train_merged.merge(holiday_days, on="tarih", how="left")
    test_merged = test_merged.merge(holiday_days, on="tarih", how="left")

    train_merged["is_holiday"] = train_merged["is_holiday"].fillna(0)
    test_merged["is_holiday"] = test_merged["is_holiday"].fillna(0)

    # Feature engineering
    train_merged = determine_date_features(train_merged)
    test_merged = determine_date_features(test_merged)

    target_col = "bildirimsiz_sum"

    X = train_merged.drop(columns=[target_col, "tarih"])
    y = train_merged[target_col]
    X_test_final = test_merged.drop(columns=["tarih"])

    categorical_features = ["ilce"]
    numeric_features = [c for c in X.columns if c not in categorical_features]

    # Time-based validation split
    train_sorted = train_merged.sort_values("tarih")
    cutoff_date = train_sorted["tarih"].max() - pd.Timedelta(days=90)

    train_mask = train_sorted["tarih"] < cutoff_date
    val_mask = ~train_mask

    X_train = X.loc[train_mask]
    y_train = y.loc[train_mask]

    X_val = X.loc[val_mask]
    y_val = y.loc[val_mask]

    # Pipeline
    preprocess = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features),
            ("num", "passthrough", numeric_features),
        ]
    )

    model = RandomForestRegressor(
        n_estimators=300,
        random_state=42,
        n_jobs=-1,
    )

    pipe = Pipeline(
        steps=[
            ("preprocess", preprocess),
            ("model", model),
        ]
    )

    # Train + validate
    pipe.fit(X_train, y_train)

    val_pred = pipe.predict(X_val)
    mae = mean_absolute_error(y_val, val_pred)
    print("Validation MAE:", mae)

    # Train on full data
    pipe.fit(X, y)

    test_pred = pipe.predict(X_test_final)
    test_pred = np.clip(test_pred, 0, None)

    # Submission
    submission = sample_sub.copy()
    submission["bildirimsiz_sum"] = test_pred
    submission.to_csv("submission_baseline.csv", index=False)

    print("Done")


if __name__ == "__main__":
    main()
