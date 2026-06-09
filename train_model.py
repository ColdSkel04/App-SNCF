import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score
import joblib

CSV_PATH = "cleaned_dataset.csv"
MODEL_PATH = "model.joblib"
TARGET = "Average delay of all trains at arrival"
STATION_COLS = ["Departure station", "Arrival station"]
FEATURE_COLS = [
    "Average journey time",
    "Number of scheduled trains",
    "Number of cancelled trains",
    "Number of trains delayed at departure",
    "Average delay of late trains at departure",
    "Average delay of all trains at departure",
    "Pct delay due to external causes",
    "Pct delay due to infrastructure",
    "Pct delay due to traffic management",
    "Pct delay due to rolling stock",
    "Pct delay due to station management and equipment reuse",
    "Pct delay due to passenger handling (crowding, disabled persons, connections)",
]

df = pd.read_csv(CSV_PATH, sep=";")
df = df.dropna(subset=[TARGET] + STATION_COLS)
df[FEATURE_COLS] = df[FEATURE_COLS].fillna(0)

pair_stats = df.groupby(STATION_COLS)[FEATURE_COLS].mean().reset_index()

df_train = df[STATION_COLS + [TARGET]].merge(pair_stats, on=STATION_COLS, how="left")

X = df_train[FEATURE_COLS].values
y = df_train[TARGET].values

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = GradientBoostingRegressor(
    n_estimators=300,
    max_depth=4,
    learning_rate=0.05,
    subsample=0.8,
    random_state=42,
)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)
print(f"MAE : {mae:.2f} min")
print(f"R2  : {r2:.3f}")

fig, axes = plt.subplots(1, 2, figsize=(13, 5))

axes[0].scatter(y_test, y_pred, alpha=0.4, edgecolors="none", color="steelblue")
lim = [min(y_test.min(), y_pred.min()), max(y_test.max(), y_pred.max())]
axes[0].plot(lim, lim, "r--", linewidth=1)
axes[0].set_xlabel("Actual delay (min)")
axes[0].set_ylabel("Predicted delay (min)")
axes[0].set_title(f"Predicted vs Actual  (MAE={mae:.2f} min, R2={r2:.3f})")

feat_imp = pd.Series(model.feature_importances_, index=FEATURE_COLS).sort_values()
feat_imp.plot(kind="barh", ax=axes[1], color="steelblue")
axes[1].set_title("Feature importances")
axes[1].set_xlabel("Importance")

plt.tight_layout()
print("Evaluation plot saved -> model_evaluation.png")

artifact = {
    "model": model,
    "pair_stats": pair_stats,
    "feature_cols": FEATURE_COLS,
    "station_cols": STATION_COLS,
    "target": TARGET,
}
joblib.dump(artifact, MODEL_PATH)
print(f"Model saved -> {MODEL_PATH}")


def predict_delay(departure, arrival):
    """Return predicted average arrival delay (minutes) for a route."""
    row = pair_stats[
        (pair_stats["Departure station"] == departure)
        & (pair_stats["Arrival station"] == arrival)
    ]
    if row.empty:
        return None
    X_inf = row[FEATURE_COLS].values
    return float(model.predict(X_inf)[0])


sample = pair_stats.iloc[0]
dep, arr = sample["Departure station"], sample["Arrival station"]
result = predict_delay(dep, arr)
print(f"\nSample prediction  {dep} -> {arr} : {result:.2f} min")
