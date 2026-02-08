import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_absolute_error

# -------------------------------
# 1. LOAD DATA
# -------------------------------
df = pd.read_excel("Data_Train1.xlsx")

# -------------------------------
# 2. DATA CLEANING & FEATURE ENGINEERING
# -------------------------------

# Journey date
df["Journey_Day"] = pd.to_datetime(df["Date_of_Journey"], format="%d/%m/%Y").dt.day
df["Journey_Month"] = pd.to_datetime(df["Date_of_Journey"], format="%d/%m/%Y").dt.month

# Departure time
df["Dep_Hour"] = pd.to_datetime(df["Dep_Time"], format="%H:%M").dt.hour
df["Dep_Min"] = pd.to_datetime(df["Dep_Time"], format="%H:%M").dt.minute

# Arrival time (mixed formats)
def parse_arrival(t):
    try:
        dt = pd.to_datetime(t)
        return dt.hour, dt.minute
    except:
        return 0, 0

arr = df["Arrival_Time"].apply(parse_arrival)
df["Arrival_Hour"] = arr.apply(lambda x: x[0])
df["Arrival_Min"] = arr.apply(lambda x: x[1])

# Duration convert: "x h y m"
def convert_duration(x):
    h = 0
    m = 0
    parts = x.split()
    for p in parts:
        if "h" in p:
            h = int(p.replace("h", ""))
        elif "m" in p:
            m = int(p.replace("m", ""))
    return h * 60 + m

df["Duration_Min"] = df["Duration"].apply(convert_duration)

# Drop unused columns
df.drop(["Date_of_Journey", "Dep_Time", "Arrival_Time", "Duration", "Route"], axis=1, inplace=True)

# -------------------------------
# 3. FEATURES & TARGET
# -------------------------------
X = df.drop("Price", axis=1)
y = df["Price"]

categorical_cols = ["Airline", "Source", "Destination", "Total_Stops", "Additional_Info"]
numeric_cols = [col for col in X.columns if col not in categorical_cols]

preprocessor = ColumnTransformer([
    ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=True), categorical_cols),
    ("num", "passthrough", numeric_cols)
])

# -------------------------------
# 4. FAST  MACHINE LEARNING MODEL
# -------------------------------
model = RandomForestRegressor(
    n_estimators=50,
    max_depth=12,
    n_jobs=-1,
    random_state=42
)

pipeline = Pipeline([
    ("preprocess", preprocessor),
    ("model", model)
])

# -------------------------------
# 5. TRAIN TEST SPLIT
# -------------------------------
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print("Training model... please wait...")
pipeline.fit(X_train, y_train)

# -------------------------------
# 6. MODEL EVALUATION
# -------------------------------
pred = pipeline.predict(X_test)
mae = mean_absolute_error(y_test, pred)

print("\nModel Trained Successfully!")
print("Mean Absolute Error:", mae)

# -------------------------------
# 7. SAMPLE PREDICTION + ADVISOR
# -------------------------------
sample = X_test.iloc[0:1]
sample_pred = pipeline.predict(sample)

def price_advisor(p):
    if p < 4000: return "Very Cheap"
    elif p < 7000: return "Affordable"
    elif p < 12000: return "Average"
    elif p < 20000: return "Expensive"
    else: return "Very Expensive"

print("\nSample Input:")
print(sample)
print("\nPredicted Price:", int(sample_pred[0]))
print("Price Category:", price_advisor(int(sample_pred[0])))

# -------------------------------
# 8. ALL VISUALIZATIONS IN ONE PAGE
# -------------------------------
print("\nGenerating all graphs in one window...")

fig, axes = plt.subplots(2, 2, figsize=(16, 12))
fig.suptitle("Flight Price Analysis Dashboard", fontsize=18)

# 1. Price vs Airline
df.groupby("Airline")["Price"].mean().sort_values().plot(
    kind="bar", ax=axes[0,0]
)
axes[0,0].set_title("Average Price by Airline")
axes[0,0].set_xlabel("Airline")
axes[0,0].set_ylabel("Price")

# 2. Price vs Total Stops
df.groupby("Total_Stops")["Price"].mean().sort_values().plot(
    kind="bar", color="orange", ax=axes[0,1]
)
axes[0,1].set_title("Price by Total Stops")
axes[0,1].set_xlabel("Stops")
axes[0,1].set_ylabel("Price")

# 3. Price Distribution
axes[1,0].hist(df["Price"], bins=50)
axes[1,0].set_title("Price Distribution")
axes[1,0].set_xlabel("Price")
axes[1,0].set_ylabel("Count")

# 4. Monthly Trend
df.groupby("Journey_Month")["Price"].mean().plot(
    kind="line", marker="o", ax=axes[1,1]
)
axes[1,1].set_title("Monthly Price Trend")
axes[1,1].set_xlabel("Month")
axes[1,1].set_ylabel("Average Price")

plt.tight_layout(rect=[0, 0, 1, 0.96])
plt.show()

# -------------------------------
# 9. FEATURE IMPORTANCE
# -------------------------------
ohe = pipeline.named_steps["preprocess"].named_transformers_["cat"]
cat_columns = ohe.get_feature_names_out(categorical_cols)
all_features = list(cat_columns) + numeric_cols
importances = pipeline.named_steps["model"].feature_importances_

feat_imp = pd.DataFrame({"Feature": all_features, "Importance": importances})
feat_imp = feat_imp.sort_values("Importance", ascending=False).head(10)

plt.figure(figsize=(10,6))
plt.barh(feat_imp["Feature"], feat_imp["Importance"])
plt.title("Top Feature Importances")
plt.xlabel("Importance")
plt.gca().invert_yaxis()
plt.show()

# -------------------------------
# 10. CHEAPEST MONTH ADVISOR
# -------------------------------
month_costs = df.groupby("Journey_Month")["Price"].mean()
cheapest_month = month_costs.idxmin()
cheap_price = month_costs.min()

print(f"\nCheapest Month to Travel: {cheapest_month}  (Avg Price: ₹{int(cheap_price)})")

