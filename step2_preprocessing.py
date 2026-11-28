"""
Customer Churn Prediction Using Classification Models
Step 2: Data Preprocessing

Dataset: IBM Telco Customer Churn (WA_Fn-UseC_-Telco-Customer-Churn.csv)
Libraries: pandas, scikit-learn
"""

import pandas as pd
from sklearn.model_selection import train_test_split

# ----------------------------------------------------------------------
# CONFIG: change this path if your CSV is stored somewhere else
# ----------------------------------------------------------------------
DATA_PATH = "WA_Fn-UseC_-Telco-Customer-Churn.csv"
RANDOM_STATE = 42
TEST_SIZE = 0.20


# ======================================================================
# STEP 1: LOAD THE DATASET
# ======================================================================
df = pd.read_csv(DATA_PATH)

print("=" * 60)
print("STEP 1: Load the dataset")
print("=" * 60)
print(f"Shape: {df.shape[0]} rows, {df.shape[1]} columns")
print(df.head(3))


# ======================================================================
# STEP 2: HANDLE MISSING VALUES AND DUPLICATES
# ======================================================================
print("\n" + "=" * 60)
print("STEP 2: Missing values and duplicates")
print("=" * 60)

# 2a. TotalCharges has blank strings (" "), which pandas does not count as
#     missing. Convert them to real NaN values first.
df["TotalCharges"] = df["TotalCharges"].replace(r"^\s*$", pd.NA, regex=True)

# 2b. Now the true number of missing values is visible.
print("Missing values per column (only columns with missing values):")
missing = df.isnull().sum()
print(missing[missing > 0])

# 2c. These rows are brand-new customers (tenure = 0) who have not been billed
#     yet, so their total charges are logically 0. We fill with 0 (this keeps
#     all 7,043 rows). We convert to numeric in Step 3, then fill.
#     (The fill is done after the type conversion below.)

# 2d. Duplicate records
print(f"\nDuplicate rows: {df.duplicated().sum()}")
print(f"Duplicate customerIDs: {df['customerID'].duplicated().sum()}")
df = df.drop_duplicates()  # does nothing here, but keeps the pipeline safe


# ======================================================================
# STEP 3: CONVERT INCORRECT DATA TYPES
# ======================================================================
print("\n" + "=" * 60)
print("STEP 3: Fix data types")
print("=" * 60)

# TotalCharges was stored as text. Convert it to a number.
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")

# Now fill the 11 missing values with 0 (new customers with no billing yet).
df["TotalCharges"] = df["TotalCharges"].fillna(0)

# SeniorCitizen is 0/1 while other Yes/No columns are text.
# Convert it to "Yes"/"No" so all binary columns are treated the same way.
df["SeniorCitizen"] = df["SeniorCitizen"].map({0: "No", 1: "Yes"})

print(f"TotalCharges dtype: {df['TotalCharges'].dtype}")
print(f"Missing values left in whole dataset: {df.isnull().sum().sum()}")


# ======================================================================
# STEP 4: REMOVE UNNECESSARY COLUMNS
# ======================================================================
print("\n" + "=" * 60)
print("STEP 4: Remove unnecessary columns")
print("=" * 60)

# customerID is just a unique label with no predictive value.
df = df.drop(columns=["customerID"])
print("Dropped: customerID")
print(f"Shape now: {df.shape}")

# NOTE: 'gender' and 'TotalCharges' are kept for now. You can test dropping
# them later if you want to check whether they help or hurt the models.


# ======================================================================
# STEP 5: ENCODE CATEGORICAL VARIABLES
# ======================================================================
print("\n" + "=" * 60)
print("STEP 5: Encode categorical variables")
print("=" * 60)

# 5a. Encode the target: Yes -> 1 (churned), No -> 0 (stayed)
df["Churn"] = df["Churn"].map({"Yes": 1, "No": 0})

# 5b. Clean redundant categories.
#     "No phone service" and "No internet service" mean the same as "No",
#     because the customer simply does not have that service.
redundant_cols = [
    "MultipleLines", "OnlineSecurity", "OnlineBackup", "DeviceProtection",
    "TechSupport", "StreamingTV", "StreamingMovies",
]
for col in redundant_cols:
    df[col] = df[col].replace({"No phone service": "No",
                               "No internet service": "No"})

# 5c. Binary columns (only two values): Yes/No -> 1/0, Male/Female -> 1/0
binary_yes_no = [
    "SeniorCitizen", "Partner", "Dependents", "PhoneService",
    "PaperlessBilling",
] + redundant_cols
for col in binary_yes_no:
    df[col] = df[col].map({"Yes": 1, "No": 0})

df["gender"] = df["gender"].map({"Male": 1, "Female": 0})

# 5d. Multi-category columns (3 or 4 values, no natural order): one-hot encode.
#     drop_first=True removes one dummy column per feature to avoid
#     redundant information (the "dummy variable trap").
multi_cat_cols = ["InternetService", "Contract", "PaymentMethod"]
df = pd.get_dummies(df, columns=multi_cat_cols, drop_first=True, dtype=int)

print(f"Shape after encoding: {df.shape}")
print(f"Any non-numeric columns left? "
      f"{df.select_dtypes(exclude='number').columns.tolist()}")


# ======================================================================
# STEP 6: SEPARATE FEATURES (X) AND TARGET (y)
# ======================================================================
print("\n" + "=" * 60)
print("STEP 6: Separate X and y")
print("=" * 60)

X = df.drop(columns=["Churn"])
y = df["Churn"]

print(f"X shape: {X.shape}  (input features)")
print(f"y shape: {y.shape}  (target)")
print("\nFeature columns:")
print(X.columns.tolist())


# ======================================================================
# STEP 7: TRAIN/TEST SPLIT (80:20, STRATIFIED)
# ======================================================================
print("\n" + "=" * 60)
print("STEP 7: Stratified 80:20 train/test split")
print("=" * 60)

# stratify=y keeps the same churn ratio (~26.5%) in both train and test sets.
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=TEST_SIZE,
    stratify=y,
    random_state=RANDOM_STATE,
)

print(f"X_train: {X_train.shape} | X_test: {X_test.shape}")
print(f"y_train: {y_train.shape} | y_test: {y_test.shape}")
print("\nChurn ratio check (proportion of 1s):")
print(f"  Full data : {y.mean():.4f}")
print(f"  Train set : {y_train.mean():.4f}")
print(f"  Test set  : {y_test.mean():.4f}")


# ======================================================================
# OPTIONAL: SAVE THE PROCESSED DATA FOR THE NEXT STEPS
# ======================================================================
X_train.to_csv("X_train.csv", index=False)
X_test.to_csv("X_test.csv", index=False)
y_train.to_csv("y_train.csv", index=False)
y_test.to_csv("y_test.csv", index=False)
print("\nSaved: X_train.csv, X_test.csv, y_train.csv, y_test.csv")
print("Preprocessing complete.")
