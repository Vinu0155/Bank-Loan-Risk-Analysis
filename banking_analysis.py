
import pandas as pd

# Load dataset
df = pd.read_csv("credit_risk_dataset.csv")

# Display first 5 rows
print("FIRST 5 RECORDS")
print(df.head())

# Dataset information
print("\nDATASET INFORMATION")
print(df.info())

# Dataset shape
print("\nDATASET SHAPE")
print(df.shape)

# Missing values
print("\nMISSING VALUES")
print(df.isnull().sum())

# Duplicate records
print("\nDUPLICATE RECORDS")
print(df.duplicated().sum())

# Loan status count
print("\nLOAN STATUS")
print(df["loan_status"].value_counts())


import pandas as pd

# Load original dataset
df = pd.read_csv("credit_risk_dataset.csv")

print("ORIGINAL DATA:", df.shape)

# Step 1: Remove exact duplicate rows
df_clean = df.drop_duplicates().copy()

print("After removing duplicates:", df_clean.shape)

# Step 2: Fill employment length with median
emp_median = df_clean["person_emp_length"].median()

df_clean["person_emp_length"] = (
    df_clean["person_emp_length"].fillna(emp_median)
)

# Step 3: Fill interest rate by loan grade median
grade_median = df_clean.groupby("loan_grade")[
    "loan_int_rate"
].transform("median")

df_clean["loan_int_rate"] = (
    df_clean["loan_int_rate"].fillna(grade_median)
)

# Fallback if any missing values remain
df_clean["loan_int_rate"] = (
    df_clean["loan_int_rate"].fillna(
        df_clean["loan_int_rate"].median()
    )
)

# Step 4: Check suspicious age values
print("\nSUSPICIOUS AGE RECORDS:")
print(df_clean[df_clean["person_age"] > 100])

# Step 5: Check suspicious employment length
print("\nSUSPICIOUS EMPLOYMENT RECORDS:")
print(
    df_clean[
        df_clean["person_emp_length"] > df_clean["person_age"]
    ]
)

# Step 6: Final missing value check
print("\nFINAL MISSING VALUES:")
print(df_clean.isnull().sum())

# Step 7: Save cleaned dataset
df_clean.to_csv("credit_risk_cleaned.csv", index=False)

print("\nCLEANING COMPLETED!")
print("Final dataset shape:", df_clean.shape)
print("Cleaned file saved successfully!")


import pandas as pd
import matplotlib.pyplot as plt

# Load cleaned dataset
df = pd.read_csv("credit_risk_cleaned.csv")

# 1. Basic statistical analysis
print("\n===== DESCRIPTIVE STATISTICS =====")
print(df.describe())

# 2. Loan status analysis
print("\n===== LOAN STATUS ANALYSIS =====")
print(df["loan_status"].value_counts())

default_rate = df["loan_status"].mean() * 100

print("Default Rate:", round(default_rate, 2), "%")

# 3. Default by loan grade
print("\n===== DEFAULT BY LOAN GRADE =====")

grade_analysis = df.groupby("loan_grade").agg(
    Total_Loans=("loan_status", "count"),
    Defaults=("loan_status", "sum"),
    Default_Rate=("loan_status", "mean")
)

grade_analysis["Default_Rate"] *= 100
print(grade_analysis.round(2))

# 4. Default by loan purpose
print("\n===== DEFAULT BY LOAN INTENT =====")

intent_analysis = df.groupby("loan_intent").agg(
    Total_Loans=("loan_status", "count"),
    Defaults=("loan_status", "sum"),
    Default_Rate=("loan_status", "mean")
)

intent_analysis["Default_Rate"] *= 100
print(intent_analysis.round(2))

# 5. Previous default history
print("\n===== PREVIOUS DEFAULT HISTORY =====")

history_analysis = df.groupby(
    "cb_person_default_on_file"
).agg(
    Total_Loans=("loan_status", "count"),
    Defaults=("loan_status", "sum"),
    Default_Rate=("loan_status", "mean")
)

history_analysis["Default_Rate"] *= 100
print(history_analysis.round(2))

# 6. Default by home ownership
print("\n===== HOME OWNERSHIP ANALYSIS =====")

home_analysis = df.groupby("person_home_ownership").agg(
    Total_Loans=("loan_status", "count"),
    Defaults=("loan_status", "sum"),
    Default_Rate=("loan_status", "mean")
)

home_analysis["Default_Rate"] *= 100
print(home_analysis.round(2))

# 7. Default by income group
df["income_group"] = pd.cut(
    df["person_income"],
    bins=[0, 30000, 60000, 100000, float("inf")],
    labels=["Low", "Medium", "High", "Very High"]
)

print("\n===== INCOME ANALYSIS =====")

print(
    df.groupby("income_group", observed=False)["loan_status"]
    .agg(["count", "sum", "mean"])
)

# 8. Default by loan-to-income ratio
df["loan_income_group"] = pd.cut(
    df["loan_percent_income"],
    bins=[0, 0.10, 0.20, 0.30, 1.0],
    labels=["Low", "Medium", "High", "Very High"],
    include_lowest=True
)

print("\n===== LOAN TO INCOME ANALYSIS =====")

print(
    df.groupby("loan_income_group", observed=False)["loan_status"]
    .agg(["count", "sum", "mean"])
)

# 9. Visualize loan grade default rate
grade_analysis["Default_Rate"].plot(
    kind="bar",
    title="Default Rate by Loan Grade",
    ylabel="Default Rate (%)",
    xlabel="Loan Grade"
)

plt.tight_layout()
plt.savefig("default_by_grade.png")
plt.show()

# 10. Save analysis summaries
grade_analysis.to_csv("grade_analysis.csv")
intent_analysis.to_csv("intent_analysis.csv")
history_analysis.to_csv("history_analysis.csv")
home_analysis.to_csv("home_analysis.csv")

print("\nEDA COMPLETED SUCCESSFULLY!")

print("\n===== DATA QUALITY VERIFICATION =====")

print("Age above 100:")
print(df[df["person_age"] > 100][
    ["person_age", "person_income", "loan_status"]
])

print("\nEmployment length greater than age:")
print(df[df["person_emp_length"] > df["person_age"]][
    ["person_age", "person_emp_length", "loan_status"]
])

print("\n===== FINAL EDA SUMMARY =====")
print("Total Records:", len(df))
print("Total Defaults:", df["loan_status"].sum())
print("Default Rate:", round(df["loan_status"].mean() * 100, 2))


# Handle unrealistic age records
df = df[df["person_age"] <= 100].copy()

# Handle employment length greater than age
df.loc[
    df["person_emp_length"] > df["person_age"],
    "person_emp_length"
] = None

# Fill invalid employment length using median
df["person_emp_length"] = df[
    "person_emp_length"
].fillna(df["person_emp_length"].median())

# Save final dataset
df.to_csv("credit_risk_final.csv", index=False)

print("FINAL DATASET:", df.shape)
print("Missing values:", df.isnull().sum().sum())
print("Final default rate:", round(df["loan_status"].mean()*100, 2))
