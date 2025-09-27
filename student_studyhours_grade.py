import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# ======================================================================
# 1. DATA LOADING AND INITIAL CLEANING (Focus on Model Variables)
# ======================================================================

# Load the dataset (Ensure your file is in the correct directory)
file_path = 'student_performance.csv'
try:
    df = pd.read_csv(file_path)
    original_rows = len(df)
except FileNotFoundError:
    print("Error: 'student_performance.csv' not found. Cannot proceed.")
    exit()

print("Original dataset shape:", df.shape)

# Define the columns for the Linear Regression Model
# *** UPDATED COLUMN NAMES ***
FEATURE_COL = 'weekly_self_study_hours' # The independent variable (X)
TARGET_COL = 'total_score'            # The dependent variable (Y)

# Create a cleaned DataFrame copy, selecting only the necessary columns
try:
    df_clean = df[[FEATURE_COL, TARGET_COL]].copy()
except KeyError as e:
    print(f"\nFATAL ERROR: Column {e} not found in the dataset.")
    print("Please check your CSV file for the exact column names.")
    print(f"Available columns are: {df.columns.tolist()}")
    exit()


# Rename columns for clarity in the model
df_clean.columns = ['Hours_Studied', 'Final_Score']

# --- Essential Cleaning for the Model ---
# Drop rows where EITHER of the two columns is missing (Listwise Deletion)
df_clean.dropna(inplace=True)

# Ensure data types are numeric and drop any rows that couldn't convert
df_clean['Hours_Studied'] = pd.to_numeric(df_clean['Hours_Studied'], errors='coerce')
df_clean['Final_Score'] = pd.to_numeric(df_clean['Final_Score'], errors='coerce')
df_clean.dropna(inplace=True)

# --- Range Validation (Simple Capping for Extremes) ---
# Cap scores at 0-100 (assuming total_score is out of 100)
df_clean.loc[df_clean['Final_Score'] < 0, 'Final_Score'] = 0
df_clean.loc[df_clean['Final_Score'] > 100, 'Final_Score'] = 100

# Cap study hours (assuming maximum realistic study hours per week is 60)
df_clean.loc[df_clean['Hours_Studied'] < 0, 'Hours_Studied'] = 0
df_clean.loc[df_clean['Hours_Studied'] > 60, 'Hours_Studied'] = 60

# --- Final Data Size Check ---
cleaned_rows = len(df_clean)
print(f"Final rows used for the model (After Cleaning): {cleaned_rows}")
print(f"Total rows dropped during cleaning: {original_rows - cleaned_rows}")
print("----------------------------------------------------------------------")


# Separate the features (X) and the target (Y) arrays for calculation
X = df_clean['Hours_Studied'].values
Y = df_clean['Final_Score'].values


# ======================================================================
# 2. MODEL CALCULATION (Ordinary Least Squares - OLS)
# ======================================================================

# Calculate the mean of X and Y
mean_x = np.mean(X)
mean_y = np.mean(Y)

# Calculate the Slope (m) and the Intercept (c)
numerator = np.sum((X - mean_x) * (Y - mean_y))
denominator = np.sum((X - mean_x)**2)

m = numerator / denominator  # Slope
c = mean_y - (m * mean_x)    # Intercept

print(f"LINEAR REGRESSION MODEL: Y = m*X + c")
print(f"Slope (m) calculated: {m:.2f}")
print(f"Intercept (c) calculated: {c:.2f}")
print("----------------------------------------------------------------------")


# ======================================================================
# 3. PREDICTION FUNCTION
# ======================================================================

def predict_score(hours_studied, slope, intercept):
    """Predicts the final score using the derived linear model (Y = mX + c)."""
    predicted_score = (slope * hours_studied) + intercept
    return np.clip(predicted_score, 0, 100)

# Example Prediction
new_study_time = 15.0 # Example: a student studies 15 hours per week
predicted_score = predict_score(new_study_time, m, c)

print(f"PREDICTIVE TOOL RESULT:")
print(f"Input: Self-Study time of {new_study_time} hours/week")
print(f"Predicted Total Score: **{predicted_score:.2f}**")
print("----------------------------------------------------------------------")


# ======================================================================
# 4. VISUALIZATION
# ======================================================================

# Generating the predicted Y values for the regression line
Y_pred = m * X + c

# Plotting the data points and the regression line
plt.figure(figsize=(10, 6))

# Plot the actual data points
plt.scatter(X, Y, color='#1f77b4', label=f'Actual Data Points ({cleaned_rows} students)', alpha=0.6)

# Plot the calculated regression line
plt.plot(X, Y_pred, color='red',
         label=f'Regression Line: Score = {m:.2f}*Hours + {c:.2f}', linewidth=2.5)

plt.title('Impact of Weekly Self-Study Hours on Total Score')
plt.xlabel('Weekly Self-Study Hours (X)')
plt.ylabel('Total Score (Y)')
plt.grid(True, linestyle='--', alpha=0.6)

# *** LEGEND FIX APPLIED HERE ***
# Using 'upper left' to resolve the UserWarning about slow calculation with loc="best"
plt.legend(loc='upper left')

plt.show()

print("\nScript completed successfully. The cleaned data and model results are visualized.")