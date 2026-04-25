import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
print(os.getcwd())

# ================= LOAD DATA =================
df = pd.read_csv(r"C:/Users/Vaibhav Kulkarni/Desktop/project.py/social_media_health_extended_big (1).csv")

# ================= CLEANING =================
df = df.drop_duplicates()

def clean_number(x):
    x = str(x)

    if x.strip() == "" or x.lower() in ["n/a", "na", "none", "unknown"]:
        return np.nan

    cleaned = ""
    for ch in x:
        if ch.isdigit() or ch == ".":
            cleaned += ch
        else:
            cleaned += " "

    parts = cleaned.split()
    return float(parts[0]) if parts else np.nan


cols_to_clean = ["daily_social_hours", "sleep_hours_avg", "screen_time_before_sleep"]

for col in cols_to_clean:
    df[col] = df[col].apply(clean_number)

# Numeric conversion
num_cols = [
    "daily_social_hours", "sleep_hours_avg", "anxiety_score", "happiness_score",
    "total_phone_usage_hours", "stress_score", "study_hours", "work_hours",
    "eye_strain_score", "mood_score", "exercise_minutes_per_week"
]

for col in num_cols:
    df[col] = pd.to_numeric(df[col], errors="coerce")

# Remove impossible values
df.loc[df["daily_social_hours"] > 24, "daily_social_hours"] = np.nan
df.loc[df["sleep_hours_avg"] > 24, "sleep_hours_avg"] = np.nan
df.loc[df["total_phone_usage_hours"] > 24, "total_phone_usage_hours"] = np.nan

# Fill missing values
for col in num_cols:
    df[col] = df[col].fillna(df[col].median())

# Fix categorical data
df["gender"] = df["gender"].astype(str).str.strip().str.capitalize()
df.loc[df["gender"].isin(["", "Nan"]), "gender"] = "Unknown"

df["primary_platform"] = df["primary_platform"].astype(str).str.strip().str.capitalize()
df.loc[df["primary_platform"].isin(["", "Nan"]), "primary_platform"] = "Unknown"

# Save cleaned file
df.to_csv("cleaned_data.csv", index=False)

# ================= VISUALIZATION =================

# Histogram
plt.hist(df["daily_social_hours"], bins=15)
plt.xlabel("Daily Social Media Hours")
plt.ylabel("Count")
plt.title("Histogram of Daily Social Media Use")
plt.show()

# Scatter
plt.scatter(df["daily_social_hours"], df["anxiety_score"])
plt.xlabel("Daily Social Media Hours")
plt.ylabel("Anxiety Score")
plt.title("Social Media vs Anxiety")
plt.show()

# Age group analysis
df['age_group'] = pd.cut(df['age'],
                        bins=[0, 18, 25, 35, 50, 100],
                        labels=['<18', '18-25', '25-35', '35-50', '50+'])

mean_happiness = df.groupby("age_group")["happiness_score"].mean()

plt.bar(mean_happiness.index.astype(str), mean_happiness)
plt.xlabel("Age Group")
plt.ylabel("Mean Happiness")
plt.title("Happiness by Age Group")
plt.show()

# Pie chart
df["primary_platform"].value_counts().plot(kind="pie", autopct="%1.1f%%")
plt.title("Platform Distribution")
plt.ylabel("")
plt.show()

# ================= CORRELATION =================
print("\nCorrelation Matrix:")
print(df.corr(numeric_only=True))

# ================= USER INPUT SYSTEM =================
print("\n--- User Health Assessment ---")

age = int(input("Enter your age: "))
sleep = float(input("Sleep hours: "))
screen_time = float(input("Screen time: "))
social = float(input("Social media hours: "))
stress = float(input("Stress (0-10): "))
anxiety = float(input("Anxiety (0-10): "))

# Predictions
predicted_stress = min(max((screen_time*0.8) + ((8-sleep)*1.2) + (social*0.5), 0), 10)
predicted_anxiety = min(max((predicted_stress*0.6) + (social*0.4), 0), 10)
predicted_eye = min(max((screen_time*8) + (social*2), 0), 100)

print("\nPredicted Stress:", predicted_stress)
print("Predicted Anxiety:", predicted_anxiety)
print("Predicted Eye Strain:", predicted_eye)

# ================= FINAL SCORE =================
score = 0
if 6 <= sleep <= 9: score += 1
if screen_time <= 6: score += 1
if social <= 4: score += 1
if stress <= 5: score += 1
if anxiety <= 4.5: score += 1

print("\nFinal Score:", score)

if score <= 2:
    print("Unhealthy Lifestyle")
elif score == 3:
    print("Average Lifestyle")
else:
    print("Healthy Lifestyle")

# ================= EXTRA CORRELATIONS =================
print("\nEye Strain vs Screen Time:", df["eye_strain_score"].corr(df["total_phone_usage_hours"]))
print("Anxiety vs Sleep:", df["anxiety_score"].corr(df["sleep_hours_avg"]))