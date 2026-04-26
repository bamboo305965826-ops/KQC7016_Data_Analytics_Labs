# Lab 2 - Exploratory Data Analysis (EDA)
# Course: KQC7016 Data Analytics
# Dataset: WorldEnergy.csv

import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path


# ==========================================================
# 1. Read the dataset
# ==========================================================

BASE_DIR = Path(__file__).resolve().parent
csv_path = BASE_DIR / "WorldEnergy.csv"

df = pd.read_csv(csv_path)

print("\n===== Basic Dataset Information =====")
print("Dataset shape:", df.shape)

print("\n===== First 5 Rows =====")
print(df.head())

print("\n===== Column Names =====")
print(df.columns.tolist())

print("\n===== Data Types =====")
print(df.info())

print("\n===== Missing Values: Top 20 =====")
print(df.isnull().sum().sort_values(ascending=False).head(20))


# ==========================================================
# 2. Select useful columns for EDA
# ==========================================================

selected_columns = [
    "country",
    "year",
    "electricity_generation",
    "renewables_share_elec",
    "fossil_share_elec",
    "carbon_intensity_elec",
    "per_capita_electricity"
]

missing_columns = [col for col in selected_columns if col not in df.columns]

if missing_columns:
    print("\nThese columns are missing:")
    print(missing_columns)
    raise ValueError("Some selected columns do not exist in the dataset.")

energy = df[selected_columns].copy()


# ==========================================================
# 3. Select Southeast Asian countries and years
# ==========================================================

country_keywords = [
    "Malaysia",
    "Indonesia",
    "Thailand",
    "Vietnam",
    "Philippines",
    "Singapore"
]

pattern = "|".join(country_keywords)

energy = energy[
    energy["country"].astype(str).str.contains(pattern, case=False, na=False)
].copy()

# Clean country names, for example remove "(Ember)"
energy["country_clean"] = energy["country"].str.replace(r"\s*\(.*?\)", "", regex=True)

# Convert year to numeric
energy["year"] = pd.to_numeric(energy["year"], errors="coerce")

# Select years from 2000 to 2024
energy = energy[
    (energy["year"] >= 2000) &
    (energy["year"] <= 2024)
].copy()


# ==========================================================
# 4. Convert selected columns to numeric values
# ==========================================================

numeric_columns = [
    "electricity_generation",
    "renewables_share_elec",
    "fossil_share_elec",
    "carbon_intensity_elec",
    "per_capita_electricity"
]

for col in numeric_columns:
    energy[col] = pd.to_numeric(energy[col], errors="coerce")


print("\n===== Selected Data Preview =====")
print(energy.head())

print("\n===== Selected Data Shape =====")
print(energy.shape)

print("\n===== Missing Values in Selected Data =====")
print(energy.isnull().sum())


# ==========================================================
# 5. Clean missing values
# ==========================================================

energy_clean = energy.dropna()

print("\n===== Data Shape After Cleaning =====")
print(energy_clean.shape)


# ==========================================================
# 6. Descriptive statistics
# ==========================================================

print("\n===== Descriptive Statistics =====")
descriptive_stats = energy_clean[numeric_columns].describe()
print(descriptive_stats)

print("\n===== Group Summary by Country =====")
group_summary = energy_clean.groupby("country_clean")[numeric_columns].mean()
print(group_summary)


# ==========================================================
# 7. Correlation analysis
# ==========================================================

print("\n===== Correlation Matrix =====")
corr = energy_clean[numeric_columns].corr()
print(corr)


# ==========================================================
# 8. Create output folders
# ==========================================================

figures_dir = BASE_DIR / "figures"
figures_dir.mkdir(exist_ok=True)

outputs_dir = BASE_DIR / "outputs"
outputs_dir.mkdir(exist_ok=True)

# Save summary tables
descriptive_stats.to_csv(outputs_dir / "lab2_descriptive_statistics.csv")
group_summary.to_csv(outputs_dir / "lab2_group_summary_by_country.csv")
corr.to_csv(outputs_dir / "lab2_correlation_matrix.csv")


# ==========================================================
# Figure 1: Renewable electricity share trend
# ==========================================================

plt.figure(figsize=(10, 6))

for country in energy_clean["country_clean"].unique():
    temp = energy_clean[energy_clean["country_clean"] == country]
    plt.plot(
        temp["year"],
        temp["renewables_share_elec"],
        marker="o",
        label=country
    )

plt.title("Renewable Share of Electricity by Country (2000–2024)")
plt.xlabel("Year")
plt.ylabel("Renewable Share of Electricity (%)")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig(figures_dir / "lab2_renewable_share_trend.png")
plt.close()


# ==========================================================
# Figure 2: Fossil fuel electricity share trend
# ==========================================================

plt.figure(figsize=(10, 6))

for country in energy_clean["country_clean"].unique():
    temp = energy_clean[energy_clean["country_clean"] == country]
    plt.plot(
        temp["year"],
        temp["fossil_share_elec"],
        marker="o",
        label=country
    )

plt.title("Fossil Fuel Share of Electricity by Country (2000–2024)")
plt.xlabel("Year")
plt.ylabel("Fossil Fuel Share of Electricity (%)")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig(figures_dir / "lab2_fossil_share_trend.png")
plt.close()


# ==========================================================
# Figure 3: Carbon intensity trend
# ==========================================================

plt.figure(figsize=(10, 6))

for country in energy_clean["country_clean"].unique():
    temp = energy_clean[energy_clean["country_clean"] == country]
    plt.plot(
        temp["year"],
        temp["carbon_intensity_elec"],
        marker="o",
        label=country
    )

plt.title("Carbon Intensity of Electricity by Country (2000–2024)")
plt.xlabel("Year")
plt.ylabel("Carbon Intensity of Electricity")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig(figures_dir / "lab2_carbon_intensity_trend.png")
plt.close()


# ==========================================================
# Figure 4: Boxplot of renewable electricity share
# ==========================================================

plt.figure(figsize=(10, 6))

energy_clean.boxplot(
    column="renewables_share_elec",
    by="country_clean",
    grid=False
)

plt.title("Distribution of Renewable Electricity Share by Country")
plt.suptitle("")
plt.xlabel("Country")
plt.ylabel("Renewable Share of Electricity (%)")
plt.xticks(rotation=30)
plt.tight_layout()
plt.savefig(figures_dir / "lab2_renewable_share_boxplot.png")
plt.close()


# ==========================================================
# Figure 5: Correlation matrix heatmap
# ==========================================================

plt.figure(figsize=(8, 6))

plt.imshow(corr, aspect="auto")
plt.colorbar(label="Correlation")

plt.xticks(
    range(len(corr.columns)),
    corr.columns,
    rotation=45,
    ha="right"
)

plt.yticks(
    range(len(corr.index)),
    corr.index
)

for i in range(len(corr.index)):
    for j in range(len(corr.columns)):
        plt.text(
            j,
            i,
            round(corr.iloc[i, j], 2),
            ha="center",
            va="center"
        )

plt.title("Correlation Matrix of Selected Energy Variables")
plt.tight_layout()
plt.savefig(figures_dir / "lab2_correlation_matrix.png")
plt.close()


# ==========================================================
# 9. Final message
# ==========================================================

print("\nLab2 EDA completed successfully.")
print("Figures are saved in the 'figures' folder.")
print("Summary tables are saved in the 'outputs' folder.")