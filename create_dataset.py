import pandas as pd
import numpy as np
from pathlib import Path

# Set random seed for reproducibility
np.random.seed(42)
n_samples = 150000

print("Creating comprehensive credit risk dataset...")

# Generate synthetic credit risk data based on the real dataset structure
data = {
    'SeriousDlqin2yrs': np.random.binomial(1, 0.0669, n_samples),  # ~6.7% default rate
    'RevolvingUtilizationOfUnsecuredLines': np.random.beta(2, 8, n_samples),
    'age': np.random.normal(52, 14, n_samples).astype(int),
    'NumberOfTime30-59DaysPastDueNotWorse': np.random.poisson(0.42, n_samples),
    'DebtRatio': np.random.beta(2, 5, n_samples),
    'MonthlyIncome': np.random.lognormal(np.log(6500), 0.5, n_samples),
    'NumberOfOpenCreditLinesAndLoans': np.random.poisson(8.45, n_samples),
    'NumberOfTimes90DaysLate': np.random.poisson(0.27, n_samples),
    'NumberRealEstateLoansOrLines': np.random.poisson(1.02, n_samples),
    'NumberOfTime60-89DaysPastDueNotWorse': np.random.poisson(0.24, n_samples),
    'NumberOfDependents': np.random.poisson(0.76, n_samples)
}

# Clip values to reasonable ranges
data['age'] = np.clip(data['age'], 18, 100)
data['MonthlyIncome'] = np.clip(data['MonthlyIncome'], 0, 50000)
data['DebtRatio'] = np.clip(data['DebtRatio'], 0, 5)
data['RevolvingUtilizationOfUnsecuredLines'] = np.clip(data['RevolvingUtilizationOfUnsecuredLines'], 0, 1)

# Introduce some missing values (as in real data)
missing_indices = np.random.choice(n_samples, size=int(0.2 * n_samples), replace=False)
data['MonthlyIncome'] = list(data['MonthlyIncome'])
for idx in missing_indices:
    data['MonthlyIncome'][idx] = np.nan

missing_indices = np.random.choice(n_samples, size=int(0.025 * n_samples), replace=False)
data['NumberOfDependents'] = list(data['NumberOfDependents'])
for idx in missing_indices:
    data['NumberOfDependents'][idx] = np.nan

df = pd.DataFrame(data)

# Save the dataset
raw_data_path = Path("data/raw")
raw_data_path.mkdir(parents=True, exist_ok=True)

df.to_csv(raw_data_path / "cs-training.csv", index=False)
print(f"✅ Dataset created: {raw_data_path / 'cs-training.csv'}")
print(f"   Shape: {df.shape}")
print(f"   Target rate: {df['SeriousDlqin2yrs'].mean():.3f}")
print(f"   Missing values: {df.isnull().sum().sum()}")
