from ucimlrepo import fetch_ucirepo
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

# ============================================
# 1. LOAD DATASET
# ============================================
print("Loading autism dataset...")
autism_screening_adult = fetch_ucirepo(id=426)

X = autism_screening_adult.data.features
y = autism_screening_adult.data.targets

df = pd.concat([X, y], axis=1)
print(f"Dataset shape: {df.shape}")

# ============================================
# 2. CONVERT CATEGORICAL TO NUMERIC
# ============================================
print("\nConverting categorical columns...")

for col in df.columns:
    if df[col].dtype == 'object':
        unique_vals = df[col].dropna().unique()
        
        # Convert Yes/No to 1/0
        if set(unique_vals).issubset({'Yes', 'No', 'yes', 'no', 'YES', 'NO'}):
            df[col] = df[col].map({'Yes': 1, 'No': 0, 'yes': 1, 'no': 0, 'YES': 1, 'NO': 0})
        
        # Convert Male/Female to 1/0
        elif set(unique_vals).issubset({'Male', 'Female', 'male', 'female'}):
            df[col] = df[col].map({'Male': 1, 'Female': 0, 'male': 1, 'female': 0})

# ============================================
# 3. KEEP ONLY NUMERIC COLUMNS
# ============================================
df_numeric = df.select_dtypes(include=[np.number])
print(f"Numeric columns: {df_numeric.shape[1]}")

# ============================================
# 4. HANDLE MISSING VALUES
# ============================================
print("\nChecking for missing values...")
missing_cols = df_numeric.isnull().sum()
if missing_cols.sum() > 0:
    print(f"Missing values found in {missing_cols[missing_cols>0].shape[0]} columns")
    df_numeric = df_numeric.fillna(df_numeric.mean())
    print("Missing values filled with column means")
else:
    print("No missing values found")

# ============================================
# 5. CORRELATION MATRIX
# ============================================
print("\nCalculating correlation matrix...")
corr_matrix = df_numeric.corr()

# ============================================
# 6. FIND STRONGEST CORRELATIONS
# ============================================
print("\n" + "="*60)
print("TOP 10 STRONGEST CORRELATIONS")
print("="*60)

# Get upper triangle of correlation matrix
upper = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))

# Stack and sort
corr_pairs = upper.stack().sort_values(ascending=False)

# Display top 10 (excluding self-correlations)
count = 0
for (col1, col2), value in corr_pairs.items():
    if value < 1.0 and count < 10:
        print(f"{count+1}. {col1} <-> {col2} : {value:.4f}")
        count += 1

# ============================================
# 7. STRONG CORRELATIONS (> 0.7)
# ============================================
strong_corr = corr_pairs[corr_pairs > 0.7]
strong_corr = strong_corr[strong_corr < 1.0]

print(f"\nNumber of strong correlations (>0.7): {len(strong_corr)}")
if len(strong_corr) > 0:
    print("\nStrong correlation pairs:")
    for (col1, col2), value in strong_corr.items():
        print(f"  {col1} <-> {col2} : {value:.4f}")

# ============================================
# 8. CORRELATION WITH TARGET
# ============================================
print("\n" + "="*60)
print("CORRELATION WITH TARGET (Class/ASD)")
print("="*60)

target_cols = [col for col in corr_matrix.columns if 'class' in col.lower() or 'asd' in col.lower()]

if target_cols:
    target = target_cols[0]
    target_corr = corr_matrix[target].drop(target).sort_values(ascending=False)
    
    print(f"\nTarget variable: {target}")
    print("\nTop 5 features most correlated with target:")
    for col, val in target_corr.head(5).items():
        print(f"  {col}: {val:.4f}")
    
    print("\nBottom 5 features least correlated with target:")
    for col, val in target_corr.tail(5).items():
        print(f"  {col}: {val:.4f}")
else:
    print("\nNo target column found. Available columns:")
    print(list(corr_matrix.columns))

# ============================================
# 9. VISUALIZATION
# ============================================
print("\nGenerating heatmap...")

# Show top 15 features if dataset has many columns
if df_numeric.shape[1] > 15:
    top_features = corr_matrix.sum().abs().sort_values(ascending=False).head(15).index
    corr_subset = corr_matrix.loc[top_features, top_features]
    plt.figure(figsize=(12, 10))
    sns.heatmap(corr_subset, annot=True, fmt='.2f', cmap='coolwarm', 
                center=0, linewidths=0.5, square=True)
    plt.title('Correlation Heatmap - Top 15 Features')
    plt.tight_layout()
    plt.show()
else:
    plt.figure(figsize=(14, 12))
    sns.heatmap(corr_matrix, annot=True, fmt='.2f', cmap='coolwarm', 
                center=0, linewidths=0.5)
    plt.title('Correlation Heatmap - All Features')
    plt.tight_layout()
    plt.show()

# ============================================
# 10. EXPORT RESULTS
# ============================================
corr_df = pd.DataFrame({
    'Feature_1': [x[0] for x in corr_pairs.index],
    'Feature_2': [x[1] for x in corr_pairs.index],
    'Correlation': corr_pairs.values
})
corr_df = corr_df[corr_df['Correlation'] < 1.0]
corr_df = corr_df.sort_values('Correlation', ascending=False)

corr_df.to_csv('autism_correlation_results.csv', index=False)
print("\nResults saved to 'autism_correlation_results.csv'")

print("\n" + "="*60)
print("ANALYSIS COMPLETE!")
print("="*60)