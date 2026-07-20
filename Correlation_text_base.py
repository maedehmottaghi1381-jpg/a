from ucimlrepo import fetch_ucirepo
import pandas as pd
import numpy as np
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
print(f"Dataset shape: {df.shape}\n")

# ============================================
# 2. CONVERT CATEGORICAL TO NUMERIC
# ============================================
for col in df.columns:
    if df[col].dtype == 'object':
        unique_vals = df[col].dropna().unique()
        
        if set(unique_vals).issubset({'Yes', 'No', 'yes', 'no', 'YES', 'NO'}):
            df[col] = df[col].map({'Yes': 1, 'No': 0, 'yes': 1, 'no': 0, 'YES': 1, 'NO': 0})
        
        elif set(unique_vals).issubset({'Male', 'Female', 'male', 'female'}):
            df[col] = df[col].map({'Male': 1, 'Female': 0, 'male': 1, 'female': 0})

# ============================================
# 3. KEEP ONLY NUMERIC COLUMNS
# ============================================
df_numeric = df.select_dtypes(include=[np.number])
print(f"Numeric columns: {df_numeric.shape[1]}")

# Handle missing values
df_numeric = df_numeric.fillna(df_numeric.mean())

# ============================================
# 4. CORRELATION MATRIX
# ============================================
corr_matrix = df_numeric.corr()

# ============================================
# 5. GET ALL CORRELATION PAIRS (Upper Triangle)
# ============================================
upper = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
corr_pairs = upper.stack().sort_values(ascending=False)

# Remove self-correlations
corr_pairs = corr_pairs[corr_pairs < 1.0]

# ============================================
# 6. DISPLAY TOP 20 CORRELATIONS
# ============================================
print("\n" + "="*70)
print("TOP 20 STRONGEST CORRELATIONS")
print("="*70)

for i, ((col1, col2), value) in enumerate(corr_pairs.head(20).items(), 1):
    print(f"{i:2}. {col1:20} <-> {col2:20} : {value:.4f}")

# ============================================
# 7. CORRELATIONS BY STRENGTH CATEGORY
# ============================================
print("\n" + "="*70)
print("CORRELATIONS BY STRENGTH CATEGORY")
print("="*70)

very_strong = corr_pairs[corr_pairs > 0.8]
strong = corr_pairs[(corr_pairs > 0.6) & (corr_pairs <= 0.8)]
moderate = corr_pairs[(corr_pairs > 0.4) & (corr_pairs <= 0.6)]
weak = corr_pairs[(corr_pairs > 0.2) & (corr_pairs <= 0.4)]
very_weak = corr_pairs[corr_pairs <= 0.2]

print(f"Very Strong (> 0.8)  : {len(very_strong):3} pairs")
print(f"Strong (0.6 - 0.8)   : {len(strong):3} pairs")
print(f"Moderate (0.4 - 0.6) : {len(moderate):3} pairs")
print(f"Weak (0.2 - 0.4)     : {len(weak):3} pairs")
print(f"Very Weak (<= 0.2)   : {len(very_weak):3} pairs")

# ============================================
# 8. SHOW VERY STRONG CORRELATIONS (> 0.8)
# ============================================
if len(very_strong) > 0:
    print("\n" + "="*70)
    print("VERY STRONG CORRELATIONS (> 0.8)")
    print("="*70)
    for (col1, col2), value in very_strong.items():
        print(f"  {col1:20} <-> {col2:20} : {value:.4f}")

# ============================================
# 9. CORRELATION WITH TARGET (Class/ASD)
# ============================================
target_cols = [col for col in corr_matrix.columns if 'class' in col.lower() or 'asd' in col.lower()]

if target_cols:
    target = target_cols[0]
    target_corr = corr_matrix[target].drop(target).sort_values(ascending=False)
    
    print("\n" + "="*70)
    print(f"CORRELATION WITH TARGET: {target}")
    print("="*70)
    
    print("\n🔹 Top 10 Features Most Correlated with Target:")
    for col, val in target_corr.head(10).items():
        print(f"  {col:20} : {val:.4f}")
    
    print("\n🔹 Bottom 10 Features Least Correlated with Target:")
    for col, val in target_corr.tail(10).items():
        print(f"  {col:20} : {val:.4f}")

# ============================================
# 10. EXPORT TO CSV
# ============================================
corr_df = pd.DataFrame({
    'Feature_1': [x[0] for x in corr_pairs.index],
    'Feature_2': [x[1] for x in corr_pairs.index],
    'Correlation': corr_pairs.values
})
corr_df.to_csv('autism_correlations_non_visual.csv', index=False)

print("\n" + "="*70)
print("✅ Results saved to 'autism_correlations_non_visual.csv'")
print("="*70)

# ============================================
# 11. SUMMARY STATISTICS
# ============================================
print("\n" + "="*70)
print("SUMMARY STATISTICS")
print("="*70)

print(f"\nTotal correlation pairs analyzed: {len(corr_pairs)}")
print(f"Highest correlation: {corr_pairs.max():.4f}")
print(f"Lowest correlation:  {corr_pairs.min():.4f}")
print(f"Mean correlation:    {corr_pairs.mean():.4f}")
print(f"Median correlation:  {corr_pairs.median():.4f}")
print(f"Standard deviation:  {corr_pairs.std():.4f}")

# Most correlated feature pair
top_pair = corr_pairs.head(1)
for (col1, col2), val in top_pair.items():
    print(f"\n🏆 Most correlated pair: {col1} <-> {col2} ({val:.4f})")