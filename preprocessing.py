import pandas as pd
import numpy as np
import ast
import os
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer

# Create output folder
output_dir = "preprocessed_data"
os.makedirs(output_dir, exist_ok=True)

# 1. LOAD & CLEAN

print("Loading data...")
df = pd.read_csv("product_recommendation_data.csv")

# Drop unwanted columns
df = df.loc[:, ~df.columns.str.contains('^Unnamed')]

# Drop Product_ID (no predictive value)
if 'Product_ID' in df.columns:
    df = df.drop(columns=['Product_ID'])

# 2. FEATURE ENGINEERING

print("Engineering features...")

# A. Convert Similar_Product_List -> count
def parse_list_and_count(item):
    if pd.isna(item): return 0
    if isinstance(item, str):
        try:
            return len(ast.literal_eval(item))
        except:
            return 0
    return 0

df['Similar_Product_Count'] = df['Similar_Product_List'].apply(parse_list_and_count)
df = df.drop(columns=['Similar_Product_List'])

# B. Interaction features
df['Rating_Difference'] = df['Product_Rating'] - df['Average_Rating_of_Similar_Products']
df['Price_to_Rating_Ratio'] = df['Price'] / (df['Product_Rating'] + 0.1)
df['Sentiment_x_Rating'] = df['Customer_Review_Sentiment_Score'] * df['Product_Rating']

# 3. REMOVE MULTICOLLINEAR FEATURES (VIF FIX)

print("Removing collinear features...")

df = df.drop(columns=['Product_Rating', 'Average_Rating_of_Similar_Products'])

# 4. FEATURE SELECTION 

print("Selecting important features...")

target = 'Probability_of_Recommendation'

# Identify categorical columns to preserve them
categorical_cols = df.select_dtypes(exclude=np.number).columns.tolist()

# Perform correlation check only on numerical data
corr = df.corr(numeric_only=True)
importance = corr[target].abs()
selected_num_features = importance[importance > 0.01].index.tolist()

# Combine selected numerical features with ALL categorical features
selected_features = selected_num_features + categorical_cols

# Ensure target is included if not already
if target not in selected_features:
    selected_features.append(target)

df = df[selected_features]

# 5. TRAIN - VALIDATION - TEST SPLIT

print("Splitting dataset...")

X = df.drop(columns=[target])
y = df[target]

# 70 / 15 / 15 split
X_temp, X_test, y_temp, y_test = train_test_split(X, y, test_size=0.15, random_state=42)
X_train, X_val, y_train, y_val = train_test_split(X_temp, y_temp, test_size=0.1765, random_state=42)

# 6. SCALING & ENCODING

print("Applying scaling and encoding...")

numerical_features = X_train.select_dtypes(include=np.number).columns.tolist()
categorical_features = X_train.select_dtypes(exclude=np.number).columns.tolist()

preprocessor = ColumnTransformer(
    transformers=[
        ('num', StandardScaler(), numerical_features),
        ('cat', OneHotEncoder(drop='first', sparse_output=False, handle_unknown='ignore'), categorical_features)
    ]
)

# Fit on train only
X_train_processed = preprocessor.fit_transform(X_train)
X_val_processed = preprocessor.transform(X_val)
X_test_processed = preprocessor.transform(X_test)

# Get feature names
cat_encoder = preprocessor.named_transformers_['cat']
encoded_cat_cols = cat_encoder.get_feature_names_out(categorical_features)

all_feature_names = numerical_features + list(encoded_cat_cols)

# Convert to DataFrames
X_train_final = pd.DataFrame(X_train_processed, columns=all_feature_names, index=X_train.index)
X_val_final = pd.DataFrame(X_val_processed, columns=all_feature_names, index=X_val.index)
X_test_final = pd.DataFrame(X_test_processed, columns=all_feature_names, index=X_test.index)

# 7. SAVE FILES

print("Saving processed data...")

X_train_final.to_csv(os.path.join(output_dir, "X_train.csv"), index=False)
X_val_final.to_csv(os.path.join(output_dir, "X_val.csv"), index=False)
X_test_final.to_csv(os.path.join(output_dir, "X_test.csv"), index=False)

y_train.to_csv(os.path.join(output_dir, "y_train.csv"), index=False)
y_val.to_csv(os.path.join(output_dir, "y_val.csv"), index=False)
y_test.to_csv(os.path.join(output_dir, "y_test.csv"), index=False)

# 8. FINAL SUMMARY

print("\n PREPROCESSING COMPLETE")
print(f"Train: {X_train_final.shape}")
print(f"Validation: {X_val_final.shape}")
print(f"Test: {X_test_final.shape}")
print(f"Total Features for Model: {X_train_final.shape[1]}")