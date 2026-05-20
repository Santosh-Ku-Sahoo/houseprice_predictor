import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import joblib
import warnings

warnings.filterwarnings('ignore')

print("reading data...")
df = pd.read_csv('house_data.csv')

print(df.head())

# corr heatmap
plt.figure(figsize=(8, 6))
num_cols = df.select_dtypes(include=['int64', 'float64']).columns
sns.heatmap(df[num_cols].corr(), annot=True, cmap='coolwarm', fmt=".2f")
plt.title("Correlation")
plt.tight_layout()
plt.savefig('heatmap.png')
print("saved heatmap to heatmap.png")

X = df.drop('price', axis=1)
y = df['price']

num_feats = ['area', 'bedrooms', 'bathrooms', 'age']
cat_feats = ['location']

num_tf = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler())
])

cat_tf = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('onehot', OneHotEncoder(handle_unknown='ignore'))
])

preproc = ColumnTransformer(
    transformers=[
        ('num', num_tf, num_feats),
        ('cat', cat_tf, cat_feats)
    ])

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

models = {
    "lr": LinearRegression(),
    "dt": DecisionTreeRegressor(random_state=42),
    "rf": RandomForestRegressor(n_estimators=100, random_state=42)
}

best_r2 = -float('inf')
best_mod = None
best_name = ""

for name, reg in models.items():
    pipe = Pipeline(steps=[
        ('preprocessor', preproc),
        ('regressor', reg)
    ])
    
    pipe.fit(X_train, y_train)
    preds = pipe.predict(X_test)
    
    mae = mean_absolute_error(y_test, preds)
    mse = mean_squared_error(y_test, preds)
    r2 = r2_score(y_test, preds)
    
    print(f"[{name}] MAE: {mae:.2f}, MSE: {mse:.2f}, R2: {r2:.2f}")
    
    if r2 > best_r2:
        best_r2 = r2
        best_mod = pipe
        best_name = name

print(f"\nbest model is {best_name} with r2 {best_r2:.2f}")

# test predicting
preds_best = best_mod.predict(X_test)
res = pd.DataFrame({'actual': y_test.values, 'predicted': preds_best})
print("\nsample preds:")
print(res.head())

joblib.dump(best_mod, 'house_price_model.pkl')
print("saved model as house_price_model.pkl")
