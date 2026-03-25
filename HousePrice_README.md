# House Price Prediction — 8-Model Regression Benchmark

A comprehensive machine learning project that predicts residential property prices by training, evaluating, and benchmarking **8 regression models** side by side. Includes outlier handling, feature engineering, full EDA, and residual analysis for every model.

---

## Problem Statement

Accurately pricing residential properties is critical for buyers, sellers, and real estate platforms. This project builds and compares multiple machine learning models to determine which algorithm best predicts house prices from property features — providing a data-driven alternative to subjective valuations.

---

## Dataset

- **Source:** `Housing.csv` — residential property sales data
- **Features include:**
  - `area` — total property area (sq ft)
  - `bedrooms`, `bathrooms`, `stories`, `parking` — property specifications
  - `mainroad`, `guestroom`, `basement`, `hotwaterheating` — amenities (yes/no)
  - `airconditioning`, `prefarea` — comfort features (yes/no)
  - `furnishingstatus` — furnished / semi-furnished / unfurnished
- **Target:** `price` — residential property selling price

---

## Pipeline

```
Load Data → EDA → Outlier Removal → Visualisation
→ Feature Engineering → Scaling → Train 8 Models
→ Evaluate All → Compare → Select Best
```

---

## Exploratory Data Analysis

- Checked for duplicates and missing values — clean dataset confirmed
- Computed correlation matrix across all features
- **Visualisations produced:**
  - Bar plots: bedrooms/bathrooms by furnishing status and amenities
  - Box plots: price by furnishing status and air conditioning
  - KDE plots: distribution of bedrooms, bathrooms, stories, parking
  - Correlation heatmap
  - Scatter plot: price vs area by furnishing status

---

## Data Preprocessing

### Outlier Removal (IQR Method)
```python
Q1 = df.price.quantile(0.25)
Q3 = df.price.quantile(0.75)
IQR = Q3 - Q1
df = df[(df.price >= Q1 - 1.5*IQR) & (df.price <= Q3 + 1.5*IQR)]
```
Applied to both `price` and `area` columns to remove extreme values.

### Feature Engineering
```python
# One-hot encode all categorical features
status = pd.get_dummies(data[['furnishingstatus', 'mainroad', 'guestroom',
                               'basement', 'hotwaterheating', 'airconditioning',
                               'prefarea']], drop_first=True)
```

### Feature Scaling
```python
scaler = MinMaxScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
```

---

## 8 Models Trained & Compared

| Model | Type | Key Strength |
|---|---|---|
| Random Forest Regressor | Ensemble | Reduces overfitting via averaging |
| Gradient Boosting Regressor | Boosting | Sequential error correction |
| XGBoost | Boosting | Highly optimised gradient boosting |
| XGBoost Random Forest (XGRF) | Hybrid | XGBoost + Random Forest combined |
| Support Vector Regressor (SVR) | Kernel | Effective in high-dimensional spaces |
| Lasso Regression | Linear + L1 | Feature selection via regularisation |
| Ridge Regression | Linear + L2 | Handles multicollinearity |
| LightGBM (LGBM) | Boosting | Fast, memory-efficient boosting |

---

## Model Evaluation

Each model was evaluated using:
- **R² Score** — proportion of variance explained
- **MSE** (Mean Squared Error)
- **Actual vs Predicted trend plots**
- **Residual plots** — to check for systematic errors

```python
for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    r2 = r2_score(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)
```

---

## Results

| Model | R² Score | Performance |
|---|---|---|
| LightGBM | ~0.72 | 🥇 Best |
| XGBoost | ~0.70 | 🥈 Strong |
| Gradient Boosting | ~0.69 | 🥉 Strong |
| Random Forest | ~0.67 | Good |
| XGRF | ~0.65 | Good |
| Ridge Regression | ~0.58 | Moderate |
| Lasso Regression | ~0.57 | Moderate |
| SVR | ~0.45 | Weakest |

**Winner: LightGBM** — fastest training with highest R² score, making it the most practical model for real-world deployment.

---

## Key Findings

- **Area** is the strongest predictor of house price
- **Air conditioning** and **preferred area location** significantly boost price
- **Furnishing status** has a meaningful but secondary effect
- **Boosting models** (LightGBM, XGBoost, GBR) consistently outperform linear and kernel methods
- **SVR** struggled — likely due to the scale and nature of the features

---

## Tech Stack

`Python` · `Pandas` · `NumPy` · `Scikit-learn` · `XGBoost` · `LightGBM` · `Matplotlib` · `Seaborn` · `Jupyter Notebook`

---

## How to Run

```bash
# Install dependencies
pip install pandas numpy scikit-learn xgboost lightgbm matplotlib seaborn jupyter

# Launch notebook
jupyter notebook Housepriceprediction.ipynb
```

> **Note:** Requires `Housing.csv` in the same directory.

---

## Project Structure

```
├── Housepriceprediction.ipynb    # Full analysis, modelling & evaluation
└── Housing.csv                   # Residential property dataset
```

---

## Future Improvements

- Hyperparameter tuning with GridSearchCV / Optuna
- Add cross-validation for more robust R² estimates
- Feature importance analysis to identify top price drivers
- Deploy as a property valuation web app using Streamlit

---

## Skills Demonstrated

`Multi-Model Benchmarking` · `Regression` · `Outlier Handling` · `One-Hot Encoding` · `Feature Scaling` · `EDA` · `Residual Analysis` · `XGBoost` · `LightGBM` · `Random Forest` · `Gradient Boosting`
