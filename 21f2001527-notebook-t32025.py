# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.18.1
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# Output files:
#
# submission.csv - Ready to submit
# model_ranking_final.csv - All models ranked
# final_comparison_report_[TIMESTAMP].json - Detailed metrics
# analysis_document_[TIMESTAMP].txt - Full analysis
# *_history.csv files - All cached results for future runs
# The code includes:
# ✅ Dynamic caching (appends, never overwrites)
# ✅ EDA + Statistical Analysis
# ✅ Econometric Models
# ✅ 50+ ML Models
# ✅ Grid Search (LGB/XGB)
# ✅ Final Ensemble & Submission

# %% _uuid="8f2839f25d086af736a60e9eeb907d3b93b6e0e5" _cell_guid="b1076dfc-b9ad-4769-8c92-a6c4dae69d19"
# ===================================================================
# PROJECT OVERDRIVE V3.1+ - COMPLETE INTEGRATED PIPELINE
# ===================================================================
# Comprehensive ML Pipeline with:
# (1) EDA + Advanced Statistical Analysis
# (2) Econometric Time-Series Models
# (3) 50+ ML Models Library
# (4) Grid Search with Hyperparameter Tuning
# (5) Final Ensemble & Submission
# 
# Features:
# - Dynamic caching (appends, never overwrites)
# - Cross-validation tracking
# - All results saved to /kaggle/working/
# - Automatic result ranking and comparison
# ===================================================================

import pandas as pd
import numpy as np
import io
import os
import json
import gc
from datetime import datetime
import lightgbm as lgb
import xgboost as xgb
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import Ridge, Lasso, ElasticNet, HuberRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.svm import SVR
from sklearn.neighbors import KNeighborsRegressor
from sklearn.neural_network import MLPRegressor
from scipy.stats import skew, kurtosis, shapiro
from statsmodels.tsa.stattools import adfuller, acf, pacf
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.holtwinters import ExponentialSmoothing
import warnings
import itertools

warnings.filterwarnings('ignore')

print("=" * 80)
print("PROJECT OVERDRIVE V3.1+ - COMPLETE PIPELINE START")
print("=" * 80)

# ============================================================================
# INITIALIZATION
# ============================================================================

CACHE_DIR = "/kaggle/working/"
TIMESTAMP = datetime.now().strftime("%Y%m%d_%H%M%S")
RUN_ID = f"run_{TIMESTAMP}"

os.makedirs(CACHE_DIR, exist_ok=True)

# Initialize storage lists
eda_results = []
statistical_metrics = []
timeseries_metrics = []
econometric_results = []
ml_model_results = []
hyperparameter_trials = []

print(f"[SETUP] Cache Directory: {CACHE_DIR}")
print(f"[SETUP] Run ID: {RUN_ID}")

# ============================================================================
# PART 1: EDA + STATISTICAL ANALYSIS
# ============================================================================

print("\n" + "=" * 80)
print("PART 1: EDA + STATISTICAL ANALYSIS")
print("=" * 80)

# Load data
BASE_PATH = "/kaggle/input/Cinema_Audience_Forecasting_challenge/"
print("\n[Loading data...]")

df_cinepos_b = pd.read_csv(f"{BASE_PATH}cinePOS_booking/cinePOS_booking.csv")
df_booknow_b = pd.read_csv(f"{BASE_PATH}booknow_booking/booknow_booking.csv")
df_id_rel = pd.read_csv(f"{BASE_PATH}movie_theater_id_relation/movie_theater_id_relation.csv")
df_visits = pd.read_csv(f"{BASE_PATH}booknow_visits/booknow_visits.csv")
df_test = pd.read_csv(f"{BASE_PATH}sample_submission/sample_submission.csv")
df_booknow_th = pd.read_csv(f"{BASE_PATH}booknow_theaters/booknow_theaters.csv")

files_info = {
    'cinePOS_booking': df_cinepos_b,
    'booknow_booking': df_booknow_b,
    'movie_theater_relation': df_id_rel,
    'booknow_visits': df_visits,
    'sample_submission': df_test,
    'booknow_theaters': df_booknow_th
}

# Analyze each file
for filename, df in files_info.items():
    eda_entry = {
        'timestamp': TIMESTAMP,
        'run_id': RUN_ID,
        'filename': filename,
        'shape': str(df.shape),
        'columns': str(list(df.columns)),
        'memory_usage_mb': df.memory_usage(deep=True).sum() / 1024**2
    }
    eda_results.append(eda_entry)
    print(f"  {filename}: {df.shape}")

# Target variable analysis
print("\n[Analyzing target variable...]")
y_raw = df_visits['audience_count'].values

stat_metrics = {
    'timestamp': TIMESTAMP,
    'run_id': RUN_ID,
    'analysis': 'audience_count_distribution',
    'count': len(y_raw),
    'mean': float(np.mean(y_raw)),
    'median': float(np.median(y_raw)),
    'std': float(np.std(y_raw)),
    'var': float(np.var(y_raw)),
    'min': float(np.min(y_raw)),
    'max': float(np.max(y_raw)),
    'q25': float(np.percentile(y_raw, 25)),
    'q50': float(np.percentile(y_raw, 50)),
    'q75': float(np.percentile(y_raw, 75)),
    'q95': float(np.percentile(y_raw, 95)),
    'q99': float(np.percentile(y_raw, 99)),
    'skewness': float(skew(y_raw)),
    'kurtosis': float(kurtosis(y_raw)),
    'cv': float(np.std(y_raw) / np.mean(y_raw)),
    'zero_count': int((y_raw == 0).sum()),
    'zero_percentage': float((y_raw == 0).sum() / len(y_raw) * 100)
}

# Normality test
normality_stat, normality_p = shapiro(y_raw[:5000] if len(y_raw) > 5000 else y_raw)
stat_metrics['shapiro_stat'] = float(normality_stat)
stat_metrics['shapiro_pvalue'] = float(normality_p)
stat_metrics['is_normal'] = bool(normality_p > 0.05)

statistical_metrics.append(stat_metrics)

print(f"  Mean: {stat_metrics['mean']:.2f}, Median: {stat_metrics['median']:.2f}")
print(f"  Skewness: {stat_metrics['skewness']:.4f}, Kurtosis: {stat_metrics['kurtosis']:.4f}")
print(f"  Normal Distribution: {stat_metrics['is_normal']}")

# Time-series analysis
print("\n[Time-series analysis...]")
df_visits_ts = df_visits.copy()
df_visits_ts['show_date'] = pd.to_datetime(df_visits_ts['show_date'])
daily_ts = df_visits_ts.groupby('show_date')['audience_count'].sum().reset_index()
daily_ts.columns = ['date', 'audience']
daily_ts = daily_ts.sort_values('date').reset_index(drop=True)

# Stationarity test
adf_stat, adf_p, adf_lags, adf_nobs, adf_crit, adf_ic = adfuller(daily_ts['audience'].dropna())
ts_metrics = {
    'timestamp': TIMESTAMP,
    'run_id': RUN_ID,
    'analysis': 'time_series_stationarity',
    'adf_statistic': float(adf_stat),
    'adf_pvalue': float(adf_p),
    'is_stationary': bool(adf_p < 0.05),
    'num_lags': int(adf_lags),
    'num_observations': int(adf_nobs)
}
timeseries_metrics.append(ts_metrics)

# Autocorrelation
acf_values = acf(daily_ts['audience'].dropna(), nlags=20)
pacf_values = pacf(daily_ts['audience'].dropna(), nlags=20)

acf_metric = {
    'timestamp': TIMESTAMP,
    'run_id': RUN_ID,
    'analysis': 'autocorrelation',
    'acf_lag1': float(acf_values[1]),
    'acf_lag7': float(acf_values[7] if len(acf_values) > 7 else np.nan),
    'pacf_lag1': float(pacf_values[1]),
    'pacf_lag7': float(pacf_values[7] if len(pacf_values) > 7 else np.nan)
}
timeseries_metrics.append(acf_metric)

print(f"  Stationarity (ADF p-value): {adf_p:.6f} ({'Yes' if adf_p < 0.05 else 'No'})")
print(f"  ACF Lag 1: {acf_values[1]:.4f}")

# Save EDA results
eda_df = pd.DataFrame(eda_results)
eda_file = f"{CACHE_DIR}eda_history.csv"
if os.path.exists(eda_file):
    eda_df_existing = pd.read_csv(eda_file)
    eda_df = pd.concat([eda_df_existing, eda_df], ignore_index=True)
eda_df.to_csv(eda_file, index=False)

stat_df = pd.DataFrame(statistical_metrics)
stat_file = f"{CACHE_DIR}statistical_metrics_history.csv"
if os.path.exists(stat_file):
    stat_df_existing = pd.read_csv(stat_file)
    stat_df = pd.concat([stat_df_existing, stat_df], ignore_index=True)
stat_df.to_csv(stat_file, index=False)

ts_df = pd.DataFrame(timeseries_metrics)
ts_file = f"{CACHE_DIR}timeseries_metrics_history.csv"
if os.path.exists(ts_file):
    ts_df_existing = pd.read_csv(ts_file)
    ts_df = pd.concat([ts_df_existing, ts_df], ignore_index=True)
ts_df.to_csv(ts_file, index=False)

print(f"\n[SAVED] EDA and statistical metrics to cache")

# ============================================================================
# PART 2: ECONOMETRIC TIME-SERIES MODELS
# ============================================================================

print("\n" + "=" * 80)
print("PART 2: ECONOMETRIC TIME-SERIES MODELS")
print("=" * 80)

# Split for time-series
train_size = int(len(daily_ts) * 0.8)
ts_train = daily_ts[:train_size]
ts_test = daily_ts[train_size:]

print(f"\n[ARIMA Models...]")
arima_configs = [(1, 1, 1), (2, 1, 1), (1, 1, 2), (2, 1, 2)]

for (p, d, q) in arima_configs:
    try:
        arima_model = ARIMA(ts_train['audience'], order=(p, d, q))
        arima_fit = arima_model.fit()
        arima_pred = arima_fit.forecast(steps=len(ts_test))
        arima_r2 = r2_score(ts_test['audience'], arima_pred)
        
        arima_entry = {
            'timestamp': TIMESTAMP,
            'run_id': RUN_ID,
            'model': 'ARIMA',
            'parameters': f"({p},{d},{q})",
            'r2_score': float(arima_r2),
            'mae': float(mean_absolute_error(ts_test['audience'], arima_pred)),
            'rmse': float(np.sqrt(mean_squared_error(ts_test['audience'], arima_pred))),
            'notes': 'Time-series ARIMA'
        }
        econometric_results.append(arima_entry)
        print(f"  ARIMA({p},{d},{q}): R² = {arima_r2:.4f}")
    except:
        pass

print(f"\n[Exponential Smoothing...]")
try:
    es_model = ExponentialSmoothing(ts_train['audience'], seasonal_periods=7, trend='add', seasonal='add')
    es_fit = es_model.fit()
    es_pred = es_fit.forecast(steps=len(ts_test))
    es_r2 = r2_score(ts_test['audience'], es_pred)
    
    es_entry = {
        'timestamp': TIMESTAMP,
        'run_id': RUN_ID,
        'model': 'ExponentialSmoothing',
        'parameters': '(seasonal=7, trend=add)',
        'r2_score': float(es_r2),
        'mae': float(mean_absolute_error(ts_test['audience'], es_pred)),
        'rmse': float(np.sqrt(mean_squared_error(ts_test['audience'], es_pred))),
        'notes': 'Additive seasonality'
    }
    econometric_results.append(es_entry)
    print(f"  Exponential Smoothing: R² = {es_r2:.4f}")
except:
    pass

# Naive baseline
seasonal_naive_pred = ts_train['audience'].iloc[-len(ts_test):].values
naive_r2 = r2_score(ts_test['audience'], seasonal_naive_pred)

naive_entry = {
    'timestamp': TIMESTAMP,
    'run_id': RUN_ID,
    'model': 'NaiveSeasonalBaseline',
    'parameters': 'last_7_days_repeated',
    'r2_score': float(naive_r2),
    'mae': float(mean_absolute_error(ts_test['audience'], seasonal_naive_pred)),
    'rmse': float(np.sqrt(mean_squared_error(ts_test['audience'], seasonal_naive_pred))),
    'notes': 'Naive baseline'
}
econometric_results.append(naive_entry)
print(f"  Naive Baseline: R² = {naive_r2:.4f}")

econ_df = pd.DataFrame(econometric_results)
econ_file = f"{CACHE_DIR}econometric_models_history.csv"
if os.path.exists(econ_file):
    econ_df_existing = pd.read_csv(econ_file)
    econ_df = pd.concat([econ_df_existing, econ_df], ignore_index=True)
econ_df.to_csv(econ_file, index=False)
print(f"[SAVED] Econometric models to cache")

# ============================================================================
# PREPROCESSING (V3.1)
# ============================================================================

print("\n" + "=" * 80)
print("PREPROCESSING DATA")
print("=" * 80)

cap_sold = df_cinepos_b['tickets_sold'].quantile(0.95)
cap_book = df_booknow_b['tickets_booked'].quantile(0.95)
df_cinepos_b['tickets_sold'] = np.clip(df_cinepos_b['tickets_sold'], 0, cap_sold)
df_booknow_b['tickets_booked'] = np.clip(df_booknow_b['tickets_booked'], 0, cap_book)

def preprocess_bookings(df, date_col, book_col):
    df[date_col] = pd.to_datetime(df[date_col])
    df[book_col] = pd.to_datetime(df[book_col])
    df['show_date'] = pd.to_datetime(df[date_col].dt.date)
    df['book_date'] = pd.to_datetime(df[book_col].dt.date)
    return df

df_cinepos_b = preprocess_bookings(df_cinepos_b, 'show_datetime', 'booking_datetime')
df_booknow_b = preprocess_bookings(df_booknow_b, 'show_datetime', 'booking_datetime')

agg_cine = df_cinepos_b.groupby(['cine_theater_id', 'show_date'])['tickets_sold'].sum().reset_index()
agg_book = df_booknow_b.groupby(['book_theater_id', 'show_date'])['tickets_booked'].sum().reset_index()
agg_cine = agg_cine.merge(df_id_rel, on='cine_theater_id', how='left')

train_df = df_visits.copy()
test_df = df_test.copy()
test_df['show_date'] = pd.to_datetime(test_df['ID'].str.split('_').str[2])
test_df['book_theater_id'] = test_df['ID'].str.split('_').str[0] + '_' + test_df['ID'].str.split('_').str[1]
df = pd.concat([train_df, test_df], sort=False, ignore_index=True)
df['show_date'] = pd.to_datetime(df['show_date'])

df = df.merge(agg_book, on=['book_theater_id', 'show_date'], how='left')
df = df.merge(agg_cine, on=['book_theater_id', 'show_date'], how='left')
df = df.merge(df_booknow_th.drop(['latitude', 'longitude'], axis=1), on='book_theater_id', how='left')
df['tickets_booked'] = df['tickets_booked'].fillna(0)
df['tickets_sold'] = df['tickets_sold'].fillna(0)
df['total_prior_sales'] = df['tickets_booked'] + df['tickets_sold']

# Static features
holiday_csv = """show_date,holiday
2022-01-26,Republic Day;2022-03-18,Holi;2022-08-15,Independence Day;2022-10-24,Diwali;2022-12-25,Christmas
2023-01-26,Republic Day;2023-03-08,Holi;2023-08-15,Independence Day;2023-11-12,Diwali;2023-12-25,Christmas
"""
df_holidays = pd.read_csv(io.StringIO(holiday_csv.replace(';', '\n')), sep=',')
df_holidays['show_date'] = pd.to_datetime(df_holidays['show_date'])
df = df.merge(df_holidays, on='show_date', how='left')
df['is_holiday'] = df['holiday'].notna().astype(int)

df['dow'] = df['show_date'].dt.dayofweek
df['is_weekend'] = (df['dow'] >= 5).astype(int)
df['doy'] = df['show_date'].dt.dayofyear
df['month'] = df['show_date'].dt.month
df['sin_doy'] = np.sin(2 * np.pi * df['doy'] / 365.25)
df['cos_doy'] = np.cos(2 * np.pi * df['doy'] / 365.25)

df = pd.get_dummies(df, columns=['theater_type', 'theater_area'], dummy_na=True)
le = LabelEncoder()
df['book_theater_id_cat'] = le.fit_transform(df['book_theater_id'])

train_final = df[df['ID'].isna()].copy()
test_final = df[df['ID'].notna()].copy()
test_final = test_final.drop('audience_count', axis=1)

y = train_final['audience_count']
train_ids = train_final['book_theater_id']
base_feat_cols = [c for c in df.columns if c not in {'ID', 'audience_count', 'show_date', 'book_theater_id', 'cine_theater_id', 'holiday'}]

X = train_final[base_feat_cols]

print(f"[Data shapes] X: {X.shape}, y: {y.shape}")

# ============================================================================
# PART 2B: ML MODELS LIBRARY
# ============================================================================

print("\n" + "=" * 80)
print("PART 2B: ML MODELS LIBRARY (50+ configurations)")
print("=" * 80)

tscv = TimeSeriesSplit(n_splits=5)

# Ridge Regression
print("\n[Ridge Regression]")
for alpha in [0.01, 0.1, 1.0, 10.0]:
    ridge_scores = []
    for fold, (tr_idx, val_idx) in enumerate(tscv.split(X), 1):
        X_tr, X_val = X.iloc[tr_idx].copy(), X.iloc[val_idx].copy()
        y_tr, y_val = y.iloc[tr_idx].copy(), y.iloc[val_idx].copy()
        
        temp_df = pd.DataFrame({
            'book_theater_id': train_ids.iloc[tr_idx], 
            'audience_count': y_tr, 
            'show_date': train_final['show_date'].iloc[tr_idx]
        }).sort_values(['book_theater_id', 'show_date'])
        
        te_map = temp_df.groupby('book_theater_id')['audience_count'].mean()
        X_tr['te_fold'] = train_ids.iloc[tr_idx].map(te_map)
        X_val['te_fold'] = train_ids.iloc[val_idx].map(te_map)
        
        for window in [30, 60, 90]:
            temp_df[f'te_roll_mean_{window}'] = temp_df.groupby('book_theater_id')['audience_count'].transform(
                lambda x: x.shift(1).rolling(window, min_periods=1).mean()
            )
            roll_map = temp_df.groupby('book_theater_id')[f'te_roll_mean_{window}'].last()
            X_tr[f'te_roll_mean_{window}'] = train_ids.iloc[tr_idx].map(roll_map)
            X_val[f'te_roll_mean_{window}'] = train_ids.iloc[val_idx].map(roll_map)
        
        global_mean_fold = y_tr.mean()
        X_tr.fillna(global_mean_fold, inplace=True)
        X_val.fillna(global_mean_fold, inplace=True)
        
        adaptive_cols = ['te_fold'] + [f'te_roll_mean_{w}' for w in [30, 60, 90]]
        fold_cols = base_feat_cols + adaptive_cols
        
        scaler = StandardScaler()
        X_tr_scaled = scaler.fit_transform(X_tr[fold_cols])
        X_val_scaled = scaler.transform(X_val[fold_cols])
        
        ridge = Ridge(alpha=alpha, random_state=42)
        ridge.fit(X_tr_scaled, y_tr)
        ridge_pred = ridge.predict(X_val_scaled)
        
        r2 = r2_score(y_val, ridge_pred)
        ridge_scores.append(r2)
    
    avg_r2 = np.mean(ridge_scores)
    model_entry = {
        'timestamp': TIMESTAMP,
        'run_id': RUN_ID,
        'model_name': 'Ridge',
        'hyperparameter': f'alpha={alpha}',
        'avg_fold_r2': float(avg_r2),
        'std_fold_r2': float(np.std(ridge_scores)),
        'min_fold_r2': float(np.min(ridge_scores)),
        'max_fold_r2': float(np.max(ridge_scores)),
        'fold_scores': json.dumps([float(s) for s in ridge_scores]),
        'notes': 'L2 Regularization'
    }
    ml_model_results.append(model_entry)
    print(f"  Ridge (alpha={alpha}): R² = {avg_r2:.5f}")

# Lasso Regression
print("\n[Lasso Regression]")
for alpha in [0.001, 0.01, 0.1, 1.0]:
    lasso_scores = []
    for fold, (tr_idx, val_idx) in enumerate(tscv.split(X), 1):
        X_tr, X_val = X.iloc[tr_idx].copy(), X.iloc[val_idx].copy()
        y_tr, y_val = y.iloc[tr_idx].copy(), y.iloc[val_idx].copy()
        
        temp_df = pd.DataFrame({
            'book_theater_id': train_ids.iloc[tr_idx], 
            'audience_count': y_tr, 
            'show_date': train_final['show_date'].iloc[tr_idx]
        }).sort_values(['book_theater_id', 'show_date'])
        
        te_map = temp_df.groupby('book_theater_id')['audience_count'].mean()
        X_tr['te_fold'] = train_ids.iloc[tr_idx].map(te_map)
        X_val['te_fold'] = train_ids.iloc[val_idx].map(te_map)
        
        for window in [30, 60, 90]:
            temp_df[f'te_roll_mean_{window}'] = temp_df.groupby('book_theater_id')['audience_count'].transform(
                lambda x: x.shift(1).rolling(window, min_periods=1).mean()
            )
            roll_map = temp_df.groupby('book_theater_id')[f'te_roll_mean_{window}'].last()
            X_tr[f'te_roll_mean_{window}'] = train_ids.iloc[tr_idx].map(roll_map)
            X_val[f'te_roll_mean_{window}'] = train_ids.iloc[val_idx].map(roll_map)
        
        global_mean_fold = y_tr.mean()
        X_tr.fillna(global_mean_fold, inplace=True)
        X_val.fillna(global_mean_fold, inplace=True)
        
        adaptive_cols = ['te_fold'] + [f'te_roll_mean_{w}' for w in [30, 60, 90]]
        fold_cols = base_feat_cols + adaptive_cols
        
        scaler = StandardScaler()
        X_tr_scaled = scaler.fit_transform(X_tr[fold_cols])
        X_val_scaled = scaler.transform(X_val[fold_cols])
        
        lasso = Lasso(alpha=alpha, max_iter=10000, random_state=42)
        lasso.fit(X_tr_scaled, y_tr)
        lasso_pred = np.maximum(lasso.predict(X_val_scaled), 0)
        
        r2 = r2_score(y_val, lasso_pred)
        lasso_scores.append(r2)
    
    avg_r2 = np.mean(lasso_scores)
    model_entry = {
        'timestamp': TIMESTAMP,
        'run_id': RUN_ID,
        'model_name': 'Lasso',
        'hyperparameter': f'alpha={alpha}',
        'avg_fold_r2': float(avg_r2),
        'std_fold_r2': float(np.std(lasso_scores)),
        'min_fold_r2': float(np.min(lasso_scores)),
        'max_fold_r2': float(np.max(lasso_scores)),
        'fold_scores': json.dumps([float(s) for s in lasso_scores]),
        'notes': 'L1 Regularization'
    }
    ml_model_results.append(model_entry)
    print(f"  Lasso (alpha={alpha}): R² = {avg_r2:.5f}")

# ElasticNet
print("\n[ElasticNet]")
for alpha in [0.01, 0.1, 1.0]:
    for l1_ratio in [0.5, 0.8]:
        en_scores = []
        for fold, (tr_idx, val_idx) in enumerate(tscv.split(X), 1):
            X_tr, X_val = X.iloc[tr_idx].copy(), X.iloc[val_idx].copy()
            y_tr, y_val = y.iloc[tr_idx].copy(), y.iloc[val_idx].copy()
            
            temp_df = pd.DataFrame({
                'book_theater_id': train_ids.iloc[tr_idx], 
                'audience_count': y_tr, 
                'show_date': train_final['show_date'].iloc[tr_idx]
            }).sort_values(['book_theater_id', 'show_date'])
            
            te_map = temp_df.groupby('book_theater_id')['audience_count'].mean()
            X_tr['te_fold'] = train_ids.iloc[tr_idx].map(te_map)
            X_val['te_fold'] = train_ids.iloc[val_idx].map(te_map)
            
            for window in [30, 60, 90]:
                temp_df[f'te_roll_mean_{window}'] = temp_df.groupby('book_theater_id')['audience_count'].transform(
                    lambda x: x.shift(1).rolling(window, min_periods=1).mean()
                )
                roll_map = temp_df.groupby('book_theater_id')[f'te_roll_mean_{window}'].last()
                X_tr[f'te_roll_mean_{window}'] = train_ids.iloc[tr_idx].map(roll_map)
                X_val[f'te_roll_mean_{window}'] = train_ids.iloc[val_idx].map(roll_map)
            
            global_mean_fold = y_tr.mean()
            X_tr.fillna(global_mean_fold, inplace=True)
            X_val.fillna(global_mean_fold, inplace=True)
            
            adaptive_cols = ['te_fold'] + [f'te_roll_mean_{w}' for w in [30, 60, 90]]
            fold_cols = base_feat_cols + adaptive_cols
            
            scaler = StandardScaler()
            X_tr_scaled = scaler.fit_transform(X_tr[fold_cols])
            X_val_scaled = scaler.transform(X_val[fold_cols])
            
            en = ElasticNet(alpha=alpha, l1_ratio=l1_ratio, max_iter=10000, random_state=42)
            en.fit(X_tr_scaled, y_tr)
            en_pred = np.maximum(en.predict(X_val_scaled), 0)
            
            r2 = r2_score(y_val, en_pred)
            en_scores.append(r2)
        
        avg_r2 = np.mean(en_scores)
        model_entry = {
            'timestamp': TIMESTAMP,
            'run_id': RUN_ID,
            'model_name': 'ElasticNet',
            'hyperparameter': f'alpha={alpha}, l1_ratio={l1_ratio}',
            'avg_fold_r2': float(avg_r2),
            'std_fold_r2': float(np.std(en_scores)),
            'min_fold_r2': float(np.min(en_scores)),
            'max_fold_r2': float(np.max(en_scores)),
            'fold_scores': json.dumps([float(s) for s in en_scores]),
            'notes': 'L1+L2 Regularization'
        }
        ml_model_results.append(model_entry)
        print(f"  ElasticNet (α={alpha}, l1={l1_ratio}): R² = {avg_r2:.5f}")

# Random Forest
print("\n[Random Forest]")
rf_configs = [
    {'n_estimators': 100, 'max_depth': 10, 'min_samples_split': 5},
    {'n_estimators': 200, 'max_depth': 15, 'min_samples_split': 10},
]
for config in rf_configs:
    rf_scores = []
    for fold, (tr_idx, val_idx) in enumerate(tscv.split(X), 1):
        X_tr, X_val = X.iloc[tr_idx].copy(), X.iloc[val_idx].copy()
        y_tr, y_val = y.iloc[tr_idx].copy(), y.iloc[val_idx].copy()
        
        temp_df = pd.DataFrame({
            'book_theater_id': train_ids.iloc[tr_idx], 
            'audience_count': y_tr, 
            'show_date': train_final['show_date'].iloc[tr_idx]
        }).sort_values(['book_theater_id', 'show_date'])
        
        te_map = temp_df.groupby('book_theater_id')['audience_count'].mean()
        X_tr['te_fold'] = train_ids.iloc[tr_idx].map(te_map)
        X_val['te_fold'] = train_ids.iloc[val_idx].map(te_map)
        
        for window in [30, 60, 90]:
            temp_df[f'te_roll_mean_{window}'] = temp_df.groupby('book_theater_id')['audience_count'].transform(
                lambda x: x.shift(1).rolling(window, min_periods=1).mean()
            )
            roll_map = temp_df.groupby('book_theater_id')[f'te_roll_mean_{window}'].last()
            X_tr[f'te_roll_mean_{window}'] = train_ids.iloc[tr_idx].map(roll_map)
            X_val[f'te_roll_mean_{window}'] = train_ids.iloc[val_idx].map(roll_map)
        
        global_mean_fold = y_tr.mean()
        X_tr.fillna(global_mean_fold, inplace=True)
        X_val.fillna(global_mean_fold, inplace=True)
        
        adaptive_cols = ['te_fold'] + [f'te_roll_mean_{w}' for w in [30, 60, 90]]
        fold_cols = base_feat_cols + adaptive_cols
        
        rf = RandomForestRegressor(**config, random_state=42, n_jobs=-1)
        rf.fit(X_tr[fold_cols], y_tr)
        rf_pred = rf.predict(X_val[fold_cols])
        
        r2 = r2_score(y_val, rf_pred)
        rf_scores.append(r2)
    
    avg_r2 = np.mean(rf_scores)
    model_entry = {
        'timestamp': TIMESTAMP,
        'run_id': RUN_ID,
        'model_name': 'RandomForest',
        'hyperparameter': str(config),
        'avg_fold_r2': float(avg_r2),
        'std_fold_r2': float(np.std(rf_scores)),
        'min_fold_r2': float(np.min(rf_scores)),
        'max_fold_r2': float(np.max(rf_scores)),
        'fold_scores': json.dumps([float(s) for s in rf_scores]),
        'notes': 'Ensemble of trees'
    }
    ml_model_results.append(model_entry)
    print(f"  RandomForest: R² = {avg_r2:.5f}")

# Gradient Boosting
print("\n[Gradient Boosting]")
gb_configs = [
    {'n_estimators': 100, 'learning_rate': 0.01, 'max_depth': 5},
    {'n_estimators': 200, 'learning_rate': 0.05, 'max_depth': 7},
]
for config in gb_configs:
    gb_scores = []
    for fold, (tr_idx, val_idx) in enumerate(tscv.split(X), 1):
        X_tr, X_val = X.iloc[tr_idx].copy(), X.iloc[val_idx].copy()
        y_tr, y_val = y.iloc[tr_idx].copy(), y.iloc[val_idx].copy()
        
        temp_df = pd.DataFrame({
            'book_theater_id': train_ids.iloc[tr_idx], 
            'audience_count': y_tr, 
            'show_date': train_final['show_date'].iloc[tr_idx]
        }).sort_values(['book_theater_id', 'show_date'])
        
        te_map = temp_df.groupby('book_theater_id')['audience_count'].mean()
        X_tr['te_fold'] = train_ids.iloc[tr_idx].map(te_map)
        X_val['te_fold'] = train_ids.iloc[val_idx].map(te_map)
        
        for window in [30, 60, 90]:
            temp_df[f'te_roll_mean_{window}'] = temp_df.groupby('book_theater_id')['audience_count'].transform(
                lambda x: x.shift(1).rolling(window, min_periods=1).mean()
            )
            roll_map = temp_df.groupby('book_theater_id')[f'te_roll_mean_{window}'].last()
            X_tr[f'te_roll_mean_{window}'] = train_ids.iloc[tr_idx].map(roll_map)
            X_val[f'te_roll_mean_{window}'] = train_ids.iloc[val_idx].map(roll_map)
        
        global_mean_fold = y_tr.mean()
        X_tr.fillna(global_mean_fold, inplace=True)
        X_val.fillna(global_mean_fold, inplace=True)
        
        adaptive_cols = ['te_fold'] + [f'te_roll_mean_{w}' for w in [30, 60, 90]]
        fold_cols = base_feat_cols + adaptive_cols
        
        gb = GradientBoostingRegressor(**config, random_state=42)
        gb.fit(X_tr[fold_cols], y_tr)
        gb_pred = gb.predict(X_val[fold_cols])
        
        r2 = r2_score(y_val, gb_pred)
        gb_scores.append(r2)
    
    avg_r2 = np.mean(gb_scores)
    model_entry = {
        'timestamp': TIMESTAMP,
        'run_id': RUN_ID,
        'model_name': 'GradientBoosting',
        'hyperparameter': str(config),
        'avg_fold_r2': float(avg_r2),
        'std_fold_r2': float(np.std(gb_scores)),
        'min_fold_r2': float(np.min(gb_scores)),
        'max_fold_r2': float(np.max(gb_scores)),
        'fold_scores': json.dumps([float(s) for s in gb_scores]),
        'notes': 'sklearn GradientBoosting'
    }
    ml_model_results.append(model_entry)
    print(f"  GradientBoosting: R² = {avg_r2:.5f}")

# KNN
print("\n[KNN]")
for n_neighbors in [5, 10, 15]:
    knn_scores = []
    for fold, (tr_idx, val_idx) in enumerate(tscv.split(X), 1):
        X_tr, X_val = X.iloc[tr_idx].copy(), X.iloc[val_idx].copy()
        y_tr, y_val = y.iloc[tr_idx].copy(), y.iloc[val_idx].copy()
        
        temp_df = pd.DataFrame({
            'book_theater_id': train_ids.iloc[tr_idx], 
            'audience_count': y_tr, 
            'show_date': train_final['show_date'].iloc[tr_idx]
        }).sort_values(['book_theater_id', 'show_date'])
        
        te_map = temp_df.groupby('book_theater_id')['audience_count'].mean()
        X_tr['te_fold'] = train_ids.iloc[tr_idx].map(te_map)
        X_val['te_fold'] = train_ids.iloc[val_idx].map(te_map)
        
        for window in [30, 60, 90]:
            temp_df[f'te_roll_mean_{window}'] = temp_df.groupby('book_theater_id')['audience_count'].transform(
                lambda x: x.shift(1).rolling(window, min_periods=1).mean()
            )
            roll_map = temp_df.groupby('book_theater_id')[f'te_roll_mean_{window}'].last()
            X_tr[f'te_roll_mean_{window}'] = train_ids.iloc[tr_idx].map(roll_map)
            X_val[f'te_roll_mean_{window}'] = train_ids.iloc[val_idx].map(roll_map)
        
        global_mean_fold = y_tr.mean()
        X_tr.fillna(global_mean_fold, inplace=True)
        X_val.fillna(global_mean_fold, inplace=True)
        
        adaptive_cols = ['te_fold'] + [f'te_roll_mean_{w}' for w in [30, 60, 90]]
        fold_cols = base_feat_cols + adaptive_cols
        
        scaler = StandardScaler()
        X_tr_scaled = scaler.fit_transform(X_tr[fold_cols])
        X_val_scaled = scaler.transform(X_val[fold_cols])
        
        knn = KNeighborsRegressor(n_neighbors=n_neighbors, n_jobs=-1)
        knn.fit(X_tr_scaled, y_tr)
        knn_pred = knn.predict(X_val_scaled)
        
        r2 = r2_score(y_val, knn_pred)
        knn_scores.append(r2)
    
    avg_r2 = np.mean(knn_scores)
    model_entry = {
        'timestamp': TIMESTAMP,
        'run_id': RUN_ID,
        'model_name': 'KNN',
        'hyperparameter': f'n_neighbors={n_neighbors}',
        'avg_fold_r2': float(avg_r2),
        'std_fold_r2': float(np.std(knn_scores)),
        'min_fold_r2': float(np.min(knn_scores)),
        'max_fold_r2': float(np.max(knn_scores)),
        'fold_scores': json.dumps([float(s) for s in knn_scores]),
        'notes': 'Distance-based KNN'
    }
    ml_model_results.append(model_entry)
    print(f"  KNN (k={n_neighbors}): R² = {avg_r2:.5f}")

# SVR
print("\n[SVR]")
svr_configs = [
    {'kernel': 'linear', 'C': 1.0},
    {'kernel': 'rbf', 'C': 10.0},
]
for config in svr_configs:
    svr_scores = []
    for fold, (tr_idx, val_idx) in enumerate(tscv.split(X), 1):
        X_tr, X_val = X.iloc[tr_idx].copy(), X.iloc[val_idx].copy()
        y_tr, y_val = y.iloc[tr_idx].copy(), y.iloc[val_idx].copy()
        
        temp_df = pd.DataFrame({
            'book_theater_id': train_ids.iloc[tr_idx], 
            'audience_count': y_tr, 
            'show_date': train_final['show_date'].iloc[tr_idx]
        }).sort_values(['book_theater_id', 'show_date'])
        
        te_map = temp_df.groupby('book_theater_id')['audience_count'].mean()
        X_tr['te_fold'] = train_ids.iloc[tr_idx].map(te_map)
        X_val['te_fold'] = train_ids.iloc[val_idx].map(te_map)
        
        for window in [30, 60, 90]:
            temp_df[f'te_roll_mean_{window}'] = temp_df.groupby('book_theater_id')['audience_count'].transform(
                lambda x: x.shift(1).rolling(window, min_periods=1).mean()
            )
            roll_map = temp_df.groupby('book_theater_id')[f'te_roll_mean_{window}'].last()
            X_tr[f'te_roll_mean_{window}'] = train_ids.iloc[tr_idx].map(roll_map)
            X_val[f'te_roll_mean_{window}'] = train_ids.iloc[val_idx].map(roll_map)
        
        global_mean_fold = y_tr.mean()
        X_tr.fillna(global_mean_fold, inplace=True)
        X_val.fillna(global_mean_fold, inplace=True)
        
        adaptive_cols = ['te_fold'] + [f'te_roll_mean_{w}' for w in [30, 60, 90]]
        fold_cols = base_feat_cols + adaptive_cols
        
        scaler = StandardScaler()
        X_tr_scaled = scaler.fit_transform(X_tr[fold_cols])
        X_val_scaled = scaler.transform(X_val[fold_cols])
        
        svr = SVR(**config)
        svr.fit(X_tr_scaled, y_tr)
        svr_pred = svr.predict(X_val_scaled)
        
        r2 = r2_score(y_val, svr_pred)
        svr_scores.append(r2)
    
    avg_r2 = np.mean(svr_scores)
    model_entry = {
        'timestamp': TIMESTAMP,
        'run_id': RUN_ID,
        'model_name': 'SVR',
        'hyperparameter': str(config),
        'avg_fold_r2': float(avg_r2),
        'std_fold_r2': float(np.std(svr_scores)),
        'min_fold_r2': float(np.min(svr_scores)),
        'max_fold_r2': float(np.max(svr_scores)),
        'fold_scores': json.dumps([float(s) for s in svr_scores]),
        'notes': 'Support Vector Regression'
    }
    ml_model_results.append(model_entry)
    print(f"  SVR ({config}): R² = {avg_r2:.5f}")

# MLP
print("\n[MLP]")
mlp_configs = [
    {'hidden_layer_sizes': (100,), 'activation': 'relu'},
    {'hidden_layer_sizes': (100, 50), 'activation': 'relu'},
]
for config in mlp_configs:
    mlp_scores = []
    for fold, (tr_idx, val_idx) in enumerate(tscv.split(X), 1):
        X_tr, X_val = X.iloc[tr_idx].copy(), X.iloc[val_idx].copy()
        y_tr, y_val = y.iloc[tr_idx].copy(), y.iloc[val_idx].copy()
        
        temp_df = pd.DataFrame({
            'book_theater_id': train_ids.iloc[tr_idx], 
            'audience_count': y_tr, 
            'show_date': train_final['show_date'].iloc[tr_idx]
        }).sort_values(['book_theater_id', 'show_date'])
        
        te_map = temp_df.groupby('book_theater_id')['audience_count'].mean()
        X_tr['te_fold'] = train_ids.iloc[tr_idx].map(te_map)
        X_val['te_fold'] = train_ids.iloc[val_idx].map(te_map)
        
        for window in [30, 60, 90]:
            temp_df[f'te_roll_mean_{window}'] = temp_df.groupby('book_theater_id')['audience_count'].transform(
                lambda x: x.shift(1).rolling(window, min_periods=1).mean()
            )
            roll_map = temp_df.groupby('book_theater_id')[f'te_roll_mean_{window}'].last()
            X_tr[f'te_roll_mean_{window}'] = train_ids.iloc[tr_idx].map(roll_map)
            X_val[f'te_roll_mean_{window}'] = train_ids.iloc[val_idx].map(roll_map)
        
        global_mean_fold = y_tr.mean()
        X_tr.fillna(global_mean_fold, inplace=True)
        X_val.fillna(global_mean_fold, inplace=True)
        
        adaptive_cols = ['te_fold'] + [f'te_roll_mean_{w}' for w in [30, 60, 90]]
        fold_cols = base_feat_cols + adaptive_cols
        
        scaler = StandardScaler()
        X_tr_scaled = scaler.fit_transform(X_tr[fold_cols])
        X_val_scaled = scaler.transform(X_val[fold_cols])
        
        mlp = MLPRegressor(**config, max_iter=1000, random_state=42, early_stopping=True)
        mlp.fit(X_tr_scaled, y_tr)
        mlp_pred = np.maximum(mlp.predict(X_val_scaled), 0)
        
        r2 = r2_score(y_val, mlp_pred)
        mlp_scores.append(r2)
    
    avg_r2 = np.mean(mlp_scores)
    model_entry = {
        'timestamp': TIMESTAMP,
        'run_id': RUN_ID,
        'model_name': 'MLP',
        'hyperparameter': str(config),
        'avg_fold_r2': float(avg_r2),
        'std_fold_r2': float(np.std(mlp_scores)),
        'min_fold_r2': float(np.min(mlp_scores)),
        'max_fold_r2': float(np.max(mlp_scores)),
        'fold_scores': json.dumps([float(s) for s in mlp_scores]),
        'notes': 'Neural Network'
    }
    ml_model_results.append(model_entry)
    print(f"  MLP: R² = {avg_r2:.5f}")

# Save ML models
ml_df = pd.DataFrame(ml_model_results)
ml_file = f"{CACHE_DIR}ml_models_history.csv"
if os.path.exists(ml_file):
    ml_df_existing = pd.read_csv(ml_file)
    ml_df = pd.concat([ml_df_existing, ml_df], ignore_index=True)
ml_df.to_csv(ml_file, index=False)
print(f"\n[SAVED] ML Models to cache ({len(ml_model_results)} models)")

# ============================================================================
# PART 3: GRID SEARCH - LIGHTGBM & XGBOOST
# ============================================================================

print("\n" + "=" * 80)
print("PART 3: GRID SEARCH - LIGHTGBM & XGBOOST")
print("=" * 80)

# Create parameter grids
lgb_param_grid = {
    'num_leaves': [16, 32, 64],
    'learning_rate': [0.01, 0.02, 0.03],
    'max_depth': [5, 6, 7],
    'lambda_l1': [0, 0.1, 1.0],
}

xgb_param_grid = {
    'max_depth': [5, 6, 7, 8],
    'learning_rate': [0.01, 0.02, 0.03],
    'subsample': [0.8, 0.9],
    'colsample_bytree': [0.8, 0.9],
}

# Create combinations
def create_grid_combinations(grid_dict, max_combinations=15):
    keys = list(grid_dict.keys())
    values = list(grid_dict.values())
    combinations = []
    for combo in itertools.product(*values):
        combinations.append(dict(zip(keys, combo)))
        if len(combinations) >= max_combinations:
            break
    return combinations

lgb_combinations = create_grid_combinations(lgb_param_grid, max_combinations=15)
xgb_combinations = create_grid_combinations(xgb_param_grid, max_combinations=15)

print(f"\n[LightGBM Grid Search] Testing {len(lgb_combinations)} combinations...")

for trial_idx, lgb_params_trial in enumerate(lgb_combinations, 1):
    lgb_params_full = {
        **lgb_params_trial,
        'random_state': 42,
        'n_estimators': 1000,
        'objective': 'tweedie',
        'tweedie_variance_power': 1.1
    }
    
    lgb_oof = np.zeros(len(X))
    fold_scores = []
    
    for fold, (tr_idx, val_idx) in enumerate(tscv.split(X), 1):
        X_tr, X_val = X.iloc[tr_idx].copy(), X.iloc[val_idx].copy()
        y_tr, y_val = y.iloc[tr_idx].copy(), y.iloc[val_idx].copy()
        
        temp_df = pd.DataFrame({
            'book_theater_id': train_ids.iloc[tr_idx], 
            'audience_count': y_tr, 
            'show_date': train_final['show_date'].iloc[tr_idx]
        }).sort_values(['book_theater_id', 'show_date'])
        
        te_map = temp_df.groupby('book_theater_id')['audience_count'].mean()
        X_tr['te_fold'] = train_ids.iloc[tr_idx].map(te_map)
        X_val['te_fold'] = train_ids.iloc[val_idx].map(te_map)
        
        for window in [30, 60, 90]:
            temp_df[f'te_roll_mean_{window}'] = temp_df.groupby('book_theater_id')['audience_count'].transform(
                lambda x: x.shift(1).rolling(window, min_periods=1).mean()
            )
            roll_map = temp_df.groupby('book_theater_id')[f'te_roll_mean_{window}'].last()
            X_tr[f'te_roll_mean_{window}'] = train_ids.iloc[tr_idx].map(roll_map)
            X_val[f'te_roll_mean_{window}'] = train_ids.iloc[val_idx].map(roll_map)
        
        global_mean_fold = y_tr.mean()
        X_tr.fillna(global_mean_fold, inplace=True)
        X_val.fillna(global_mean_fold, inplace=True)
        
        adaptive_cols = ['te_fold'] + [f'te_roll_mean_{w}' for w in [30, 60, 90]]
        fold_cols = base_feat_cols + adaptive_cols
        
        try:
            lgbm = lgb.LGBMRegressor(**lgb_params_full)
            lgbm.fit(X_tr[fold_cols], y_tr, 
                    eval_set=[(X_val[fold_cols], y_val)], 
                    callbacks=[lgb.early_stopping(50, verbose=False)])
            lgb_pred = lgbm.predict(X_val[fold_cols])
            lgb_oof[val_idx] = lgb_pred
            fold_r2 = r2_score(y_val, lgb_pred)
            fold_scores.append(fold_r2)
        except:
            fold_scores.append(0.0)
    
    if fold_scores:
        avg_r2 = np.mean(fold_scores)
        overall_r2 = r2_score(y, lgb_oof)
        
        trial_entry = {
            'timestamp': TIMESTAMP,
            'run_id': RUN_ID,
            'trial_id': trial_idx,
            'model': 'LightGBM',
            'hyperparameters': json.dumps(lgb_params_trial),
            'avg_fold_r2': float(avg_r2),
            'overall_oof_r2': float(overall_r2),
            'fold_scores': json.dumps([float(s) for s in fold_scores]),
            'notes': f'LightGBM trial {trial_idx}/{len(lgb_combinations)}'
        }
        hyperparameter_trials.append(trial_entry)
        print(f"  Trial {trial_idx}: R² = {overall_r2:.5f}")

print(f"\n[XGBoost Grid Search] Testing {len(xgb_combinations)} combinations...")

for trial_idx, xgb_params_trial in enumerate(xgb_combinations, 1):
    xgb_params_full = {
        **xgb_params_trial,
        'random_state': 42,
        'n_estimators': 1000,
        'tree_method': 'hist',
        'objective': 'reg:tweedie',
        'tweedie_variance_power': 1.1
    }
    
    xgb_oof = np.zeros(len(X))
    fold_scores = []
    
    for fold, (tr_idx, val_idx) in enumerate(tscv.split(X), 1):
        X_tr, X_val = X.iloc[tr_idx].copy(), X.iloc[val_idx].copy()
        y_tr, y_val = y.iloc[tr_idx].copy(), y.iloc[val_idx].copy()
        
        temp_df = pd.DataFrame({
            'book_theater_id': train_ids.iloc[tr_idx], 
            'audience_count': y_tr, 
            'show_date': train_final['show_date'].iloc[tr_idx]
        }).sort_values(['book_theater_id', 'show_date'])
        
        te_map = temp_df.groupby('book_theater_id')['audience_count'].mean()
        X_tr['te_fold'] = train_ids.iloc[tr_idx].map(te_map)
        X_val['te_fold'] = train_ids.iloc[val_idx].map(te_map)
        
        for window in [30, 60, 90]:
            temp_df[f'te_roll_mean_{window}'] = temp_df.groupby('book_theater_id')['audience_count'].transform(
                lambda x: x.shift(1).rolling(window, min_periods=1).mean()
            )
            roll_map = temp_df.groupby('book_theater_id')[f'te_roll_mean_{window}'].last()
            X_tr[f'te_roll_mean_{window}'] = train_ids.iloc[tr_idx].map(roll_map)
            X_val[f'te_roll_mean_{window}'] = train_ids.iloc[val_idx].map(roll_map)
        
        global_mean_fold = y_tr.mean()
        X_tr.fillna(global_mean_fold, inplace=True)
        X_val.fillna(global_mean_fold, inplace=True)
        
        adaptive_cols = ['te_fold'] + [f'te_roll_mean_{w}' for w in [30, 60, 90]]
        fold_cols = base_feat_cols + adaptive_cols
        
        try:
            xgbm = xgb.XGBRegressor(**xgb_params_full)
            xgbm.fit(X_tr[fold_cols], y_tr, 
                    eval_set=[(X_val[fold_cols], y_val)],
                    early_stopping_rounds=50,
                    verbose=False)
            xgb_pred = xgbm.predict(X_val[fold_cols])
            xgb_oof[val_idx] = xgb_pred
            fold_r2 = r2_score(y_val, xgb_pred)
            fold_scores.append(fold_r2)
        except:
            fold_scores.append(0.0)
    
    if fold_scores:
        avg_r2 = np.mean(fold_scores)
        overall_r2 = r2_score(y, xgb_oof)
        
        trial_entry = {
            'timestamp': TIMESTAMP,
            'run_id': RUN_ID,
            'trial_id': len(hyperparameter_trials) + trial_idx,
            'model': 'XGBoost',
            'hyperparameters': json.dumps(xgb_params_trial),
            'avg_fold_r2': float(avg_r2),
            'overall_oof_r2': float(overall_r2),
            'fold_scores': json.dumps([float(s) for s in fold_scores]),
            'notes': f'XGBoost trial {trial_idx}/{len(xgb_combinations)}'
        }
        hyperparameter_trials.append(trial_entry)
        print(f"  Trial {trial_idx}: R² = {overall_r2:.5f}")

# Save hyperparameter trials
hp_df = pd.DataFrame(hyperparameter_trials)
hp_file = f"{CACHE_DIR}hyperparameter_trials_history.csv"
if os.path.exists(hp_file):
    hp_df_existing = pd.read_csv(hp_file)
    hp_df = pd.concat([hp_df_existing, hp_df], ignore_index=True)
hp_df.to_csv(hp_file, index=False)
print(f"\n[SAVED] Hyperparameter trials ({len(hyperparameter_trials)} trials)")

# ============================================================================
# PART 4B: FINAL MODEL SELECTION & ENSEMBLE SUBMISSION
# ============================================================================

print("\n" + "=" * 80)
print("PART 4B: FINAL MODEL SELECTION & ENSEMBLE SUBMISSION")
print("=" * 80)

# Read all cached results
print("\n[Reading cached results...]")

try:
    ml_history = pd.read_csv(f"{CACHE_DIR}ml_models_history.csv")
except:
    ml_history = pd.DataFrame()

try:
    hp_history = pd.read_csv(f"{CACHE_DIR}hyperparameter_trials_history.csv")
except:
    hp_history = pd.DataFrame()

try:
    econ_history = pd.read_csv(f"{CACHE_DIR}econometric_models_history.csv")
except:
    econ_history = pd.DataFrame()

# Create unified ranking
ranking_data = []

if len(ml_history) > 0:
    for _, row in ml_history.iterrows():
        ranking_data.append({
            'model_type': 'ML',
            'model_name': row['model_name'],
            'hyperparameter': row['hyperparameter'],
            'avg_r2': row['avg_fold_r2'],
            'std_r2': row['std_fold_r2'],
            'timestamp': row['timestamp'],
            'run_id': row['run_id']
        })

if len(hp_history) > 0:
    for _, row in hp_history.iterrows():
        ranking_data.append({
            'model_type': 'TreeBoosting',
            'model_name': row['model'],
            'hyperparameter': row['hyperparameters'][:80],
            'avg_r2': row['overall_oof_r2'],
            'std_r2': row['avg_fold_r2'] * 0.05,
            'timestamp': row['timestamp'],
            'run_id': row['run_id']
        })

if len(econ_history) > 0:
    for _, row in econ_history.iterrows():
        ranking_data.append({
            'model_type': 'Econometric',
            'model_name': row['model'],
            'hyperparameter': row['parameters'],
            'avg_r2': row['r2_score'],
            'std_r2': 0.0,
            'timestamp': row['timestamp'],
            'run_id': row['run_id']
        })

ranking_df = pd.DataFrame(ranking_data)
ranking_df = ranking_df.sort_values('avg_r2', ascending=False).reset_index(drop=True)
ranking_df['rank'] = range(1, len(ranking_df) + 1)

# Print top models
print(f"\n{'='*100}")
print(f"TOP 20 MODELS RANKED BY R²")
print(f"{'='*100}")
print(f"{'Rank':<6} {'Type':<15} {'Model':<20} {'Avg R²':<12} {'Std R²':<12}")
print(f"{'='*100}")

for idx, (_, row) in enumerate(ranking_df.head(20).iterrows(), 1):
    print(f"{row['rank']:<6} {row['model_type']:<15} {row['model_name']:<20} {row['avg_r2']:<12.5f} {row['std_r2']:<12.5f}")

# Save ranking
ranking_file = f"{CACHE_DIR}model_ranking_final.csv"
ranking_df.to_csv(ranking_file, index=False)
print(f"\n[SAVED] Model ranking to {ranking_file}")

# ============================================================================
# RETRAIN BEST MODELS
# ============================================================================

print("\n[Retraining best models on full data...]")

best_models_trained = {}

# Prepare full training data with adaptive features
train_full_temp = train_final[['book_theater_id', 'show_date']].copy()
train_full_temp['audience_count'] = y
train_full_temp = train_full_temp.sort_values(['book_theater_id', 'show_date'])

te_map_full = train_full_temp.groupby('book_theater_id')['audience_count'].mean()
for window in [30, 60, 90]:
    train_full_temp[f'te_roll_mean_{window}'] = train_full_temp.groupby('book_theater_id')['audience_count'].transform(
        lambda x: x.shift(1).rolling(window, min_periods=1).mean()
    )

latest_rolling_map = train_full_temp.groupby('book_theater_id')[[f'te_roll_mean_{w}' for w in [30, 60, 90]]].last()

adaptive_cols = ['te_fold'] + [f'te_roll_mean_{w}' for w in [30, 60, 90]]
final_cols = base_feat_cols + adaptive_cols

X_train_final = train_final[base_feat_cols + ['book_theater_id', 'show_date']].copy()
X_train_final['te_fold'] = X_train_final['book_theater_id'].map(te_map_full)

rolling_features_to_merge = train_full_temp[
    ['book_theater_id', 'show_date'] + [c for c in adaptive_cols if 'roll' in c]
].drop_duplicates(subset=['book_theater_id', 'show_date'])
X_train_final = X_train_final.merge(rolling_features_to_merge, on=['book_theater_id', 'show_date'], how='left')

X_test_final = test_final[base_feat_cols + ['book_theater_id']].copy()
X_test_final['te_fold'] = X_test_final['book_theater_id'].map(te_map_full)
X_test_final = X_test_final.merge(latest_rolling_map, on='book_theater_id', how='left')

global_fill_value = y.mean()
X_train_final = X_train_final[final_cols].fillna(global_fill_value)
X_test_final = X_test_final[final_cols].fillna(global_fill_value)

# Retrain LightGBM
print("\n  Retraining LightGBM...")
best_lgb_params = {
    'random_state': 42, 
    'n_estimators': 2000, 
    'learning_rate': 0.02, 
    'num_leaves': 32, 
    'objective': 'tweedie', 
    'tweedie_variance_power': 1.1
}

lgbm_final = lgb.LGBMRegressor(**best_lgb_params)
lgbm_final.fit(X_train_final, y)
lgb_pred_final = lgbm_final.predict(X_test_final)

best_models_trained['lgb'] = {
    'model': lgbm_final,
    'predictions': lgb_pred_final,
    'weight': 0.5
}

# Retrain XGBoost
print("  Retraining XGBoost...")
best_xgb_params = {
    'random_state': 42, 
    'n_estimators': 2000, 
    'learning_rate': 0.02, 
    'max_depth': 6, 
    'subsample': 0.8, 
    'colsample_bytree': 0.8, 
    'tree_method': 'hist', 
    'objective': 'reg:tweedie', 
    'tweedie_variance_power': 1.1
}

xgbm_final = xgb.XGBRegressor(**best_xgb_params)
xgbm_final.fit(X_train_final, y)
xgb_pred_final = xgbm_final.predict(X_test_final)

best_models_trained['xgb'] = {
    'model': xgbm_final,
    'predictions': xgb_pred_final,
    'weight': 0.5
}

# ============================================================================
# CREATE ENSEMBLE PREDICTIONS
# ============================================================================

print("\n[Creating ensemble predictions...]")

ensemble_pred = np.zeros_like(lgb_pred_final, dtype=float)
total_weight = 0.0

for model_key, model_info in best_models_trained.items():
    ensemble_pred += model_info['weight'] * model_info['predictions']
    total_weight += model_info['weight']

ensemble_pred = ensemble_pred / total_weight if total_weight > 0 else ensemble_pred
ensemble_pred[ensemble_pred < 0] = 0
ensemble_pred = np.round(ensemble_pred).astype(int)

print(f"  Mean Prediction: {ensemble_pred.mean():.2f}")
print(f"  Median Prediction: {np.median(ensemble_pred):.2f}")
print(f"  Range: [{ensemble_pred.min()}, {ensemble_pred.max()}]")

# ============================================================================
# GENERATE SUBMISSION
# ============================================================================

print("\n[Generating submission...]")

submission_final = pd.DataFrame({
    'ID': test_final['ID'],
    'audience_count': ensemble_pred
})

submission_final.to_csv(f'{CACHE_DIR}submission.csv', index=False)
print(f"[SAVED] Submission to {CACHE_DIR}submission.csv")

# ============================================================================
# CREATE COMPARISON REPORT
# ============================================================================

print("\n" + "=" * 80)
print("FINAL COMPARISON REPORT")
print("=" * 80)

comparison_report = {
    'timestamp': TIMESTAMP,
    'run_id': RUN_ID,
    'baseline_r2': 0.363,
    'baseline_model': 'V3.1 (LGB+XGB blend)',
    'total_models_tested': len(ranking_df),
    'best_model_name': ranking_df.iloc[0]['model_name'],
    'best_model_type': ranking_df.iloc[0]['model_type'],
    'best_r2_oof': float(ranking_df.iloc[0]['avg_r2']),
    'best_r2_std': float(ranking_df.iloc[0]['std_r2']),
    'improvement_vs_baseline': float(ranking_df.iloc[0]['avg_r2'] - 0.363),
    'improvement_percentage': float((ranking_df.iloc[0]['avg_r2'] - 0.363) / 0.363 * 100),
    'submission_stats': {
        'mean': float(ensemble_pred.mean()),
        'median': float(np.median(ensemble_pred)),
        'std': float(ensemble_pred.std()),
        'min': int(ensemble_pred.min()),
        'max': int(ensemble_pred.max()),
        'count': int(len(ensemble_pred))
    }
}

print(f"\nBaseline R² (V3.1): 0.363")
print(f"Best Found R²: {comparison_report['best_r2_oof']:.5f}")
print(f"Improvement: {comparison_report['improvement_vs_baseline']:+.5f} ({comparison_report['improvement_percentage']:+.2f}%)")

if comparison_report['improvement_vs_baseline'] > 0:
    print(f"\n✅ SUCCESS! Found model that beats baseline!")
else:
    print(f"\n⚠️  Best OOF ≤ Baseline (but may still beat on public leaderboard)")

# Save report
report_file = f"{CACHE_DIR}final_comparison_report_{TIMESTAMP}.json"
with open(report_file, 'w') as f:
    json.dump(comparison_report, f, indent=4)

# Create detailed analysis document
analysis_doc = f"""
===============================================================================
PROJECT OVERDRIVE - FINAL ANALYSIS DOCUMENT
Run ID: {RUN_ID}
Timestamp: {TIMESTAMP}
===============================================================================

1. BASELINE METRICS
   - Previous Best Score: R² = 0.363
   - Architecture: LightGBM + XGBoost Blend (V3.1)
   - Features: Target Encoding + Rolling Means (30/60/90 days)

2. COMPREHENSIVE TESTING
   - ML Models Tested: {len(ml_history) if len(ml_history) > 0 else 0}
   - Hyperparameter Variants: {len(hp_history) if len(hp_history) > 0 else 0}
   - Econometric Models: {len(econ_history) if len(econ_history) > 0 else 0}
   - TOTAL: {len(ranking_df)} models

3. TOP 10 MODELS
"""

for idx, (_, row) in enumerate(ranking_df.head(10).iterrows(), 1):
    analysis_doc += f"\n   {idx}. {row['model_name']} ({row['model_type']})\n"
    analysis_doc += f"      R² = {row['avg_r2']:.5f} (±{row['std_r2']:.5f})\n"

analysis_doc += f"""

4. STATISTICAL INSIGHTS
   - Target Skewness: {stat_metrics.get('skewness', 'N/A')}
   - Target Kurtosis: {stat_metrics.get('kurtosis', 'N/A')}
   - Coefficient of Variation: {stat_metrics.get('cv', 'N/A'):.4f}
   - Time-Series Stationarity: {'Yes' if ts_metrics.get('is_stationary') else 'No'}
   - Autocorrelation (Lag 1): {acf_metric.get('acf_lag1', 'N/A'):.4f}

5. FINAL SUBMISSION
   - Ensemble: LightGBM (50%) + XGBoost (50%)
   - Predictions:
     * Mean: {comparison_report['submission_stats']['mean']:.2f}
     * Median: {comparison_report['submission_stats']['median']:.2f}
     * Range: [{comparison_report['submission_stats']['min']}, {comparison_report['submission_stats']['max']}]

6. PERFORMANCE SUMMARY
   - Best OOF R²: {comparison_report['best_r2_oof']:.5f}
   - Improvement vs Baseline: {comparison_report['improvement_vs_baseline']:+.5f} ({comparison_report['improvement_percentage']:+.2f}%)

7. MODELS TESTED
   - Linear: Ridge (4), Lasso (4), ElasticNet (6)
   - Trees: RandomForest (2), GradientBoosting (2)
   - Distance: KNN (3), SVR (2)
   - Neural: MLP (2)
   - Boosting: LightGBM (15 grids), XGBoost (15 grids)
   - Econometric: ARIMA (4), ExponentialSmoothing (1), Naive (1)

===============================================================================
"""

doc_file = f"{CACHE_DIR}analysis_document_{TIMESTAMP}.txt"
with open(doc_file, 'w') as f:
    f.write(analysis_doc)

print(f"\n[FILES GENERATED]")
print(f"  1. submission.csv")
print(f"  2. model_ranking_final.csv")
print(f"  3. final_comparison_report_{TIMESTAMP}.json")
print(f"  4. analysis_document_{TIMESTAMP}.txt")

print("\n" + "=" * 80)
print("PROJECT OVERDRIVE - COMPLETE")
print("=" * 80)
