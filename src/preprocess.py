# src/preprocess.py
import pandas as pd
import numpy as np

from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer

# Custom transformers

class FeatureEngineer(BaseEstimator, TransformerMixin):
    """Custom transformer to create derived features"""
    
    def fit(self, X, y=None):
        return self
    
    def transform(self, X):
        X = X.copy()
        
        # Binary flags from services
        X['HasInternet']          = (X['InternetService'] != 'No').astype(int)
        X['HasTechSupport']       = (X['TechSupport'] == 'Yes').astype(int)
        X['HasOnlineSecurity']    = (X['OnlineSecurity'] == 'Yes').astype(int)
        X['HasOnlineBackup']      = (X['OnlineBackup'] == 'Yes').astype(int)
        X['HasDeviceProtection']  = (X['DeviceProtection'] == 'Yes').astype(int)
        X['HasStreaming']         = ((X['StreamingTV'] == 'Yes') | (X['StreamingMovies'] == 'Yes')).astype(int)
        
        # Grouped services (protection bundle)
        X['HasProtectionBundle'] = (
            (X['OnlineSecurity'] == 'Yes') |
            (X['OnlineBackup'] == 'Yes') |
            (X['DeviceProtection'] == 'Yes')
        ).astype(int)
        
        # Tenure groups (useful for non-linear effects)
        X['TenureGroup'] = pd.cut(
            X['tenure'],
            bins=[-1, 6, 12, 24, 36, 48, 60, 999],
            labels=['0-6', '7-12', '13-24', '25-36', '37-48', '49-60', '60+']
        ).astype(object)
        
        # MonthlyCharges categories (sometimes helpful)
        X['MonthlyChargesGroup'] = pd.cut(
            X['MonthlyCharges'],
            bins=[0, 30, 50, 70, 90, 120, 999],
            labels=['0-30', '31-50', '51-70', '71-90', '91-120', '120+']
        ).astype(object)
        
        return X


class TotalChargesCleaner(BaseEstimator, TransformerMixin):
    """Handle TotalCharges conversion & missing values"""
    
    def fit(self, X, y=None):
        return self
    
    def transform(self, X):
        X = X.copy()
        X['TotalCharges'] = pd.to_numeric(X['TotalCharges'], errors='coerce')
        return X


# Define column groups

# After feature engineering these will exist
NUMERIC_FEATURES = [
    'tenure', 'MonthlyCharges', 'TotalCharges'
]

CATEGORICAL_FEATURES = [
    'gender', 'SeniorCitizen', 'Partner', 'Dependents',
    'PhoneService', 'MultipleLines', 'InternetService',
    'OnlineSecurity', 'OnlineBackup', 'DeviceProtection',
    'TechSupport', 'StreamingTV', 'StreamingMovies',
    'Contract', 'PaperlessBilling', 'PaymentMethod',
    # newly created:
    'TenureGroup', 'MonthlyChargesGroup'
]

BINARY_FEATURES = [          # will be treated as numeric 0/1 after creation
    'HasInternet', 'HasTechSupport', 'HasOnlineSecurity',
    'HasOnlineBackup', 'HasDeviceProtection', 'HasStreaming',
    'HasProtectionBundle'
]

def build_preprocessor(drop_columns=True):
    """
    Robust preprocessor with explicit imputation everywhere needed
    """
    
    # Step 1: Force clean TotalCharges very early
    cleaners = Pipeline([
        ('clean_total', TotalChargesCleaner()),                      # pd.to_numeric + coerce
        # ('impute_total_early', SimpleImputer(strategy='median'))    # immediate safety net
    ])
    
    # Step 2: Feature engineering (should not introduce NaNs)
    feature_engineer = FeatureEngineer()
    
    # Step 3: Full ColumnTransformer with imputation in EVERY branch
    numeric_transformer = Pipeline([
        ('imputer', SimpleImputer(strategy='median')),   # catches anything missed
        ('scaler', StandardScaler())
    ])
    
    categorical_transformer = Pipeline([
        ('imputer', SimpleImputer(strategy='constant', fill_value='missing')),
        ('onehot', OneHotEncoder(drop='first', handle_unknown='ignore', sparse_output=False))
    ])
    
    preprocessor = Pipeline([
        ('cleaner', cleaners),
        ('engineer', feature_engineer),
        ('columns', ColumnTransformer([
            ('num', numeric_transformer, NUMERIC_FEATURES),
            ('cat', categorical_transformer, CATEGORICAL_FEATURES),
            ('bin', 'passthrough', BINARY_FEATURES),
        ]))
    ])
    
    return preprocessor
# def build_preprocessor(drop_columns=True):
#     """
#     Returns a full scikit-learn ColumnTransformer pipeline.
#     Use drop_columns=False if you want to keep original service columns.
#     """
    
#     # Step 1: clean TotalCharges
#     cleaners = Pipeline([
#         ('clean_total', TotalChargesCleaner()),
#         # ('impute_total', SimpleImputer(strategy='median'))  # very few missings anyway
#     ])
    
#     # Step 2: create new features
#     feature_engineer = FeatureEngineer()
    
#     # Step 3: preprocessing per type
#     numeric_transformer = Pipeline([
#         ('imputer', SimpleImputer(strategy='median')),
#         ('scaler', StandardScaler())
#     ])
    
#     categorical_transformer = Pipeline([
#         ('imputer', SimpleImputer(strategy='constant', fill_value='missing')),
#         ('onehot', OneHotEncoder(drop='first', handle_unknown='ignore', sparse_output=False))
#     ])
    
#     # Combine
#     preprocessor = Pipeline([
#         ('cleaner', cleaners),
#         ('engineer', feature_engineer),
#         ('columns', ColumnTransformer([
#             ('num', numeric_transformer, NUMERIC_FEATURES),
#             ('cat', categorical_transformer, CATEGORICAL_FEATURES),
#             ('bin','passthrough', BINARY_FEATURES)
#         ]))
#     ])
    
#     return preprocessor
