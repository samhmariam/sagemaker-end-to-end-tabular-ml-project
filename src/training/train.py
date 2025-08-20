"""Training script for fraud detection model using SageMaker XGBoost."""

import argparse
import joblib
import json
import logging
import os
import pandas as pd
import numpy as np
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from sklearn.preprocessing import LabelEncoder
import xgboost as xgb

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser()
    
    # SageMaker specific arguments
    parser.add_argument('--model-dir', type=str, default=os.environ.get('SM_MODEL_DIR'))
    parser.add_argument('--train', type=str, default=os.environ.get('SM_CHANNEL_TRAIN'))
    parser.add_argument('--validation', type=str, default=os.environ.get('SM_CHANNEL_VALIDATION'))
    parser.add_argument('--test', type=str, default=os.environ.get('SM_CHANNEL_TEST'))
    
    # Hyperparameters
    parser.add_argument('--max_depth', type=int, default=6)
    parser.add_argument('--eta', type=float, default=0.2)
    parser.add_argument('--gamma', type=float, default=4)
    parser.add_argument('--min_child_weight', type=int, default=6)
    parser.add_argument('--subsample', type=float, default=0.8)
    parser.add_argument('--objective', type=str, default='binary:logistic')
    parser.add_argument('--num_round', type=int, default=100)
    parser.add_argument('--eval_metric', type=str, default='auc')
    parser.add_argument('--early_stopping_rounds', type=int, default=10)
    
    # Use parse_known_args to ignore unknown args injected by SageMaker/HPO (e.g., _tuning_objective_metric)
    args, _ = parser.parse_known_args()
    return args


def load_data(data_path: str, target_col: str = 'fraud'):
    """Load data from a CSV file within a directory or a direct CSV path.

    Rules:
    - If data_path is a directory, prefer train.csv, then validation.csv, then test.csv; otherwise, any .csv in the dir.
    - If data_path is a file, read it directly.
    - Ensure the target column exists and is binary 0/1.
    """
    logger.info(f"Loading data from {data_path}")

    csv_path = None
    # If a directory is provided, try to pick a sensible CSV file
    if os.path.isdir(data_path):
        preferred = ['train.csv', 'validation.csv', 'test.csv']
        for name in preferred:
            candidate = os.path.join(data_path, name)
            if os.path.exists(candidate):
                csv_path = candidate
                break
        if csv_path is None:
            # Fallback: pick any CSV in the directory
            for fname in os.listdir(data_path):
                if fname.lower().endswith('.csv'):
                    csv_path = os.path.join(data_path, fname)
                    break
    elif os.path.isfile(data_path) and data_path.lower().endswith('.csv'):
        csv_path = data_path

    if not csv_path:
        raise FileNotFoundError(f"No CSV file found at {data_path}")

    logger.info(f"Found CSV file: {csv_path}")

    # Read CSV with error handling for malformed data
    try:
        df = pd.read_csv(csv_path)
        logger.info(f"Successfully loaded CSV with shape: {df.shape}")
    except pd.errors.ParserError as e:
        logger.warning(f"Initial CSV parsing failed: {e}")
        logger.info("Attempting to read CSV with error handling...")
        try:
            # Try with more robust parsing options
            df = pd.read_csv(csv_path, quoting=1, on_bad_lines='skip', encoding='utf-8')
            logger.info(f"Successfully loaded CSV with error handling. Shape: {df.shape}")
        except Exception:
            try:
                # Try with different separator detection
                df = pd.read_csv(csv_path, on_bad_lines='skip', encoding='utf-8', sep=None, engine='python')
                logger.info(f"Successfully loaded CSV with sep detection. Shape: {df.shape}")
            except Exception:
                # Final fallback: skip bad lines and use basic parsing
                df = pd.read_csv(csv_path, on_bad_lines='skip', encoding='utf-8')
                logger.info(f"Successfully loaded CSV with fallback parsing. Shape: {df.shape}")

    logger.info(f"CSV columns: {list(df.columns)}")
    logger.info(f"Data types:\n{df.dtypes}")

    if target_col not in df.columns:
        raise KeyError(f"Target column '{target_col}' not found in {csv_path}. Columns: {list(df.columns)}")

    # Separate features and target
    X = df.drop(columns=[target_col])
    y_raw = df[target_col]

    # Handle missing values in target column first
    if y_raw.isnull().any():
        logger.warning(f"Found {y_raw.isnull().sum()} missing values in target column. Dropping these rows.")
        valid_indices = ~y_raw.isnull()
        X = X.loc[valid_indices]
        y_raw = y_raw.loc[valid_indices]
        df = df.loc[valid_indices]

    # Normalize labels to 0/1 for binary:logistic
    mapping = {
        True: 1, False: 0,
        'true': 1, 'false': 0,
        'True': 1, 'False': 0,
        'yes': 1, 'no': 0,
        'Yes': 1, 'No': 0,
        'Y': 1, 'N': 0,
        '1': 1, '0': 0,
        1: 1, 0: 0,
        1.0: 1, 0.0: 0
    }
    if y_raw.dtype == bool or y_raw.dtype == np.bool_:
        y = y_raw.astype(int)
    elif y_raw.dtype == object:
        y = y_raw.map(lambda v: mapping.get(v, v))
    else:
        y = y_raw

    # Try coercion to numeric and validate
    y = pd.to_numeric(y, errors='coerce')
    if y.isnull().any():
        bad_indices = y.isnull()
        bad_values = y_raw[bad_indices].unique()[:5]
        logger.error(f"Found non-numeric labels that cannot be coerced: {bad_values}")
        logger.error(f"Sample of problematic rows:\n{df[bad_indices].head()}")
        raise ValueError(f"Found non-numeric labels that cannot be coerced: {bad_values}")

    unique_vals = set(pd.unique(y))
    if not unique_vals.issubset({0, 1, 0.0, 1.0}):
        raise ValueError(
            f"Labels must be binary (0/1) for 'binary:logistic'. Found values: {sorted(unique_vals)}"
        )

    y = y.astype(int)

    # Preprocess features to handle categorical variables
    X = preprocess_features(X)

    logger.info(f"Loaded {len(df)} records with {len(X.columns)} features from {os.path.basename(csv_path)}")
    return X, y


def preprocess_features(X):
    """Preprocess features to handle categorical variables and missing values."""
    logger.info("Preprocessing features...")
    X = X.copy()
    
    # Log initial state
    logger.info(f"Initial feature shape: {X.shape}")
    logger.info(f"Initial dtypes: {X.dtypes.value_counts().to_dict()}")
    
    # Handle missing values
    numeric_cols = X.select_dtypes(include=[np.number]).columns
    categorical_cols = X.select_dtypes(include=['object']).columns
    
    logger.info(f"Numeric columns: {len(numeric_cols)}, Categorical columns: {len(categorical_cols)}")
    
    # Fill missing values
    for col in numeric_cols:
        if X[col].isnull().any():
            missing_count = X[col].isnull().sum()
            logger.info(f"Filling {missing_count} missing values in numeric column '{col}' with median")
            X[col] = X[col].fillna(X[col].median())
    
    for col in categorical_cols:
        if X[col].isnull().any():
            missing_count = X[col].isnull().sum()
            logger.info(f"Filling {missing_count} missing values in categorical column '{col}' with 'Unknown'")
            X[col] = X[col].fillna('Unknown')
    
    # Encode categorical variables
    for col in categorical_cols:
        try:
            le = LabelEncoder()
            unique_vals = X[col].nunique()
            logger.info(f"Encoding categorical column '{col}' with {unique_vals} unique values")
            X[col] = le.fit_transform(X[col].astype(str))
        except Exception as e:
            logger.warning(f"Failed to encode column '{col}': {e}. Converting to numeric.")
            X[col] = pd.to_numeric(X[col], errors='coerce').fillna(0)
    
    # Ensure all columns are numeric
    for col in X.columns:
        if X[col].dtype == 'object':
            logger.warning(f"Column '{col}' is still object type. Converting to numeric.")
            X[col] = pd.to_numeric(X[col], errors='coerce')
            X[col] = X[col].fillna(0)
    
    # Final validation
    if X.isnull().any().any():
        logger.warning("Still have missing values after preprocessing. Filling with 0.")
        X = X.fillna(0)
    
    logger.info(f"Preprocessing complete. Final shape: {X.shape}")
    logger.info(f"Final dtypes: {X.dtypes.value_counts().to_dict()}")
    return X


def validate_training_data(X, y):
    """Validate training data before model training."""
    logger.info("Validating training data...")
    
    # Check for empty dataset
    if len(X) == 0 or len(y) == 0:
        raise ValueError("Training data is empty")
    
    # Check for mismatched sizes
    if len(X) != len(y):
        raise ValueError(f"Feature and target size mismatch: X={len(X)}, y={len(y)}")
    
    # Check for all-NaN columns
    nan_cols = X.columns[X.isnull().all()].tolist()
    if nan_cols:
        logger.warning(f"Dropping columns with all NaN values: {nan_cols}")
        X = X.drop(columns=nan_cols)
    
    # Check for constant columns
    constant_cols = []
    for col in X.columns:
        if X[col].nunique() <= 1:
            constant_cols.append(col)
    if constant_cols:
        logger.warning(f"Found constant columns (will be dropped by XGBoost): {constant_cols}")
    
    # Check target distribution
    target_dist = y.value_counts()
    logger.info(f"Target distribution: {target_dist.to_dict()}")
    
    if len(target_dist) < 2:
        raise ValueError(f"Target has only one class: {target_dist.index.tolist()}")
    
    # Check for extremely imbalanced data
    min_class_size = target_dist.min()
    if min_class_size < 2:
        logger.warning(f"Very small minority class size: {min_class_size}")
    
    logger.info(f"Data validation passed. X shape: {X.shape}, y shape: {y.shape}")
    return X, y


def train_model(args, X_train, y_train, X_val, y_val):
    """Train XGBoost model."""
    logger.info("Training XGBoost model...")
    
    # Validate data before training
    X_train, y_train = validate_training_data(X_train, y_train)
    X_val, y_val = validate_training_data(X_val, y_val)
    
    # Ensure consistent columns between train and validation
    common_cols = X_train.columns.intersection(X_val.columns)
    if len(common_cols) != len(X_train.columns) or len(common_cols) != len(X_val.columns):
        logger.warning("Train and validation sets have different columns. Using intersection.")
        X_train = X_train[common_cols]
        X_val = X_val[common_cols]
    
    # Create DMatrix for XGBoost
    dtrain = xgb.DMatrix(X_train, label=y_train)
    dval = xgb.DMatrix(X_val, label=y_val)
    
    # Set parameters
    params = {
        'max_depth': args.max_depth,
        'eta': args.eta,
        'gamma': args.gamma,
        'min_child_weight': args.min_child_weight,
        'subsample': args.subsample,
        'objective': args.objective,
        'eval_metric': args.eval_metric,
        'seed': 42
    }
    
    # Train model
    watchlist = [(dtrain, 'train'), (dval, 'validation')]
    model = xgb.train(
        params=params,
        dtrain=dtrain,
        num_boost_round=args.num_round,
        evals=watchlist,
        early_stopping_rounds=args.early_stopping_rounds,
        # Enable periodic logging so SageMaker HPO can regex metrics from stdout
        verbose_eval=10
    )
    
    logger.info("Model training completed")
    return model


def evaluate_model(model, X_test, y_test):
    """Evaluate model performance."""
    logger.info("Evaluating model...")
    
    dtest = xgb.DMatrix(X_test)
    y_pred_proba = model.predict(dtest)
    y_pred = (y_pred_proba > 0.5).astype(int)
    
    metrics = {
        'accuracy': accuracy_score(y_test, y_pred),
        'precision': precision_score(y_test, y_pred),
        'recall': recall_score(y_test, y_pred),
        'f1_score': f1_score(y_test, y_pred),
        'roc_auc': roc_auc_score(y_test, y_pred_proba)
    }
    
    logger.info(f"Model metrics: {metrics}")
    return metrics


def save_model(model, model_dir):
    """Save trained model."""
    logger.info(f"Saving model to {model_dir}")
    
    # Save XGBoost model
    model_path = os.path.join(model_dir, 'xgboost-model')
    model.save_model(model_path)
    
    # Save as joblib for compatibility
    joblib.dump(model, os.path.join(model_dir, 'model.joblib'))
    
    logger.info("Model saved successfully")


def model_fn(model_dir):
    """Load model for inference (SageMaker requirement)."""
    model_path = os.path.join(model_dir, 'model.joblib')
    model = joblib.load(model_path)
    return model


def input_fn(request_body, content_type='text/csv'):
    """Parse input data for inference (SageMaker requirement)."""
    if content_type == 'text/csv':
        df = pd.read_csv(request_body)
        return df.values
    else:
        raise ValueError(f"Unsupported content type: {content_type}")


def predict_fn(input_data, model):
    """Make predictions (SageMaker requirement)."""
    dmatrix = xgb.DMatrix(input_data)
    predictions = model.predict(dmatrix)
    return predictions


def output_fn(prediction, accept='text/csv'):
    """Format output (SageMaker requirement)."""
    if accept == 'text/csv':
        return '\n'.join([str(pred) for pred in prediction])
    else:
        raise ValueError(f"Unsupported accept type: {accept}")


def main():
    """Main training function."""
    args = parse_args()
    
    try:
        # Load training data
        X_train, y_train = load_data(args.train)
        
        # Load validation data
        X_val, y_val = load_data(args.validation)
        
        # Train model
        model = train_model(args, X_train, y_train, X_val, y_val)

        # Explicitly emit validation AUC for HPO metric parsing
        try:
            dval_for_metric = xgb.DMatrix(X_val)
            y_val_proba = model.predict(dval_for_metric)
            val_auc = roc_auc_score(y_val, y_val_proba)
            # Print in a simple "key=value" form and a "key:value" form to match common regexes
            print(f"validation_auc={val_auc:.6f}")
            print(f"validation-auc:{val_auc:.6f}")
        except Exception as metric_err:
            logger.warning(f"Could not compute/emit validation AUC: {metric_err}")
        
        # Evaluate on test set if available
        if args.test and os.path.exists(args.test):
            X_test, y_test = load_data(args.test)
            metrics = evaluate_model(model, X_test, y_test)
            
            # Save metrics (flat) for general use
            with open(os.path.join(args.model_dir, 'metrics.json'), 'w') as f:
                json.dump(metrics, f)

            # Save evaluation.json with nested structure expected by pipeline
            evaluation_payload = {"metrics": metrics}
            with open(os.path.join(args.model_dir, 'evaluation.json'), 'w') as f:
                json.dump(evaluation_payload, f)
        
        # Save model
        save_model(model, args.model_dir)
        
        logger.info("Training completed successfully")
        
    except Exception as e:
        logger.error(f"Training failed: {str(e)}")
        raise


if __name__ == '__main__':
    main()
