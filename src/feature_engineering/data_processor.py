"""Data preprocessing and feature engineering for fraud detection.

This module supports two execution modes:
- Local/dev mode (writing to S3 as per config)
- SageMaker Processing job mode (reading from /opt/ml/processing/input and
    writing splits to /opt/ml/processing/{train,validation,test})
"""

import os
import boto3  # kept for testing/mocking and optional S3 interactions
import pandas as pd
import numpy as np
from typing import Tuple, Dict, Any, Optional
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class FraudDataProcessor:
    """Data processor for fraud detection pipeline."""
    
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.label_encoders = {}
        self.scaler = StandardScaler()
    
    def validate_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """Validate and clean data to prevent CSV parsing issues."""
        logger.info("Validating and cleaning data...")
        
        # Remove rows with excessive NaN values (more than 50% missing)
        initial_rows = len(df)
        threshold = len(df.columns) * 0.5
        df = df.dropna(thresh=len(df.columns) - threshold)
        if len(df) < initial_rows:
            logger.info(f"Dropped {initial_rows - len(df)} rows with excessive missing values")
        
        # Clean string columns to remove problematic characters
        for col in df.select_dtypes(include=['object']).columns:
            # Remove embedded commas, quotes, and newlines that could cause CSV parsing issues
            df[col] = df[col].astype(str).str.replace(',', ' ', regex=False)
            df[col] = df[col].str.replace('"', '', regex=False)
            df[col] = df[col].str.replace('\n', ' ', regex=False)
            df[col] = df[col].str.replace('\r', ' ', regex=False)
            df[col] = df[col].str.strip()  # Remove leading/trailing whitespace
        
        # Ensure policy_id (or primary key) is clean
        if 'policy_id' in df.columns:
            df = df.dropna(subset=['policy_id'])
            df = df[df['policy_id'] != '']
        
        logger.info(f"Data validation complete. Final shape: {df.shape}")
        return df
        
    def load_data(self) -> pd.DataFrame:
        """Load and merge claims and customers data."""
        logger.info("Loading raw data files...")
        
        # Load data
        claims_df = pd.read_csv(self.config['data']['claims_file'])
        customers_df = pd.read_csv(self.config['data']['customers_file'])
        
        # Merge on policy_id
        merged_df = claims_df.merge(
            customers_df, 
            on=self.config['data']['join_key'], 
            how='inner'
        )
        
        # Validate and clean the merged data
        merged_df = self.validate_data(merged_df)
        
        logger.info(f"Loaded {len(merged_df)} records after merging")
        return merged_df

    def load_data_from_dir(self, input_dir: str) -> pd.DataFrame:
        """Load and merge claims and customers data from a directory.

        Looks for CSV files whose names contain 'claims' and 'customers'.
        """
        logger.info(f"Loading raw data files from {input_dir}...")

        def find_csv(name_hint: str) -> Optional[str]:
            for root, _dirs, files in os.walk(input_dir):
                for f in files:
                    if f.lower().endswith('.csv') and name_hint in f.lower():
                        return os.path.join(root, f)
            return None

        claims_path = find_csv('claims')
        customers_path = find_csv('customers')
        if not claims_path or not customers_path:
            raise FileNotFoundError(
                f"Could not find claims/customers CSVs under {input_dir}. "
                f"Found claims={claims_path}, customers={customers_path}"
            )

        claims_df = pd.read_csv(claims_path)
        customers_df = pd.read_csv(customers_path)

        join_key = self.config['data'].get('join_key', 'policy_id')
        merged_df = claims_df.merge(customers_df, on=join_key, how='inner')
        
        # Validate and clean the merged data
        merged_df = self.validate_data(merged_df)
        
        logger.info(f"Loaded {len(merged_df)} records after merging")
        return merged_df
    
    def engineer_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Create additional features for fraud detection."""
        logger.info("Engineering features...")
        df = df.copy()

        # Age-related features
        # Treat drivers under 30 as "young" to align with downstream expectations/tests
        df['is_young_driver'] = (df['customer_age'] < 30).astype(int)
        df['is_senior_driver'] = (df['customer_age'] > 65).astype(int)

        # Experience features
        df['customer_loyalty_months'] = df['months_as_customer']
        df['is_new_customer'] = (df['months_as_customer'] < 12).astype(int)

        # Claim amount features
        df['claim_severity'] = pd.cut(
            df['total_claim_amount'],
            bins=[0, 10000, 50000, float('inf')],
            labels=['Low', 'Medium', 'High']
        )

        # Some datasets may not contain detailed claim breakdowns; fall back to zeros
        injury_claim = df['injury_claim'] if 'injury_claim' in df.columns else pd.Series(0, index=df.index)
        vehicle_claim = df['vehicle_claim'] if 'vehicle_claim' in df.columns else pd.Series(0, index=df.index)
        total_claim_amount = df['total_claim_amount'] if 'total_claim_amount' in df.columns else pd.Series(0, index=df.index)
        df['injury_claim_ratio'] = injury_claim.astype(float) / (total_claim_amount.astype(float) + 1)
        df['vehicle_claim_ratio'] = vehicle_claim.astype(float) / (total_claim_amount.astype(float) + 1)

        # Risk indicators
        df['high_risk_incident'] = (
            (df['incident_severity'].isin(['Major', 'Totaled'])) |
            (df['num_injuries'] > 0) |
            (df['num_vehicles_involved'] > 2)
        ).astype(int)

        # Time-based features (guard against missing columns)
        if 'incident_dow' in df.columns:
            df['weekend_incident'] = df['incident_dow'].isin([5, 6]).astype(int)
        else:
            df['weekend_incident'] = 0
        if 'incident_hour' in df.columns:
            df['night_incident'] = ((df['incident_hour'] >= 22) | (df['incident_hour'] <= 6)).astype(int)
        else:
            df['night_incident'] = 0

        # Policy features
        df['high_deductible'] = (df['policy_deductable'] > 1000).astype(int)
        df['premium_to_age_ratio'] = df['policy_annual_premium'] / (df['customer_age'] + 1)

        logger.info(f"Created {len(df.columns)} total features")
        return df
    
    def encode_categorical_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Encode categorical variables."""
        logger.info("Encoding categorical features...")
        
        df = df.copy()

        target_col = self.config['data']['target_column']

        # Helper: map common boolean-like strings to 0/1
        bool_map = {
            True: 1, False: 0,
            'true': 1, 'false': 0,
            'True': 1, 'False': 0,
            'yes': 1, 'no': 0,
            'Yes': 1, 'No': 0,
            'Y': 1, 'N': 0,
            '1': 1, '0': 0
        }

        # 1) Coerce pandas BooleanDtype/bool to integers for safety
        for col in df.columns:
            if col == target_col:
                continue
            if pd.api.types.is_bool_dtype(df[col]):
                df[col] = df[col].astype(int)

        # 2) Known categorical columns (keep explicit list for stability in tests)
        known_cats = [
            'driver_relationship', 'incident_type', 'collision_type',
            'incident_severity', 'authorities_contacted', 'policy_state',
            'customer_gender', 'customer_education', 'claim_severity'
        ]

        for col in known_cats:
            if col in df.columns and col != target_col:
                if col not in self.label_encoders:
                    self.label_encoders[col] = LabelEncoder()
                    df[col] = self.label_encoders[col].fit_transform(df[col].astype(str).fillna('Unknown'))
                else:
                    df[col] = self.label_encoders[col].transform(df[col].astype(str).fillna('Unknown'))

        # 3) Dynamically encode any remaining object/category columns (e.g., police_report_available, policy_liability)
        from pandas.api.types import CategoricalDtype
        dynamic_cols = [
            c for c in df.columns
            if c != target_col and (
                pd.api.types.is_object_dtype(df[c]) or isinstance(df[c].dtype, CategoricalDtype)
            )
        ]

        for col in dynamic_cols:
            series = df[col]

            # Try to map boolean-like strings to 0/1 first
            if pd.api.types.is_object_dtype(series):
                mapped = series.map(lambda v: bool_map[v] if v in bool_map else v)
                # If mapping resulted in numeric + NaNs only for non-mapped, attempt coercion
                coerced = pd.to_numeric(mapped, errors='coerce')
                # If most values are now numeric (or fully numeric), keep them
                if coerced.notna().mean() > 0.9:
                    df[col] = coerced.fillna(0).astype(float)
                    continue

            # Otherwise use LabelEncoder on string representation
            if col not in self.label_encoders:
                self.label_encoders[col] = LabelEncoder()
                df[col] = self.label_encoders[col].fit_transform(series.astype(str).fillna('Unknown'))
            else:
                df[col] = self.label_encoders[col].transform(series.astype(str).fillna('Unknown'))

        # Final sanity: ensure no non-numeric dtypes remain except the target
        non_numeric = [
            c for c in df.columns if c != target_col and not (
                pd.api.types.is_integer_dtype(df[c]) or
                pd.api.types.is_float_dtype(df[c]) or
                pd.api.types.is_bool_dtype(df[c])
            )
        ]
        if non_numeric:
            logger.warning(f"Non-numeric columns remained after encoding; coercing to numeric: {non_numeric}")
            for c in non_numeric:
                df[c] = pd.to_numeric(df[c], errors='coerce').fillna(0)

        return df
    
    def prepare_for_training(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """Split data into train, validation, and test sets."""
        logger.info("Splitting data for training...")
        
        target_col = self.config['data']['target_column']
        X = df.drop(columns=[target_col])
        y = df[target_col]
        n = len(df)
        n_classes = y.nunique()

        # For very small datasets, stratified 70/15/15 is infeasible (needs >= 3 * classes)
        if n < 3 * n_classes:
            logger.info("Dataset too small for stratified train/val/test; returning full train and empty val/test")
            empty = df.iloc[0:0].copy()
            return df.copy(), empty.copy(), empty.copy()
        
        # First split: train + val, test
        # Ensure the test split has at least one sample per class
        test_split = self.config['data']['test_split']
        n_test = max(int(round(n * test_split)), n_classes)
        test_size = n_test / n
        X_temp, X_test, y_temp, y_test = train_test_split(
            X, y,
            test_size=test_size,
            stratify=y,
            random_state=42
        )
        
        # Second split: train, val
        # Validation split from the remaining temp set
        val_fraction = self.config['data']['validation_split'] / (1 - self.config['data']['test_split'])
        n_temp = len(X_temp)
        n_val = max(int(round(n_temp * val_fraction)), n_classes)
        # If we can't allocate at least one sample per class to both train and val, fall back to non-stratified split
        if n_temp - n_val < n_classes:
            logger.info("Insufficient samples per class for stratified val split; using non-stratified split for temp set")
            X_train, X_val, y_train, y_val = train_test_split(
                X_temp, y_temp,
                test_size=n_val / max(n_temp, 1),
                random_state=42
            )
        else:
            X_train, X_val, y_train, y_val = train_test_split(
                X_temp, y_temp,
                test_size=n_val / max(n_temp, 1),
                stratify=y_temp,
                random_state=42
            )
        
        # Combine features and target
        train_df = pd.concat([X_train, y_train], axis=1)
        val_df = pd.concat([X_val, y_val], axis=1)
        test_df = pd.concat([X_test, y_test], axis=1)
        
        logger.info(f"Train: {len(train_df)}, Val: {len(val_df)}, Test: {len(test_df)}")
        return train_df, val_df, test_df
    
    def save_to_s3(self, df: pd.DataFrame, s3_path: str, filename: str) -> str:
        """Save dataframe to S3."""
        full_path = f"{s3_path}{filename}"
        # Use more robust CSV options to prevent parsing issues
        df.to_csv(full_path, index=False, quoting=1, encoding='utf-8', escapechar='\\')
        logger.info(f"Saved data to {full_path}")
        return full_path

    def save_split_to_dir(self, df: pd.DataFrame, out_dir: str, filename: str) -> str:
        """Save dataframe to a local directory (used in Processing jobs)."""
        os.makedirs(out_dir, exist_ok=True)
        full_path = os.path.join(out_dir, filename)
        # Use more robust CSV options to prevent parsing issues
        df.to_csv(full_path, index=False, quoting=1, encoding='utf-8', escapechar='\\')
        logger.info(f"Saved data to {full_path}")
        return full_path
    
    def create_feature_definitions(self, df: pd.DataFrame):
        """Create feature definitions for Feature Store."""
        # Lazy import to avoid requiring sagemaker SDK during Processing
        from sagemaker.feature_store.feature_definition import FeatureDefinition, FeatureTypeEnum

        feature_definitions = []

        # Add event time feature
        feature_definitions.append(
            FeatureDefinition(
                feature_name='event_time',
                feature_type=FeatureTypeEnum.FRACTIONAL
            )
        )

        # Add policy_id as record identifier
        feature_definitions.append(
            FeatureDefinition(
                feature_name='policy_id',
                feature_type=FeatureTypeEnum.INTEGRAL
            )
        )

        # Add other features
        for column in df.columns:
            if column not in ['policy_id', 'event_time']:
                if df[column].dtype in ['int64', 'int32']:
                    feature_type = FeatureTypeEnum.INTEGRAL
                else:
                    feature_type = FeatureTypeEnum.FRACTIONAL

                feature_definitions.append(
                    FeatureDefinition(
                        feature_name=column,
                        feature_type=feature_type
                    )
                )

        return feature_definitions
    
    def process_pipeline(self) -> Dict[str, str]:
        """Complete data processing pipeline."""
        logger.info("Starting data processing pipeline...")
        
        # Load and process data
        df = self.load_data()
        df = self.engineer_features(df)
        df = self.encode_categorical_features(df)
        
        # Add event time for Feature Store
        df['event_time'] = pd.Timestamp.now().timestamp()
        
        # Split data
        train_df, val_df, test_df = self.prepare_for_training(df)
        
        # Save to S3
        s3_paths = {}
        s3_paths['train'] = self.save_to_s3(
            train_df, 
            self.config['s3_paths']['processed_data'], 
            'train.csv'
        )
        s3_paths['validation'] = self.save_to_s3(
            val_df, 
            self.config['s3_paths']['processed_data'], 
            'validation.csv'
        )
        s3_paths['test'] = self.save_to_s3(
            test_df, 
            self.config['s3_paths']['processed_data'], 
            'test.csv'
        )
        s3_paths['full_processed'] = self.save_to_s3(
            df, 
            self.config['s3_paths']['processed_data'], 
            'full_processed.csv'
        )
        
        logger.info("Data processing pipeline completed successfully")
        return s3_paths


def create_feature_store(config: Dict[str, Any], df: pd.DataFrame, sagemaker_session):
    """Create and populate SageMaker Feature Store."""
    logger.info("Creating Feature Store...")
    
    processor = FraudDataProcessor(config)
    feature_definitions = processor.create_feature_definitions(df)
    
    # Lazy import to avoid requiring sagemaker SDK unless explicitly used
    from sagemaker.feature_store.feature_group import FeatureGroup
    feature_group = FeatureGroup(
        name=config['feature_store']['feature_group_name'],
        sagemaker_session=sagemaker_session
    )
    
    feature_group.create(
        s3_uri=config['s3_paths']['features'],
        record_identifier_name=config['feature_store']['record_identifier_name'],
        event_time_feature_name=config['feature_store']['event_time_feature_name'],
        feature_definitions=feature_definitions,
        role_arn=config['aws']['role_arn'],
        enable_online_store=config['feature_store']['enable_online_store'],
        ttl_duration=config['feature_store']['ttl_duration']
    )
    
    # Wait for feature group to be created
    feature_group.describe()
    
    # Ingest data
    feature_group.ingest(
        data_frame=df,
        max_workers=3,
        wait=True
    )
    
    logger.info("Feature Store created and populated successfully")
    return feature_group


if __name__ == "__main__":
    # Detect SageMaker Processing environment and run accordingly
    processing_input_dir = "/opt/ml/processing/input"
    processing_base_out = "/opt/ml/processing"

    if os.path.exists(processing_input_dir):
        # Minimal config needed for processing
        cfg = {
            'data': {
                'target_column': 'fraud',
                'join_key': 'policy_id',
                'validation_split': 0.15,
                'test_split': 0.15,
            }
        }
        processor = FraudDataProcessor(cfg)

        # Load from mounted input
        df = processor.load_data_from_dir(processing_input_dir)
        df = processor.engineer_features(df)
        df = processor.encode_categorical_features(df)
        df['event_time'] = pd.Timestamp.now().timestamp()

        train_df, val_df, test_df = processor.prepare_for_training(df)

        # Write splits to expected output directories
        processor.save_split_to_dir(train_df, os.path.join(processing_base_out, 'train'), 'train.csv')
        processor.save_split_to_dir(val_df, os.path.join(processing_base_out, 'validation'), 'validation.csv')
        processor.save_split_to_dir(test_df, os.path.join(processing_base_out, 'test'), 'test.csv')

        # Optionally save full processed for debugging (not wired as ProcessingOutput)
        try:
            processor.save_split_to_dir(df, os.path.join(processing_base_out, 'output'), 'full_processed.csv')
        except Exception as e:
            logger.warning(f"Could not save full processed dataset: {e}")
    else:
        # Local/dev mode uses project config and writes to S3
        from config.config import get_config
        config = get_config()
        processor = FraudDataProcessor(config)
        s3_paths = processor.process_pipeline()
        print("Processing completed. S3 paths:", s3_paths)
