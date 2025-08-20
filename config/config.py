"""Configuration file for SageMaker fraud detection pipeline."""

import os
from typing import Dict, Any
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

# AWS Configuration
AWS_REGION = os.getenv("AWS_REGION", "us-west-2")
S3_BUCKET_NAME = os.getenv("S3_BUCKET_NAME", "shewit-fraud-detection-bucket")
SAGEMAKER_EXEC_ROLE_ARN = os.getenv(
    "SAGEMAKER_EXEC_ROLE_ARN", 
    "arn:aws:iam::YOUR_ACCOUNT:role/SageMakerExecutionRole"
)

# SageMaker Configuration
SAGEMAKER_SESSION_CONFIG = {
    "default_bucket": S3_BUCKET_NAME,
    "region_name": AWS_REGION,
}

# Feature Store Configuration
FEATURE_GROUP_NAME = "fraud-detection-features"
FEATURE_STORE_CONFIG = {
    "feature_group_name": FEATURE_GROUP_NAME,
    "record_identifier_name": "policy_id",
    "event_time_feature_name": "event_time",
    "enable_online_store": True,
    "ttl_duration": {"unit": "Days", "value": 365},
}

# Model Configuration
MODEL_CONFIG = {
    "model_name": "fraud-detection-xgboost",
    "algorithm_specification": {
        "training_image": "433757028032.dkr.ecr.us-west-2.amazonaws.com/xgboost:latest",
        "training_input_mode": "File",
    },
    "hyperparameters": {
        "max_depth": "6",
        "eta": "0.2",
        "gamma": "4",
        "min_child_weight": "6",
        "subsample": "0.8",
        "objective": "binary:logistic",
        "num_round": "100",
        "eval_metric": "auc",
        "early_stopping_rounds": "10",
    },
    "instance_type": "ml.m5.xlarge",
    "instance_count": 1,
    "volume_size": 30,
}

# Hyperparameter Tuning Configuration
TUNING_CONFIG = {
    "max_jobs": 10,
    "max_parallel_jobs": 3,
    # Use the XGBoost-native metric name, which SageMaker recognizes
    "objective_metric_name": "validation:auc",
    "objective_type": "Maximize",
    "hyperparameter_ranges": {
        "max_depth": {"IntegerParameterRange": {"MinValue": "3", "MaxValue": "10"}},
        "eta": {"ContinuousParameterRange": {"MinValue": "0.1", "MaxValue": "0.3"}},
        "gamma": {"ContinuousParameterRange": {"MinValue": "0", "MaxValue": "5"}},
        "min_child_weight": {"IntegerParameterRange": {"MinValue": "1", "MaxValue": "10"}},
        "subsample": {"ContinuousParameterRange": {"MinValue": "0.5", "MaxValue": "1.0"}},
    },
}

# Data Configuration
DATA_CONFIG = {
    "train_split": 0.7,
    "validation_split": 0.15,
    "test_split": 0.15,
    "target_column": "fraud",
    "join_key": "policy_id",
    "claims_file": "data/claims.csv",
    "customers_file": "data/customers.csv",
}

# S3 Paths
S3_PATHS = {
    "raw_data": f"s3://{S3_BUCKET_NAME}/data/raw",
    "processed_data": f"s3://{S3_BUCKET_NAME}/data/processed",
    "features": f"s3://{S3_BUCKET_NAME}/features",
    "models": f"s3://{S3_BUCKET_NAME}/models",
    "batch_inference": f"s3://{S3_BUCKET_NAME}/batch-inference",
    "clarify_output": f"s3://{S3_BUCKET_NAME}/clarify-output",
}

# Pipeline Configuration
PIPELINE_CONFIG = {
    "pipeline_name": "fraud-detection-pipeline",
    "pipeline_description": "End-to-end fraud detection pipeline",
    "role_arn": SAGEMAKER_EXEC_ROLE_ARN,
}

# Model Registry Configuration
MODEL_REGISTRY_CONFIG = {
    "model_package_group_name": "fraud-detection-models",
    "model_approval_status": "PendingManualApproval",
}

# Clarify Configuration
CLARIFY_CONFIG = {
    "bias_config": {
        "label_values_or_threshold": [1],
        "facet_name": "customer_gender",
        "facet_values_or_threshold": ["Male"],
    },
    "explainability_config": {
        "shap_config": {
            "baseline": None,
            "num_samples": 100,
            "agg_method": "mean_abs",
        }
    },
}

# Monitoring Configuration
MONITORING_CONFIG = {
    "data_quality_check_config": {
        "baseline_dataset": None,
        "dataset_format": "CSV",
        "output_s3_uri": f"s3://{S3_BUCKET_NAME}/monitoring/data-quality",
    },
    "model_quality_check_config": {
        "baseline_dataset": None,
        "problem_type": "BinaryClassification",
        "output_s3_uri": f"s3://{S3_BUCKET_NAME}/monitoring/model-quality",
    },
}

def get_config() -> Dict[str, Any]:
    """Return complete configuration dictionary."""
    return {
        "aws": {
            "region": AWS_REGION,
            "bucket": S3_BUCKET_NAME,
            "role_arn": SAGEMAKER_EXEC_ROLE_ARN,
        },
        "sagemaker": SAGEMAKER_SESSION_CONFIG,
        "feature_store": FEATURE_STORE_CONFIG,
        "model": MODEL_CONFIG,
        "tuning": TUNING_CONFIG,
        "data": DATA_CONFIG,
        "s3_paths": S3_PATHS,
        "pipeline": PIPELINE_CONFIG,
        "model_registry": MODEL_REGISTRY_CONFIG,
        "clarify": CLARIFY_CONFIG,
        "monitoring": MONITORING_CONFIG,
    }
