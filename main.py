def main():
    """Main entry point for fraud detection pipeline."""

import sys
import os
import logging
from typing import Dict, Any

# Add project root to Python path
sys.path.append(os.path.dirname(__file__))

from config.config import get_config
from scripts.setup_and_deploy import validate_environment, setup_environment
from src.feature_engineering.data_processor import FraudDataProcessor, create_feature_store
from scripts.hyperparameter_tuning import run_hyperparameter_tuning
from pipelines.fraud_detection_pipeline import FraudDetectionPipeline

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def run_data_processing(config: Dict[str, Any]) -> Dict[str, str]:
    """Run data processing and feature engineering."""
    logger.info("🔄 Starting data processing...")
    
    processor = FraudDataProcessor(config)
    s3_paths = processor.process_pipeline()
    
    logger.info("✅ Data processing completed successfully")
    return s3_paths


def run_feature_store_setup(config: Dict[str, Any]):
    """Set up SageMaker Feature Store."""
    logger.info("🏪 Setting up Feature Store...")
    
    try:
        import sagemaker
        sagemaker_session = sagemaker.Session()
        
        # Load processed data for feature store
        import pandas as pd
        df = pd.read_csv(f"{config['s3_paths']['processed_data']}full_processed.csv")
        
        feature_group = create_feature_store(config, df, sagemaker_session)
        logger.info("✅ Feature Store setup completed")
        return feature_group
    except Exception as e:
        logger.warning(f"⚠️ Feature Store setup failed: {str(e)}")
        return None


def run_model_training(config: Dict[str, Any]) -> Dict[str, Any]:
    """Run model training with hyperparameter tuning."""
    logger.info("🎯 Starting model training with hyperparameter tuning...")
    
    tuning_results = run_hyperparameter_tuning(config)
    
    logger.info("✅ Model training completed successfully")
    return tuning_results


def run_pipeline_execution(config: Dict[str, Any]) -> str:
    """Execute the complete SageMaker Pipeline."""
    logger.info("🚀 Starting SageMaker Pipeline execution...")
    
    pipeline_manager = FraudDetectionPipeline(config)
    execution_arn = pipeline_manager.run_pipeline()
    
    logger.info(f"✅ Pipeline execution started: {execution_arn}")
    return execution_arn


def main():
    """Main execution function."""
    print("🚀 Starting Fraud Detection Pipeline on AWS SageMaker")
    print("=" * 60)
    
    try:
        # Load configuration
        logger.info("📋 Loading configuration...")
        config = get_config()
        
        # Validate environment
        logger.info("🔍 Validating environment...")
        validate_environment()
        
        # Set up AWS environment
        logger.info("⚙️ Setting up AWS environment...")
        env_info = setup_environment(config)
        
        print(f"📦 S3 Bucket: {env_info['bucket_name']}")
        print(f"🌍 Region: {env_info['region']}")
        print(f"👤 Role: {env_info['role_arn']}")
        print("-" * 60)
        
        # Step 1: Data Processing
        s3_paths = run_data_processing(config)
        print(f"📊 Training data: {s3_paths['train']}")
        print(f"📊 Validation data: {s3_paths['validation']}")
        print(f"📊 Test data: {s3_paths['test']}")
        print("-" * 60)
        
        # Step 2: Feature Store (optional)
        try:
            feature_group = run_feature_store_setup(config)
            if feature_group:
                print(f"🏪 Feature Store: {config['feature_store']['feature_group_name']}")
        except Exception as e:
            logger.warning(f"Feature Store setup skipped: {str(e)}")
        
        # Step 3: Model Training & Tuning
        tuning_results = run_model_training(config)
        print(f"🎯 Best Training Job: {tuning_results['best_training_job']['training_job_name']}")
        print(f"📈 Best AUC Score: {tuning_results['best_training_job']['metric_value']:.4f}")
        print("-" * 60)
        
        # Step 4: Pipeline Execution
        execution_arn = run_pipeline_execution(config)
        print(f"🔄 Pipeline Execution: {execution_arn}")
        print("-" * 60)
        
        # Success summary
        print("🎉 DEPLOYMENT COMPLETED SUCCESSFULLY!")
        print("=" * 60)
        print("📊 What's been created:")
        print(f"  • S3 Bucket: s3://{env_info['bucket_name']}")
        print(f"  • Feature Store: {config['feature_store']['feature_group_name']}")
        print(f"  • Training Jobs: {tuning_results['analytics']['completed_jobs']} completed")
        print(f"  • Best Model AUC: {tuning_results['best_training_job']['metric_value']:.4f}")
        print(f"  • Pipeline: {config['pipeline']['pipeline_name']}")
        print()
        print("🔗 Next Steps:")
        print("  1. Monitor pipeline in AWS SageMaker Console")
        print("  2. Review model performance metrics")
        print("  3. Approve model in Model Registry")
        print("  4. Deploy to SageMaker Endpoint for real-time inference")
        print()
        print("📖 For detailed instructions, see README.md")
        
        return execution_arn
        
    except Exception as e:
        logger.error(f"❌ Pipeline execution failed: {str(e)}")
        print(f"❌ Error: {str(e)}")
        print("🛠️ Troubleshooting tips:")
        print("  1. Check AWS credentials: aws sts get-caller-identity")
        print("  2. Verify S3 bucket permissions")
        print("  3. Ensure SageMaker execution role exists")
        print("  4. Check CloudWatch logs for detailed errors")
        sys.exit(1)


if __name__ == "__main__":
    main()
