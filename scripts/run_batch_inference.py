"""Run batch inference using the trained model."""

import boto3
import sagemaker
from sagemaker.transformer import Transformer
import pandas as pd
import logging
import sys
import os

# Add the project root to Python path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config.config import get_config

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def run_batch_inference(model_data_url: str, input_data_path: str = None):
    """Run batch inference using the trained model."""
    
    config = get_config()
    sagemaker_session = sagemaker.Session()
    
    # Create model first
    region = sagemaker_session.boto_region_name
    image_uri = sagemaker.image_uris.retrieve(
        framework="xgboost",
        region=region,
        version="1.5-1",
        py_version="py3",
        instance_type="ml.m5.xlarge"
    )
    
    model_name = f"fraud-detection-batch-model-{sagemaker.utils.sagemaker_timestamp()}"
    
    # Create SageMaker Model
    model = sagemaker.model.Model(
        image_uri=image_uri,
        model_data=model_data_url,
        role=config['aws']['role_arn'],
        sagemaker_session=sagemaker_session,
        name=model_name
    )
    
    # Create the model in SageMaker
    model.create()
    logger.info(f"✅ Model created: {model_name}")
    
    # Prepare batch input data if not provided
    if input_data_path is None:
        # Use sample data for demonstration
        logger.info("Preparing sample batch input data...")
        
        # Load and prepare data
        claims_df = pd.read_csv('data/claims.csv').head(100)  # Sample 100 records
        
        # Remove target column if present
        target_col = config['data']['target_column']
        if target_col in claims_df.columns:
            batch_data = claims_df.drop(columns=[target_col])
        else:
            batch_data = claims_df
        
        # Upload to S3
        batch_input_s3_path = f"{config['s3_paths']['bucket']}/batch-inference/input/batch_input.csv"
        batch_data.to_csv(batch_input_s3_path, index=False, header=False)
        input_data_path = batch_input_s3_path
        logger.info(f"Batch input uploaded to: {input_data_path}")
    
    # Create transformer
    transformer = Transformer(
        model_name=model_name,
        instance_count=1,
        instance_type='ml.m5.xlarge',
        output_path=f"{config['s3_paths']['bucket']}/batch-inference/output/",
        sagemaker_session=sagemaker_session,
        accept='text/csv',
        assemble_with='Line'
    )
    
    logger.info("🚀 Starting batch transform job...")
    
    # Run batch transform
    transformer.transform(
        data=input_data_path,
        content_type='text/csv',
        split_type='Line',
        wait=True
    )
    
    output_path = f"{transformer.output_path}{transformer.latest_transform_job.name}/batch_input.csv.out"
    logger.info(f"✅ Batch inference completed! Results saved to: {output_path}")
    
    return {
        'model_name': model_name,
        'transform_job_name': transformer.latest_transform_job.name,
        'output_path': output_path
    }


if __name__ == "__main__":
    # Your model artifact URL
    MODEL_DATA_URL = "s3://shewit-fraud-detection-bucket/models/output/pipelines-xrv9xpgwgohd-TrainFraudModel-PpWMrXq76W/output/model.tar.gz"
    
    try:
        result = run_batch_inference(MODEL_DATA_URL)
        
        print("\n🎉 SUCCESS! Batch inference completed!")
        print(f"📊 Transform Job: {result['transform_job_name']}")
        print(f"📁 Results Location: {result['output_path']}")
        print("💡 You can download and analyze the fraud predictions from the S3 output path")
        
    except Exception as e:
        logger.error(f"❌ Batch inference failed: {str(e)}")
        print(f"❌ Error: {str(e)}")
