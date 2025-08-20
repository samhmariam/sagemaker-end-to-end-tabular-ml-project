"""Deploy trained model to SageMaker endpoint for real-time inference."""

import boto3
import sagemaker
from sagemaker.model import Model
from sagemaker.predictor import Predictor
import logging
import sys
import os

# Add the project root to Python path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config.config import get_config

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def deploy_model_endpoint(model_data_url: str, endpoint_name: str = "fraud-detection-endpoint"):
    """Deploy the trained model to a SageMaker endpoint."""
    
    config = get_config()
    sagemaker_session = sagemaker.Session()
    
    # Get XGBoost container image for inference
    region = sagemaker_session.boto_region_name
    image_uri = sagemaker.image_uris.retrieve(
        framework="xgboost",
        region=region,
        version="1.5-1",
        py_version="py3",
        instance_type="ml.m5.large"
    )
    
    logger.info(f"Creating model from artifact: {model_data_url}")
    
    # Create SageMaker Model
    model = Model(
        image_uri=image_uri,
        model_data=model_data_url,
        role=config['aws']['role_arn'],
        sagemaker_session=sagemaker_session,
        name=f"fraud-detection-model-{sagemaker.utils.sagemaker_timestamp()}"
    )
    
    logger.info(f"Deploying model to endpoint: {endpoint_name}")
    
    # Deploy to endpoint
    predictor = model.deploy(
        initial_instance_count=1,
        instance_type='ml.m5.large',
        endpoint_name=endpoint_name,
        wait=True
    )
    
    logger.info(f"✅ Model deployed successfully to endpoint: {endpoint_name}")
    return predictor


def test_endpoint(endpoint_name: str):
    """Test the deployed endpoint with sample data."""
    import pandas as pd
    import numpy as np
    
    config = get_config()
    
    # Create a SageMaker predictor for the endpoint
    predictor = Predictor(
        endpoint_name=endpoint_name,
        sagemaker_session=sagemaker.Session()
    )
    
    # Load some test data (you should replace this with actual test data)
    try:
        test_df = pd.read_csv('data/claims.csv').head(5)  # Sample data
        
        # Remove target column if present
        target_col = config['data']['target_column']
        if target_col in test_df.columns:
            test_features = test_df.drop(columns=[target_col])
        else:
            test_features = test_df
        
        # Convert to CSV format for prediction
        csv_data = test_features.to_csv(header=False, index=False)
        
        logger.info("Testing endpoint with sample data...")
        
        # Make prediction
        result = predictor.predict(csv_data, initial_args={'ContentType': 'text/csv'})
        
        logger.info(f"✅ Prediction successful: {result}")
        return result
        
    except Exception as e:
        logger.error(f"❌ Endpoint test failed: {str(e)}")
        return None


if __name__ == "__main__":
    # Your model artifact URL
    MODEL_DATA_URL = "s3://shewit-fraud-detection-bucket/models/output/pipelines-xrv9xpgwgohd-TrainFraudModel-PpWMrXq76W/output/model.tar.gz"
    
    try:
        # Deploy the model
        predictor = deploy_model_endpoint(MODEL_DATA_URL)
        
        # Test the endpoint
        test_result = test_endpoint("fraud-detection-endpoint")
        
        if test_result:
            print("\n🎉 SUCCESS! Your fraud detection model is now deployed and ready for real-time inference!")
            print(f"📡 Endpoint Name: fraud-detection-endpoint")
            print("🔗 You can now make real-time predictions using the SageMaker SDK or API")
            
    except Exception as e:
        logger.error(f"❌ Deployment failed: {str(e)}")
        print(f"❌ Error: {str(e)}")
