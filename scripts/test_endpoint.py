"""Test the deployed fraud detection endpoint with proper data preprocessing."""

import boto3
import sagemaker
from sagemaker.predictor import Predictor
import pandas as pd
import numpy as np
import logging
import sys
import os

# Add the project root to Python path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config.config import get_config
from src.feature_engineering.data_processor import FraudDataProcessor

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def test_endpoint_with_processed_data(endpoint_name: str = "fraud-detection-endpoint"):
    """Test the deployed endpoint with properly preprocessed data."""
    
    config = get_config()
    
    # Create a predictor for the endpoint
    predictor = Predictor(
        endpoint_name=endpoint_name,
        sagemaker_session=sagemaker.Session()
    )
    
    try:
        # Load raw data
        logger.info("Loading and preprocessing test data...")
        claims_df = pd.read_csv('data/claims.csv').head(5)
        customers_df = pd.read_csv('data/customers.csv')
        
        # Initialize processor
        processor = FraudDataProcessor(config)
        
        # Process the data (this will apply the same transformations used in training)
        merged_df = processor.merge_datasets(claims_df, customers_df)
        
        # Create features (without target column)
        processed_df = processor.engineer_features(merged_df)
        
        # Remove target column if present
        target_col = config['data']['target_column']
        if target_col in processed_df.columns:
            test_features = processed_df.drop(columns=[target_col])
        else:
            test_features = processed_df
        
        # Convert to CSV format for prediction (no header, no index)
        csv_data = test_features.to_csv(header=False, index=False)
        
        logger.info("Making predictions...")
        logger.info(f"Sample input shape: {test_features.shape}")
        
        # Make prediction
        result = predictor.predict(csv_data, initial_args={'ContentType': 'text/csv'})
        
        # Parse results
        predictions = [float(x.strip()) for x in result.decode().strip().split('\n') if x.strip()]
        
        # Create results DataFrame
        results_df = pd.DataFrame({
            'policy_id': processed_df['policy_id'].head(len(predictions)),
            'fraud_probability': predictions,
            'fraud_prediction': [1 if p > 0.5 else 0 for p in predictions],
            'risk_level': ['High' if p > 0.7 else 'Medium' if p > 0.3 else 'Low' for p in predictions]
        })
        
        logger.info("✅ Predictions successful!")
        print("\n🎉 SUCCESS! Fraud Detection Results:")
        print("=" * 60)
        print(results_df.to_string(index=False))
        print("\n📊 Summary:")
        print(f"Total records processed: {len(results_df)}")
        print(f"High risk predictions: {len(results_df[results_df['risk_level'] == 'High'])}")
        print(f"Medium risk predictions: {len(results_df[results_df['risk_level'] == 'Medium'])}")
        print(f"Low risk predictions: {len(results_df[results_df['risk_level'] == 'Low'])}")
        print(f"Average fraud probability: {np.mean(predictions):.3f}")
        
        return results_df
        
    except Exception as e:
        logger.error(f"❌ Endpoint test failed: {str(e)}")
        print(f"❌ Error: {str(e)}")
        return None


def create_sample_prediction_code():
    """Create sample code for making predictions."""
    
    sample_code = '''
# Sample code for making real-time fraud predictions

import boto3
import pandas as pd
from sagemaker.predictor import Predictor

def predict_fraud(data_dict, endpoint_name="fraud-detection-endpoint"):
    """Make a fraud prediction for a single transaction."""
    
    # Create predictor
    predictor = Predictor(endpoint_name=endpoint_name)
    
    # Convert input to proper format (this would need your preprocessing pipeline)
    # data_dict should contain all the features used in training
    
    # Convert to CSV format
    csv_input = ",".join([str(v) for v in data_dict.values()])
    
    # Make prediction
    result = predictor.predict(csv_input, initial_args={'ContentType': 'text/csv'})
    fraud_probability = float(result.decode().strip())
    
    return {
        'fraud_probability': fraud_probability,
        'fraud_prediction': 1 if fraud_probability > 0.5 else 0,
        'risk_level': 'High' if fraud_probability > 0.7 else 'Medium' if fraud_probability > 0.3 else 'Low'
    }

# Example usage:
# result = predict_fraud(your_transaction_data)
# print(f"Fraud probability: {result['fraud_probability']:.3f}")
'''
    
    with open('sample_prediction_code.py', 'w') as f:
        f.write(sample_code)
    
    print("📄 Sample prediction code saved to: sample_prediction_code.py")


if __name__ == "__main__":
    print("🧪 Testing deployed fraud detection endpoint...")
    
    # Test the endpoint
    results = test_endpoint_with_processed_data()
    
    if results is not None:
        print("\n✅ Endpoint is working correctly!")
        print("🔗 Your fraud detection model is ready for production use!")
        
        # Create sample code
        create_sample_prediction_code()
        
        print("\n🎯 Next Steps:")
        print("1. Use the endpoint for real-time fraud detection")
        print("2. Integrate with your application using the SageMaker SDK")
        print("3. Monitor endpoint performance in CloudWatch")
        print("4. Set up auto-scaling for production workloads")
        
    else:
        print("❌ Endpoint test failed. Check the logs above for details.")
