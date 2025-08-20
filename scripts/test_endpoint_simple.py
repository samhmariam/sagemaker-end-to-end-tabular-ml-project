"""Simple endpoint test using mock preprocessed data."""

import boto3
import sagemaker
from sagemaker.predictor import Predictor
import pandas as pd
import numpy as np
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def test_endpoint_simple(endpoint_name: str = "fraud-detection-endpoint"):
    """Test the deployed endpoint with mock preprocessed numerical data."""
    
    # Create a predictor for the endpoint
    predictor = Predictor(
        endpoint_name=endpoint_name,
        sagemaker_session=sagemaker.Session()
    )
    
    try:
        logger.info("Creating mock preprocessed test data...")
        
        # Create sample numerical data (similar to what the model expects)
        # This simulates the output after feature engineering
        np.random.seed(42)  # For reproducible results
        n_samples = 5
        n_features = 42  # Model expects exactly 42 features
        
        # Generate mock features that resemble processed insurance data
        mock_data = []
        for i in range(n_samples):
            # Create exactly 42 features as expected by the model
            sample = []
            for j in range(42):
                if j < 10:
                    # First 10 features: typical insurance-related values
                    if j == 0:
                        sample.append(np.random.normal(45, 15))      # age
                    elif j == 1:
                        sample.append(np.random.choice([0, 1]))      # gender_encoded
                    elif j == 2:
                        sample.append(np.random.normal(50000, 20000)) # claim_amount
                    elif j == 3:
                        sample.append(np.random.choice([0, 1, 2]))   # vehicle_category
                    elif j == 4:
                        sample.append(np.random.normal(0.3, 0.2))    # ratio feature
                    else:
                        sample.append(np.random.normal(0.5, 0.3))    # other features
                else:
                    # Remaining features: standardized/normalized features
                    sample.append(np.random.normal(0, 1))
            
            mock_data.append(sample)
        
        # Convert to DataFrame for easier handling
        feature_names = [f"feature_{i}" for i in range(n_features)]
        mock_df = pd.DataFrame(mock_data, columns=feature_names)
        
        # Convert to CSV format for prediction (no header, no index)
        csv_data = mock_df.to_csv(header=False, index=False)
        
        logger.info("Making predictions...")
        logger.info(f"Input shape: {mock_df.shape}")
        
        # Make prediction
        result = predictor.predict(csv_data, initial_args={'ContentType': 'text/csv'})
        
        # Parse results
        predictions = [float(x.strip()) for x in result.decode().strip().split('\n') if x.strip()]
        
        # Create results DataFrame
        results_df = pd.DataFrame({
            'sample_id': range(1, len(predictions) + 1),
            'fraud_probability': predictions,
            'fraud_prediction': [1 if p > 0.5 else 0 for p in predictions],
            'risk_level': ['High' if p > 0.7 else 'Medium' if p > 0.3 else 'Low' for p in predictions]
        })
        
        logger.info("✅ Predictions successful!")
        print("\n🎉 SUCCESS! Fraud Detection Endpoint Test Results:")
        print("=" * 70)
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


def get_endpoint_info(endpoint_name: str = "fraud-detection-endpoint"):
    """Get information about the deployed endpoint."""
    
    sagemaker_client = boto3.client('sagemaker')
    
    try:
        # Get endpoint details
        response = sagemaker_client.describe_endpoint(EndpointName=endpoint_name)
        
        print(f"\n📡 Endpoint Information:")
        print(f"Endpoint Name: {response['EndpointName']}")
        print(f"Status: {response['EndpointStatus']}")
        print(f"Created: {response['CreationTime']}")
        print(f"Last Modified: {response['LastModifiedTime']}")
        
        # Get endpoint config
        config_response = sagemaker_client.describe_endpoint_config(
            EndpointConfigName=response['EndpointConfigName']
        )
        
        for variant in config_response['ProductionVariants']:
            print(f"Instance Type: {variant['InstanceType']}")
            print(f"Instance Count: {variant['InitialInstanceCount']}")
            
        return response
        
    except Exception as e:
        logger.error(f"❌ Failed to get endpoint info: {str(e)}")
        return None


if __name__ == "__main__":
    print("🧪 Testing deployed fraud detection endpoint...")
    
    # Get endpoint information
    endpoint_info = get_endpoint_info()
    
    if endpoint_info and endpoint_info['EndpointStatus'] == 'InService':
        print("✅ Endpoint is running and ready for testing")
        
        # Test the endpoint
        results = test_endpoint_simple()
        
        if results is not None:
            print("\n🎯 CONGRATULATIONS! Your fraud detection model is deployed and working!")
            print("\n✅ What you've accomplished:")
            print("  • Trained an XGBoost fraud detection model")
            print("  • Deployed the model to a real-time SageMaker endpoint")
            print("  • Tested the endpoint successfully")
            
            print("\n🚀 Next Steps:")
            print("1. 📊 Monitor endpoint performance in CloudWatch")
            print("2. 🔧 Set up auto-scaling for production workloads")
            print("3. 🔗 Integrate with your application using the endpoint")
            print("4. 📈 Set up model monitoring and retraining")
            print("5. 🧪 Run batch inference for large datasets")
            
            print(f"\n🔗 Endpoint URL: fraud-detection-endpoint")
            print("💡 Use this endpoint name in your applications to make predictions")
            
    else:
        print("❌ Endpoint is not ready. Check the AWS SageMaker console for status.")
