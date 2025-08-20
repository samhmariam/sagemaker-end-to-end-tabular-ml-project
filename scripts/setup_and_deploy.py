"""Setup and deployment scripts for SageMaker fraud detection pipeline."""

import boto3
import json
import sys
import os
from typing import Dict, Any
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def create_s3_bucket(bucket_name: str, region: str) -> bool:
    """Create S3 bucket if it doesn't exist."""
    logger.info(f"Creating S3 bucket: {bucket_name}")
    
    s3_client = boto3.client('s3', region_name=region)
    
    try:
        # Check if bucket exists
        s3_client.head_bucket(Bucket=bucket_name)
        logger.info(f"Bucket {bucket_name} already exists")
        return True
    except:
        pass
    
    try:
        if region == 'us-east-1':
            s3_client.create_bucket(Bucket=bucket_name)
        else:
            s3_client.create_bucket(
                Bucket=bucket_name,
                CreateBucketConfiguration={'LocationConstraint': region}
            )
        logger.info(f"Created bucket: {bucket_name}")
        return True
    except Exception as e:
        logger.error(f"Failed to create bucket {bucket_name}: {str(e)}")
        return False


def upload_data_to_s3(bucket_name: str, local_data_path: str, s3_prefix: str = "data/raw/"):
    """Upload local data files to S3."""
    logger.info(f"Uploading data to S3: {bucket_name}/{s3_prefix}")
    
    s3_client = boto3.client('s3')
    
    # Upload claims and customers CSV files
    files_to_upload = ['claims.csv', 'customers.csv']
    
    for filename in files_to_upload:
        local_file_path = os.path.join(local_data_path, filename)
        s3_key = f"{s3_prefix}{filename}"
        
        try:
            s3_client.upload_file(local_file_path, bucket_name, s3_key)
            logger.info(f"Uploaded {filename} to s3://{bucket_name}/{s3_key}")
        except Exception as e:
            logger.error(f"Failed to upload {filename}: {str(e)}")


def create_sagemaker_role(role_name: str, region: str) -> str:
    """Create SageMaker execution role."""
    logger.info(f"Creating SageMaker execution role: {role_name}")
    
    iam_client = boto3.client('iam', region_name=region)
    
    # Trust policy for SageMaker
    trust_policy = {
        "Version": "2012-10-17",
        "Statement": [
            {
                "Effect": "Allow",
                "Principal": {
                    "Service": "sagemaker.amazonaws.com"
                },
                "Action": "sts:AssumeRole"
            }
        ]
    }
    
    try:
        # Try to get existing role
        response = iam_client.get_role(RoleName=role_name)
        role_arn = response['Role']['Arn']
        logger.info(f"Using existing role: {role_arn}")
        return role_arn
    except iam_client.exceptions.NoSuchEntityException:
        pass
    
    try:
        # Create role
        response = iam_client.create_role(
            RoleName=role_name,
            AssumeRolePolicyDocument=json.dumps(trust_policy),
            Description='SageMaker execution role for fraud detection pipeline'
        )
        role_arn = response['Role']['Arn']
        
        # Attach required policies
        policies = [
            'arn:aws:iam::aws:policy/AmazonSageMakerFullAccess',
            'arn:aws:iam::aws:policy/AmazonS3FullAccess',
            'arn:aws:iam::aws:policy/CloudWatchLogsFullAccess'
        ]
        
        for policy_arn in policies:
            iam_client.attach_role_policy(
                RoleName=role_name,
                PolicyArn=policy_arn
            )
        
        logger.info(f"Created SageMaker role: {role_arn}")
        return role_arn
        
    except Exception as e:
        logger.error(f"Failed to create SageMaker role: {str(e)}")
        raise


def setup_environment(config: Dict[str, Any]) -> Dict[str, str]:
    """Set up AWS environment for the pipeline."""
    logger.info("Setting up AWS environment...")
    
    region = config['aws']['region']
    bucket_name = config['aws']['bucket']
    
    # Create S3 bucket
    if not create_s3_bucket(bucket_name, region):
        raise Exception("Failed to create S3 bucket")
    
    # Upload data to S3
    upload_data_to_s3(bucket_name, "data/")
    
    # Create SageMaker role if not provided
    if config['aws']['role_arn'] == "arn:aws:iam::YOUR_ACCOUNT:role/SageMakerExecutionRole":
        role_arn = create_sagemaker_role("SageMakerExecutionRole", region)
        config['aws']['role_arn'] = role_arn
    
    logger.info("Environment setup completed successfully")
    
    return {
        'bucket_name': bucket_name,
        'role_arn': config['aws']['role_arn'],
        'region': region
    }


def deploy_pipeline(config: Dict[str, Any]):
    """Deploy the complete fraud detection pipeline."""
    logger.info("Deploying fraud detection pipeline...")
    
    # Set up environment
    env_info = setup_environment(config)
    
    # Import and run pipeline
    sys.path.append(os.path.dirname(os.path.dirname(__file__)))
    from pipelines.fraud_detection_pipeline import FraudDetectionPipeline
    
    pipeline_manager = FraudDetectionPipeline(config)
    execution_arn = pipeline_manager.run_pipeline()
    
    logger.info(f"Pipeline deployed successfully: {execution_arn}")
    return execution_arn


def check_aws_credentials():
    """Check if AWS credentials are configured."""
    logger.info("Checking AWS credentials...")
    
    try:
        sts_client = boto3.client('sts')
        response = sts_client.get_caller_identity()
        logger.info(f"AWS credentials configured for account: {response['Account']}")
        return True
    except Exception as e:
        logger.error(f"AWS credentials not configured: {str(e)}")
        return False


def validate_environment():
    """Validate that all requirements are met."""
    logger.info("Validating environment...")
    
    # Check AWS credentials
    if not check_aws_credentials():
        raise Exception("AWS credentials not configured. Run 'aws configure' first.")
    
    # Check data files exist
    required_files = ['data/claims.csv', 'data/customers.csv']
    for file_path in required_files:
        if not os.path.exists(file_path):
            raise Exception(f"Required data file not found: {file_path}")
    
    logger.info("Environment validation passed")


if __name__ == "__main__":
    # Load configuration
    sys.path.append(os.path.dirname(os.path.dirname(__file__)))
    from config.config import get_config
    
    try:
        # Validate environment
        validate_environment()
        
        # Load config
        config = get_config()
        
        # Deploy pipeline
        execution_arn = deploy_pipeline(config)
        
        print("🎉 Fraud Detection Pipeline deployed successfully!")
        print(f"📊 Pipeline Execution ARN: {execution_arn}")
        print(f"🪣 S3 Bucket: {config['aws']['bucket']}")
        print(f"🚀 Region: {config['aws']['region']}")
        
    except Exception as e:
        print(f"❌ Deployment failed: {str(e)}")
        sys.exit(1)
