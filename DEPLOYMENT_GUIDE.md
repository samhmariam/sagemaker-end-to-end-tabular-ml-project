# AWS SageMaker Fraud Detection Pipeline - CLI Commands & Deployment Guide

## Prerequisites Setup

### 1. AWS CLI Configuration
```powershell
# Install AWS CLI (if not already installed)
winget install Amazon.AWSCLI

# Configure AWS credentials
aws configure
# Enter your Access Key ID, Secret Access Key, Region (us-west-2), and output format (json)

# Verify configuration
aws sts get-caller-identity
```

### 2. Python Environment Setup
```powershell
# Navigate to project directory
cd sagemaker-end-to-end-tabular-ml-project

# Create and activate virtual environment
python -m venv .venv
.\.venv\Scripts\activate

# Upgrade pip
python -m pip install --upgrade pip

# Install project dependencies
pip install -e ".[dev,ml,monitoring]"

# Verify installation
python -c "import sagemaker; print('SageMaker SDK version:', sagemaker.__version__)"
```

### 3. Environment Variables Configuration
```powershell
# Copy environment template
copy .env.example .env

# Edit .env file with your values
notepad .env
```

## Local Development & Testing

### Data Analysis & Exploration
```powershell
# Run exploratory data analysis
python notebooks/fraud_analysis.py

# Or use Jupyter notebook
jupyter notebook notebooks/fraud_analysis.ipynb
```

### Unit Testing
```powershell
# Run all tests
python -m pytest tests/ -v

# Run tests with coverage
python -m pytest tests/ -v --cov=src --cov-report=html

# Run specific test file
python -m pytest tests/test_pipeline.py -v

# Run specific test method
python -m pytest tests/test_pipeline.py::TestFraudDataProcessor::test_feature_engineering -v
```

### Code Quality Checks
```powershell
# Format code with black
black src/ scripts/ tests/

# Check code style with flake8
flake8 src/ scripts/ tests/

# Type checking with mypy
mypy src/ --ignore-missing-imports
```

## AWS Resource Creation (Manual)

### 1. Create S3 Bucket
```powershell
# Set variables
$BUCKET_NAME = "your-fraud-detection-bucket"
$REGION = "us-west-2"

# Create bucket
aws s3 mb s3://$BUCKET_NAME --region $REGION

# Enable versioning
aws s3api put-bucket-versioning --bucket $BUCKET_NAME --versioning-configuration Status=Enabled

# Set bucket policy for SageMaker access
aws s3api put-bucket-policy --bucket $BUCKET_NAME --policy '{
    "Version": "2012-10-17",
    "Statement": [
        {
            "Effect": "Allow",
            "Principal": {
                "Service": "sagemaker.amazonaws.com"
            },
            "Action": [
                "s3:GetObject",
                "s3:PutObject",
                "s3:DeleteObject",
                "s3:ListBucket"
            ],
            "Resource": [
                "arn:aws:s3:::' + $BUCKET_NAME + '/*",
                "arn:aws:s3:::' + $BUCKET_NAME + '"
            ]
        }
    ]
}'
```

### 2. Create SageMaker Execution Role
```powershell
# Create trust policy document
$TRUST_POLICY = @"
{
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
"@

# Save trust policy to file
$TRUST_POLICY | Out-File -FilePath trust-policy.json

# Create IAM role
aws iam create-role --role-name SageMakerFraudDetectionRole --assume-role-policy-document file://trust-policy.json

# Attach managed policies
aws iam attach-role-policy --role-name SageMakerFraudDetectionRole --policy-arn arn:aws:iam::aws:policy/AmazonSageMakerFullAccess
aws iam attach-role-policy --role-name SageMakerFraudDetectionRole --policy-arn arn:aws:iam::aws:policy/AmazonS3FullAccess
aws iam attach-role-policy --role-name SageMakerFraudDetectionRole --policy-arn arn:aws:iam::aws:policy/CloudWatchLogsFullAccess
aws iam attach-role-policy --role-name SageMakerFraudDetectionRole --policy-arn arn:aws:iam::aws:policy/AmazonSageMakerFeatureStoreAccess

# Get role ARN
aws iam get-role --role-name SageMakerFraudDetectionRole --query 'Role.Arn' --output text
```

### 3. Upload Data to S3
```powershell
# Upload data files
aws s3 cp data/claims.csv s3://$BUCKET_NAME/data/raw/claims.csv
aws s3 cp data/customers.csv s3://$BUCKET_NAME/data/raw/customers.csv

# Verify upload
aws s3 ls s3://$BUCKET_NAME/data/raw/
```

## Pipeline Deployment Commands

### 1. Quick Deployment (Automated)
```powershell
# Run complete automated deployment
python main.py

# Or use the script directly
python scripts/setup_and_deploy.py
```

### 2. Step-by-Step Deployment

#### Data Processing
```powershell
# Run data processing only
python -c "from src.feature_engineering.data_processor import FraudDataProcessor; from config.config import get_config; processor = FraudDataProcessor(get_config()); processor.process_pipeline()"
```

#### Hyperparameter Tuning
```powershell
# Run hyperparameter tuning
python scripts/hyperparameter_tuning.py

# Monitor tuning job
aws sagemaker list-hyper-parameter-tuning-jobs --status-equals InProgress --query 'HyperParameterTuningJobSummaries[0].HyperParameterTuningJobName' --output text
```

#### Pipeline Execution
```powershell
# Execute SageMaker Pipeline
python -c "from pipelines.fraud_detection_pipeline import FraudDetectionPipeline; from config.config import get_config; pipeline = FraudDetectionPipeline(get_config()); pipeline.run_pipeline()"
```

### 3. Individual Component Deployment

#### Feature Store Setup
```powershell
# Create Feature Group
aws sagemaker create-feature-group --cli-input-json '{
    "FeatureGroupName": "fraud-detection-features",
    "RecordIdentifierFeatureName": "policy_id",
    "EventTimeFeatureName": "event_time",
    "FeatureDefinitions": [...],
    "OnlineStoreConfig": {"EnableOnlineStore": true},
    "OfflineStoreConfig": {"S3StorageConfig": {"S3Uri": "s3://'$BUCKET_NAME'/feature-store/"}},
    "RoleArn": "arn:aws:iam::ACCOUNT:role/SageMakerFraudDetectionRole"
}'
```

#### Model Training
```powershell
# Create training job directly
aws sagemaker create-training-job --cli-input-json '{
    "TrainingJobName": "fraud-detection-training-$(date +%Y%m%d%H%M%S)",
    "AlgorithmSpecification": {
        "TrainingImage": "433757028032.dkr.ecr.us-west-2.amazonaws.com/xgboost:latest",
        "TrainingInputMode": "File"
    },
    "RoleArn": "arn:aws:iam::ACCOUNT:role/SageMakerFraudDetectionRole",
    "InputDataConfig": [...],
    "OutputDataConfig": {"S3OutputPath": "s3://'$BUCKET_NAME'/models/"},
    "ResourceConfig": {
        "InstanceType": "ml.m5.xlarge",
        "InstanceCount": 1,
        "VolumeSizeInGB": 30
    },
    "StoppingCondition": {"MaxRuntimeInSeconds": 86400},
    "HyperParameters": {...}
}'
```

## Monitoring & Management Commands

### Pipeline Monitoring
```powershell
# List all pipelines
aws sagemaker list-pipelines

# Get pipeline execution status
aws sagemaker list-pipeline-executions --pipeline-name fraud-detection-pipeline

# Describe pipeline execution
$EXECUTION_ARN = "arn:aws:sagemaker:region:account:pipeline/fraud-detection-pipeline/execution/..."
aws sagemaker describe-pipeline-execution --pipeline-execution-arn $EXECUTION_ARN

# List pipeline execution steps
aws sagemaker list-pipeline-execution-steps --pipeline-execution-arn $EXECUTION_ARN
```

### Model Registry Management
```powershell
# List model packages
aws sagemaker list-model-packages --model-package-group-name fraud-detection-models

# Approve model
$MODEL_PACKAGE_ARN = "arn:aws:sagemaker:region:account:model-package/fraud-detection-models/..."
aws sagemaker update-model-package --model-package-arn $MODEL_PACKAGE_ARN --model-approval-status Approved

# Create endpoint configuration
aws sagemaker create-endpoint-config --endpoint-config-name fraud-detection-endpoint-config --production-variants '[{
    "ModelName": "fraud-detection-model",
    "VariantName": "AllTraffic",
    "InitialInstanceCount": 1,
    "InstanceType": "ml.m5.large",
    "InitialVariantWeight": 1
}]'

# Create endpoint
aws sagemaker create-endpoint --endpoint-name fraud-detection-endpoint --endpoint-config-name fraud-detection-endpoint-config
```

### Batch Transform Jobs
```powershell
# Create batch transform job
aws sagemaker create-transform-job --transform-job-name fraud-batch-transform-$(date +%Y%m%d%H%M%S) --model-name fraud-detection-model --transform-input '{
    "DataSource": {
        "S3DataSource": {
            "S3DataType": "S3Prefix",
            "S3Uri": "s3://'$BUCKET_NAME'/batch-input/",
            "S3DataDistributionType": "FullyReplicated"
        }
    },
    "ContentType": "text/csv",
    "SplitType": "Line"
}' --transform-output '{
    "S3OutputPath": "s3://'$BUCKET_NAME'/batch-output/",
    "Accept": "text/csv",
    "AssembleWith": "Line"
}' --transform-resources '{
    "InstanceType": "ml.m5.large",
    "InstanceCount": 1
}'
```

### Feature Store Operations
```powershell
# Describe feature group
aws sagemaker describe-feature-group --feature-group-name fraud-detection-features

# Get record from online store
aws sagemaker-featurestore-runtime get-record --feature-group-name fraud-detection-features --record-identifier-value-as-string "12345"

# Query offline store (via Athena)
aws athena start-query-execution --query-string "SELECT * FROM fraud_detection_features WHERE policy_id = '12345'" --result-configuration "OutputLocation=s3://$BUCKET_NAME/athena-results/"
```

## Troubleshooting Commands

### Debugging Pipeline Issues
```powershell
# Check CloudWatch logs for training jobs
aws logs describe-log-groups --log-group-name-prefix "/aws/sagemaker/TrainingJobs"

# Get training job logs
$TRAINING_JOB_NAME = "fraud-detection-training-20241201120000"
aws logs get-log-events --log-group-name "/aws/sagemaker/TrainingJobs/$TRAINING_JOB_NAME" --log-stream-name "$TRAINING_JOB_NAME/algo-1-1234567890"

# Check processing job logs
aws logs get-log-events --log-group-name "/aws/sagemaker/ProcessingJobs" --log-stream-name "processing-job-name/algo-1-1234567890"

# Pipeline execution failures
aws sagemaker describe-pipeline-execution --pipeline-execution-arn $EXECUTION_ARN --query 'PipelineExecutionDescription.FailureReason'
```

### Resource Cleanup
```powershell
# Delete endpoints
aws sagemaker delete-endpoint --endpoint-name fraud-detection-endpoint
aws sagemaker delete-endpoint-config --endpoint-config-name fraud-detection-endpoint-config

# Delete models
aws sagemaker delete-model --model-name fraud-detection-model

# Stop training jobs (if needed)
aws sagemaker stop-training-job --training-job-name $TRAINING_JOB_NAME

# Delete feature group
aws sagemaker delete-feature-group --feature-group-name fraud-detection-features

# Clean up S3 (be careful!)
aws s3 rm s3://$BUCKET_NAME/ --recursive

# Delete S3 bucket
aws s3 rb s3://$BUCKET_NAME --force

# Delete IAM role
aws iam detach-role-policy --role-name SageMakerFraudDetectionRole --policy-arn arn:aws:iam::aws:policy/AmazonSageMakerFullAccess
aws iam detach-role-policy --role-name SageMakerFraudDetectionRole --policy-arn arn:aws:iam::aws:policy/AmazonS3FullAccess
aws iam detach-role-policy --role-name SageMakerFraudDetectionRole --policy-arn arn:aws:iam::aws:policy/CloudWatchLogsFullAccess
aws iam delete-role --role-name SageMakerFraudDetectionRole
```

### Performance Monitoring
```powershell
# Model performance metrics
aws cloudwatch get-metric-statistics --namespace "AWS/SageMaker" --metric-name "ModelLatency" --start-time 2024-01-01T00:00:00Z --end-time 2024-01-02T00:00:00Z --period 3600 --statistics Average --dimensions Name=EndpointName,Value=fraud-detection-endpoint

# Endpoint utilization
aws cloudwatch get-metric-statistics --namespace "AWS/SageMaker" --metric-name "CPUUtilization" --start-time 2024-01-01T00:00:00Z --end-time 2024-01-02T00:00:00Z --period 3600 --statistics Average --dimensions Name=EndpointName,Value=fraud-detection-endpoint
```

## Development Workflow

### Making Changes
```powershell
# 1. Make your changes to the code

# 2. Run tests
python -m pytest tests/ -v

# 3. Format code
black src/ scripts/ tests/

# 4. Re-deploy pipeline
python main.py

# 5. Monitor execution
aws sagemaker list-pipeline-executions --pipeline-name fraud-detection-pipeline --max-results 1
```

### Adding New Features
```powershell
# 1. Add new features to data_processor.py
# 2. Update tests
# 3. Run feature engineering step
python -c "from src.feature_engineering.data_processor import FraudDataProcessor; from config.config import get_config; processor = FraudDataProcessor(get_config()); processor.process_pipeline()"

# 4. Re-run hyperparameter tuning if needed
python scripts/hyperparameter_tuning.py
```

## Integration with CI/CD

### GitHub Actions Example
```yaml
name: Deploy Fraud Detection Pipeline
on:
  push:
    branches: [main]
jobs:
  deploy:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v2
      - name: Setup Python
        uses: actions/setup-python@v2
        with:
          python-version: '3.11'
      - name: Configure AWS credentials
        uses: aws-actions/configure-aws-credentials@v1
        with:
          aws-access-key-id: ${{ secrets.AWS_ACCESS_KEY_ID }}
          aws-secret-access-key: ${{ secrets.AWS_SECRET_ACCESS_KEY }}
          aws-region: us-west-2
      - name: Install dependencies
        run: |
          pip install -e ".[dev,ml,monitoring]"
      - name: Run tests
        run: |
          pytest tests/ -v
      - name: Deploy pipeline
        run: |
          python main.py
```

This comprehensive guide covers all the commands needed to deploy, manage, and troubleshoot the fraud detection pipeline on AWS SageMaker.
