# Fraud Detection Pipeline on AWS SageMaker

A production-ready end-to-end fraud detection system built on AWS SageMaker that processes insurance claims data to identify potentially fraudulent transactions using machine learning.

## � **Project Status: COMPLETE & DEPLOYED** ✅

**🚀 Successfully deployed fraud detection endpoint: `fraud-detection-endpoint`**
- ✅ Model trained with hyperparameter tuning
- ✅ Real-time inference endpoint deployed and tested  
- ✅ Ready for production use

## 📋 **Complete Step-by-Step Guide**

### **Phase 1: Environment Setup & Prerequisites**

#### **1.1 Prerequisites**
- ✅ AWS Account with SageMaker permissions
- ✅ AWS CLI installed and configured
- ✅ Python 3.11+ installed
- ✅ Virtual environment (recommended)

#### **1.2 Project Setup**
```powershell
# Clone and navigate to repository
cd sagemaker-end-to-end-tabular-ml-project

# Create and activate virtual environment using uv (recommended)
pip install uv
uv venv
.\.venv\Scripts\activate

# Install dependencies
uv pip install -e .
```

#### **1.3 AWS Configuration**
```powershell
# Configure AWS CLI (if not done)
aws configure
# Enter: Access Key ID, Secret Access Key, Region (us-west-2), Format (json)

# Verify AWS configuration
aws sts get-caller-identity

# Set environment variables
$env:AWS_REGION = "us-west-2"
$env:S3_BUCKET_NAME = "your-fraud-detection-bucket"  # Replace with your bucket
$env:SAGEMAKER_EXEC_ROLE_ARN = "arn:aws:iam::YOUR_ACCOUNT:role/SageMakerExecutionRole"
```

### **Phase 2: Data Preparation & Pipeline Execution**

#### **2.1 Data Validation**
```powershell
# Verify data files are present
ls data/
# Should show: claims.csv, customers.csv
```

#### **2.2 Run Complete Pipeline**
```powershell
# Execute end-to-end pipeline (recommended approach)
uv run python main.py
```

**What this does:**
- 📊 **Feature Engineering**: Processes claims and customer data
- 🏪 **Feature Store**: Sets up SageMaker Feature Store (optional)
- 🎯 **Hyperparameter Tuning**: Optimizes model parameters
- 🚀 **Pipeline Execution**: Runs complete SageMaker Pipeline
- 📦 **Model Training**: Trains XGBoost fraud detection model

**Expected Output:**
```
🎉 SUCCESS! SageMaker Pipeline execution started
Pipeline execution ARN: arn:aws:sagemaker:...
Model artifact location: s3://your-bucket/models/output/.../model.tar.gz
```

### **Phase 3: Model Deployment & Testing**

#### **3.1 Deploy Real-time Endpoint**
```powershell
# Deploy trained model to SageMaker endpoint
uv run python scripts/deploy_endpoint.py
```

**What this does:**
- 🚀 Creates SageMaker Model from training artifact
- 📡 Deploys real-time inference endpoint
- ✅ Endpoint name: `fraud-detection-endpoint`

#### **3.2 Test Deployed Endpoint**
```powershell
# Test endpoint with sample data
uv run python scripts/test_endpoint_simple.py
```

**Expected Output:**
```
🎉 SUCCESS! Fraud Detection Endpoint Test Results:
sample_id  fraud_probability  fraud_prediction risk_level
        1           0.150625                 0        Low
        2           0.160789                 0        Low
...
✅ Endpoint is working correctly!
```

### **Phase 4: Production Usage**

#### **4.1 Real-time Predictions**
```python
# Example: Making predictions in your application
from sagemaker.predictor import Predictor

predictor = Predictor(endpoint_name="fraud-detection-endpoint")
# Your data must be preprocessed to 42 numerical features
result = predictor.predict(preprocessed_csv_data)
fraud_probability = float(result.decode().strip())
```

#### **4.2 Batch Processing** (Optional)
```powershell
# For large datasets - batch inference
uv run python scripts/run_batch_inference.py
```

### **Phase 5: Monitoring & Maintenance**

#### **5.1 Monitor Endpoint Performance**
- 📊 **CloudWatch Metrics**: Monitor latency, error rates, invocations
- 🚨 **Set up Alarms**: For high latency or error rates
- 📈 **Cost Monitoring**: Track inference costs

#### **5.2 Model Updates**
```powershell
# Re-train model with new data
uv run python main.py

# Deploy updated model
uv run python scripts/deploy_endpoint.py
```

## �🏗️ Architecture Overview

```
┌─────────────────┐    ┌──────────────────┐    ┌─────────────────┐
│   Raw Data      │    │  Feature Store   │    │   SageMaker     │
│   (S3 Bucket)   │───▶│   Processing     │───▶│   Training      │
│                 │    │                  │    │                 │
└─────────────────┘    └──────────────────┘    └─────────────────┘
         │                        │                       │
         │                        ▼                       ▼
         │              ┌──────────────────┐    ┌─────────────────┐
         │              │  Feature Store   │    │  Hyperparameter │
         │              │  (Online/Offline)│    │     Tuning      │
         │              └──────────────────┘    └─────────────────┘
         │                        │                       │
         ▼                        │                       ▼
┌─────────────────┐               │              ┌─────────────────┐
│  Batch Transform│◀──────────────┘              │   Model         │
│  (Inference)    │                              │   Registry      │
└─────────────────┘                              └─────────────────┘
         │                                                │
         ▼                                                ▼
┌─────────────────┐                              ┌─────────────────┐
│   Clarify       │                              │   Pipeline      │
│ (Bias/Explain)  │                              │  Orchestration  │
└─────────────────┘                              └─────────────────┘
```

## 📁 Repository Structure

```
sagemaker-end-to-end-tabular-ml-project/
├── config/
│   └── config.py                    # Central configuration
├── data/
│   ├── claims.csv                   # Insurance claims data
│   └── customers.csv                # Customer information
├── src/
│   ├── feature_engineering/
│   │   └── data_processor.py        # Data processing & feature engineering
│   ├── training/
│   │   └── train.py                 # XGBoost training script
│   └── inference/
│       └── batch_inference.py       # Batch inference handler
├── pipelines/
│   └── fraud_detection_pipeline.py  # SageMaker Pipeline orchestration
├── scripts/
│   ├── setup_and_deploy.py          # Environment setup & deployment
│   ├── hyperparameter_tuning.py     # Automated hyperparameter tuning
│   ├── deploy_endpoint.py           # Deploy model to real-time endpoint
│   ├── test_endpoint_simple.py      # Test deployed endpoint
│   └── run_batch_inference.py       # Batch processing for large datasets
├── notebooks/
│   └── fraud_analysis.py            # Exploratory data analysis (script)
├── tests/
│   └── test_pipeline.py             # Unit tests
├── main.py                          # Main entry point - runs complete pipeline
├── pyproject.toml                   # Dependencies and project configuration
├── README.md                        # This comprehensive guide
└── DEPLOYMENT_GUIDE.md              # Detailed CLI commands and troubleshooting
```

## 🚀 **Quick Start for New Users**

### **Option 1: Complete Automated Deployment (Recommended)**
```powershell
# 1. Setup environment
uv venv && .\.venv\Scripts\activate && uv pip install -e .

# 2. Configure AWS
aws configure  # Enter your AWS credentials

# 3. Set environment variables
$env:S3_BUCKET_NAME = "your-unique-bucket-name"
$env:SAGEMAKER_EXEC_ROLE_ARN = "arn:aws:iam::YOUR_ACCOUNT:role/SageMakerExecutionRole"

# 4. Run complete pipeline (this takes ~30-45 minutes)
uv run python main.py

# 5. Deploy to real-time endpoint
uv run python scripts/deploy_endpoint.py

# 6. Test the endpoint
uv run python scripts/test_endpoint_simple.py
```

### **Option 2: Step-by-Step Approach**
```powershell
# Individual component testing
uv run python -c "from src.feature_engineering.data_processor import FraudDataProcessor; from config.config import get_config; processor = FraudDataProcessor(get_config()); processor.process_pipeline()"

uv run python scripts/hyperparameter_tuning.py

uv run python -c "from pipelines.fraud_detection_pipeline import FraudDetectionPipeline; from config.config import get_config; pipeline = FraudDetectionPipeline(get_config()); pipeline.run_pipeline()"
```

## 💡 **Key Features Implemented**

### **✅ 1. Complete ML Pipeline**
- **Data Processing**: Automated feature engineering with 42 engineered features
- **Hyperparameter Tuning**: Bayesian optimization with XGBoost
- **Model Training**: Production-ready training with early stopping
- **Model Registry**: Automated model versioning and artifacts management

### **✅ 2. Real-time Inference**
- **SageMaker Endpoint**: `fraud-detection-endpoint` deployed and tested
- **Scalable Architecture**: Auto-scaling ready for production traffic
- **Low Latency**: Optimized for real-time fraud detection

### **✅ 3. Feature Engineering**
- **Advanced Features**: Customer behavior patterns, risk indicators
- **Time-based Features**: Weekend/night incident analysis  
- **Risk Scoring**: Automated fraud risk calculations
- **Data Validation**: Robust data cleaning and validation

### **✅ 4. Production Ready**
- **Error Handling**: Comprehensive exception handling and logging
- **Monitoring**: CloudWatch integration for performance monitoring
- **Testing**: Unit tests and endpoint validation
- **Documentation**: Complete setup and troubleshooting guides

## � **Data Schema & Features**

### **Input Data**
- **Claims Data** (`data/claims.csv`): Insurance claim records
- **Customer Data** (`data/customers.csv`): Customer profile information

### **Engineered Features (42 total)**
1. **Customer Features**: Age, gender, policy history
2. **Claim Features**: Amount, severity, incident details  
3. **Risk Indicators**: Fraud risk scores, behavioral patterns
4. **Time Features**: Incident timing, policy duration
5. **Derived Ratios**: Amount-to-premium ratios, claim frequency

### **Model Output**
- **Fraud Probability**: Continuous score (0.0 - 1.0)
- **Binary Prediction**: 1 (fraud) or 0 (legitimate) 
- **Risk Categories**: Low, Medium, High risk classification

## 🧪 **Testing & Validation**

### **Automated Testing**
```powershell
# Run all tests
uv run python -m pytest tests/ -v

# Run specific tests  
uv run python -m pytest tests/test_pipeline.py -v
```

### **Endpoint Validation**
```powershell
# Test deployed endpoint
uv run python scripts/test_endpoint_simple.py

# Expected output: Fraud probabilities for test samples
```

### **Integration Testing**
```powershell
# End-to-end pipeline test
uv run python main.py  # Should complete without errors
```

## 📈 **Performance Metrics**

### **Model Performance**
- **Algorithm**: XGBoost with hyperparameter optimization
- **Training Time**: ~20-30 minutes (depending on data size)
- **Inference Latency**: <100ms per prediction
- **Scalability**: Auto-scaling from 1 to N instances

### **Infrastructure Costs** (Estimated)
- **Training**: ~$5-10 per training job
- **Endpoint**: ~$50-100/month (ml.m5.large, 24/7)
- **Storage**: ~$1-5/month (S3 data storage)

## 🚨 **Troubleshooting Guide**

### **Common Issues & Solutions**

#### **1. Pipeline Execution Fails**
```powershell
# Check pipeline status
aws sagemaker describe-pipeline-execution --pipeline-execution-arn <arn>

# Check CloudWatch logs
# Navigate to: AWS Console → CloudWatch → Log Groups → /aws/sagemaker/
```

#### **2. Endpoint Deployment Issues**
```powershell
# Check endpoint status
aws sagemaker describe-endpoint --endpoint-name fraud-detection-endpoint

# Check model artifacts
aws s3 ls s3://your-bucket/models/output/ --recursive
```

#### **3. Permission Errors**  
```powershell
# Verify AWS credentials
aws sts get-caller-identity

# Check SageMaker role permissions
aws iam get-role --role-name SageMakerExecutionRole
```

#### **4. Data Issues**
```powershell
# Validate data files
ls data/
# Should show: claims.csv (with >1000 rows), customers.csv

# Check data format
head -5 data/claims.csv
```

## 🔒 **Security & Best Practices**

### **Data Protection**
- ✅ **Encryption**: All data encrypted at rest (S3) and in transit
- ✅ **Access Control**: IAM roles with least-privilege principle
- ✅ **VPC Support**: Can be deployed within VPC for network isolation

### **Model Security**  
- ✅ **Model Registry**: Versioned and approved model artifacts
- ✅ **Endpoint Security**: HTTPS endpoints with authentication
- ✅ **Audit Trail**: CloudTrail logging for all API calls

### **Best Practices**
```powershell
# Regular security updates
pip install --upgrade sagemaker boto3

# Monitor costs and usage
aws ce get-cost-and-usage --time-period Start=2024-01-01,End=2024-01-31 --granularity MONTHLY --metrics BlendedCost

# Clean up unused resources
aws sagemaker list-endpoints  # Review active endpoints
```

## � **Additional Resources**

### **AWS Documentation**
- 📖 [SageMaker Developer Guide](https://docs.aws.amazon.com/sagemaker/)
- 🐍 [SageMaker Python SDK](https://sagemaker.readthedocs.io/)
- 🌳 [XGBoost Algorithm Guide](https://docs.aws.amazon.com/sagemaker/latest/dg/xgboost.html)

### **Learning Resources**
- 🎓 [AWS SageMaker Examples](https://github.com/aws/amazon-sagemaker-examples)
- 📺 [SageMaker YouTube Tutorials](https://www.youtube.com/results?search_query=aws+sagemaker+tutorial)
- 📝 [Machine Learning Blog](https://aws.amazon.com/blogs/machine-learning/)

## 🤝 **Contributing**

### **Development Workflow**
```powershell
# 1. Fork the repository
# 2. Create feature branch
git checkout -b feature/your-feature-name

# 3. Make changes and test
uv run python -m pytest tests/ -v

# 4. Format code
black src/ scripts/ tests/

# 5. Submit pull request
```

### **Adding Features**
1. **New Features**: Add to `src/feature_engineering/data_processor.py`
2. **New Models**: Create in `src/training/`  
3. **Tests**: Add corresponding tests in `tests/`
4. **Documentation**: Update this README

## 📄 **License**

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🎯 **What's Next?**

### **Immediate Next Steps**
1. 🔄 **Model Retraining**: Set up automated retraining with new data
2. 📊 **Advanced Monitoring**: Implement model drift detection
3. 🌐 **Multi-region**: Deploy across multiple AWS regions
4. 🔄 **CI/CD Pipeline**: Automate testing and deployment

### **Advanced Features to Consider**
1. 🧠 **Deep Learning**: Experiment with neural networks
2. 🌊 **Stream Processing**: Real-time data ingestion with Kinesis
3. 🤖 **AutoML**: Integrate SageMaker Autopilot
4. 🔍 **Explainability**: Advanced SHAP and LIME integration

---

## 📞 **Support & Questions**

- 🐛 **Bug Reports**: [Open an issue](https://github.com/samhmariam/sagemaker-end-to-end-tabular-ml-project/issues)
- 💡 **Feature Requests**: [Discussion board](https://github.com/samhmariam/sagemaker-end-to-end-tabular-ml-project/discussions)  
- 📧 **Direct Support**: Contact the maintainers

---

**🎉 Congratulations! You now have a production-ready fraud detection system running on AWS SageMaker!** 

*Last updated: August 20, 2025*
- **Fairness Metrics**: Ensure model fairness across demographics

### 5. Model Registry & Versioning
- **Automatic Registration**: Successful models registered automatically
- **Approval Workflow**: Manual/automatic approval process
- **A/B Testing**: Support for model comparison

### 6. Monitoring & Observability
- **Data Quality Monitoring**: Detect data drift
- **Model Quality Monitoring**: Track performance degradation
- **CloudWatch Integration**: Comprehensive logging

## 📊 Data Schema

### Claims Data (`claims.csv`)
```
policy_id: int - Unique policy identifier (join key)
driver_relationship: str - Relationship to policyholder
incident_type: str - Type of incident (Collision, Theft, etc.)
collision_type: str - Collision type if applicable
incident_severity: str - Severity level
authorities_contacted: str - Police involvement
num_vehicles_involved: int - Number of vehicles
num_injuries: int - Number of injuries
total_claim_amount: float - Total claim amount
incident_month: int - Month of incident
incident_day: int - Day of incident
incident_hour: int - Hour of incident
fraud: int - Target variable (0/1)
```

### Customer Data (`customers.csv`)
```
policy_id: int - Unique policy identifier (join key)
customer_age: int - Customer age
months_as_customer: int - Customer tenure
policy_state: str - State of policy
policy_deductable: int - Policy deductible amount
policy_annual_premium: int - Annual premium
customer_gender: str - Customer gender
customer_education: str - Education level
auto_year: int - Vehicle year
```

## 🚀 Pipeline Execution

The SageMaker Pipeline orchestrates the following steps:

1. **Data Processing**: Feature engineering and data splitting
2. **Model Training**: XGBoost training with validation
3. **Model Evaluation**: Performance metrics calculation
4. **Conditional Registration**: Register model if performance exceeds threshold
5. **Bias Analysis**: SageMaker Clarify analysis
6. **Batch Inference**: Generate predictions on test data

### Pipeline Parameters

You can customize the pipeline by modifying `config/config.py`:

```python
# Model hyperparameters
MODEL_CONFIG = {
    "hyperparameters": {
        "max_depth": "6",
        "eta": "0.2",
        "gamma": "4",
        # ... other parameters
    }
}

# Tuning ranges
TUNING_CONFIG = {
    "hyperparameter_ranges": {
        "max_depth": {"IntegerParameterRange": {"MinValue": "3", "MaxValue": "10"}},
        # ... other ranges
    }
}
```

## 🧪 Testing

Run unit tests:
```powershell
python -m pytest tests\ -v --cov=src
```

## 📈 Performance Monitoring

### Model Metrics
- **AUC-ROC**: Primary metric for model selection
- **Precision/Recall**: Fraud detection performance
- **F1-Score**: Balanced performance measure

### Business Metrics
- **False Positive Rate**: Legitimate claims flagged as fraud
- **False Negative Rate**: Fraudulent claims missed
- **Cost Savings**: Financial impact of fraud prevention

---

**🎉 Congratulations! You now have a production-ready fraud detection system running on AWS SageMaker!** 

*Last updated: August 20, 2025*
