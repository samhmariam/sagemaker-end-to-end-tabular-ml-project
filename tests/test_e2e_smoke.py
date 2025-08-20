"""End-to-end smoke test for the fraud detection pipeline (mocked AWS).

This test patches AWS/SageMaker interactions so you can validate the full
control flow locally without cloud access or costs. It calls main.main() and
asserts that a pipeline execution ARN is returned.
"""

import os
import sys
import unittest
from unittest.mock import patch


# Ensure project root is on sys.path for imports when running directly
PROJECT_ROOT = os.path.dirname(os.path.dirname(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.append(PROJECT_ROOT)


class TestEndToEndSmoke(unittest.TestCase):
    @patch("pipelines.fraud_detection_pipeline.FraudDetectionPipeline.run_pipeline", return_value="arn:aws:sagemaker:us-west-2:123456789012:pipeline-execution/exe-123")
    @patch("scripts.hyperparameter_tuning.run_hyperparameter_tuning", return_value={
        "tuning_job_name": "fraud-detection-tuning-001",
        "best_training_job": {
            "training_job_name": "best-training-job-001",
            "metric_value": 0.85,
            "hyperparameters": {"max_depth": "6", "eta": "0.2"},
        },
        "analytics": {"completed_jobs": 1},
    })
    @patch("src.feature_engineering.data_processor.FraudDataProcessor.process_pipeline", return_value={
        "train": "s3://demo-bucket/data/processed/train.csv",
        "validation": "s3://demo-bucket/data/processed/validation.csv",
        "test": "s3://demo-bucket/data/processed/test.csv",
        "full_processed": "s3://demo-bucket/data/processed/full_processed.csv",
    })
    @patch("scripts.setup_and_deploy.setup_environment", return_value={
        "bucket_name": "demo-bucket",
        "role_arn": "arn:aws:iam::123456789012:role/SageMakerExecutionRole",
        "region": "us-west-2",
    })
    @patch("scripts.setup_and_deploy.validate_environment", return_value=None)
    def test_e2e_main_returns_execution_arn(self, *_mocks):
        # Import inside test so patches apply before module functions are bound
        import main as entry

        execution_arn = entry.main()
        self.assertIsInstance(execution_arn, str)
        self.assertIn(":pipeline-execution/", execution_arn)


if __name__ == "__main__":
    unittest.main(verbosity=2)
