"""Batch inference script for fraud detection."""

import pandas as pd
import numpy as np
import boto3
import sagemaker
from sagemaker.transformer import Transformer
from sagemaker.inputs import TransformInput
from sagemaker.workflow.steps import TransformStep
import logging
from typing import Dict, Any

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class FraudBatchInference:
    """Batch inference handler for fraud detection."""
    
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.sagemaker_session = sagemaker.Session()
        
    def prepare_batch_data(self, input_df: pd.DataFrame) -> str:
        """Prepare data for batch inference."""
        logger.info("Preparing batch inference data...")
        
        # Remove target column if present
        target_col = self.config['data']['target_column']
        if target_col in input_df.columns:
            input_df = input_df.drop(columns=[target_col])
        
        # Save to S3
        batch_input_path = f"{self.config['s3_paths']['batch_inference']}/input/batch_input.csv"
        input_df.to_csv(batch_input_path, index=False, header=False)
        
        logger.info(f"Batch input data saved to {batch_input_path}")
        return batch_input_path
    
    def run_batch_transform(self, model_name: str, input_path: str) -> str:
        """Run batch transform job."""
        logger.info(f"Starting batch transform job with model {model_name}")
        
        transformer = Transformer(
            model_name=model_name,
            instance_count=1,
            instance_type='ml.m5.xlarge',
            output_path=f"{self.config['s3_paths']['batch_inference']}/output/",
            sagemaker_session=self.sagemaker_session,
            accept='text/csv',
            assemble_with='Line'
        )
        
        # Start transform job
        transformer.transform(
            data=input_path,
            content_type='text/csv',
            split_type='Line',
            wait=True
        )
        
        output_path = f"{transformer.output_path}{transformer.latest_transform_job.name}/batch_input.csv.out"
        logger.info(f"Batch transform completed. Output: {output_path}")
        return output_path
    
    def process_batch_results(self, output_path: str, original_df: pd.DataFrame) -> pd.DataFrame:
        """Process batch inference results."""
        logger.info("Processing batch inference results...")
        
        # Read predictions
        predictions = pd.read_csv(output_path, header=None, names=['fraud_probability'])
        
        # Combine with original data
        results_df = original_df.copy()
        results_df['fraud_probability'] = predictions['fraud_probability']
        results_df['fraud_prediction'] = (predictions['fraud_probability'] > 0.5).astype(int)
        
        # Add risk categories
        results_df['risk_category'] = pd.cut(
            results_df['fraud_probability'],
            bins=[0, 0.3, 0.7, 1.0],
            labels=['Low Risk', 'Medium Risk', 'High Risk']
        )
        
        logger.info(f"Processed {len(results_df)} predictions")
        return results_df
    
    def generate_batch_report(self, results_df: pd.DataFrame) -> Dict[str, Any]:
        """Generate batch inference report."""
        logger.info("Generating batch inference report...")
        
        report = {
            'total_records': len(results_df),
            'high_risk_count': len(results_df[results_df['risk_category'] == 'High Risk']),
            'medium_risk_count': len(results_df[results_df['risk_category'] == 'Medium Risk']),
            'low_risk_count': len(results_df[results_df['risk_category'] == 'Low Risk']),
            'average_fraud_probability': results_df['fraud_probability'].mean(),
            'fraud_predictions': results_df['fraud_prediction'].sum(),
        }
        
        report['high_risk_percentage'] = (report['high_risk_count'] / report['total_records']) * 100
        
        logger.info(f"Batch inference report: {report}")
        return report


def create_batch_transform_step(config: Dict[str, Any], model_name: str) -> TransformStep:
    """Create batch transform step for SageMaker Pipeline."""
    
    transformer = Transformer(
        model_name=model_name,
        instance_count=1,
        instance_type='ml.m5.xlarge',
        output_path=f"{config['s3_paths']['batch_inference']}/output",
        accept='text/csv',
        assemble_with='Line'
    )
    
    transform_inputs = TransformInput(
        data=f"{config['s3_paths']['processed_data']}/test.csv",
        content_type='text/csv',
        split_type='Line'
    )
    
    step_transform = TransformStep(
        name="BatchTransform",
        transformer=transformer,
        inputs=transform_inputs,
        code='src/inference/batch_inference.py'
    )
    
    return step_transform


if __name__ == "__main__":
    from config.config import get_config
    
    config = get_config()
    
    # Example usage
    inference_handler = FraudBatchInference(config)
    
    # Load test data
    test_df = pd.read_csv('data/test.csv')  # Replace with actual test data
    
    # Run batch inference
    input_path = inference_handler.prepare_batch_data(test_df)
    model_name = 'fraud-detection-model-2024'  # Replace with actual model name
    output_path = inference_handler.run_batch_transform(model_name, input_path)
    
    # Process results
    results_df = inference_handler.process_batch_results(output_path, test_df)
    report = inference_handler.generate_batch_report(results_df)
    
    print("Batch inference completed successfully!")
    print(f"Report: {report}")
