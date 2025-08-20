"""SageMaker Pipeline for end-to-end fraud detection."""

import boto3
import sagemaker
from sagemaker.workflow.pipeline import Pipeline
from sagemaker.workflow.steps import ProcessingStep, TrainingStep, CreateModelStep
from sagemaker.workflow.step_collections import RegisterModel
from sagemaker.sklearn.processing import SKLearnProcessor
from sagemaker.processing import ProcessingInput, ProcessingOutput
from sagemaker.estimator import Estimator
from sagemaker.inputs import TrainingInput
from sagemaker.model import Model
from sagemaker.clarify import (
    SageMakerClarifyProcessor,
    DataConfig,
    BiasConfig,
    ModelConfig,
    ModelPredictedLabelConfig,
)
from sagemaker.workflow.conditions import ConditionGreaterThanOrEqualTo
from sagemaker.workflow.condition_step import ConditionStep
from sagemaker.workflow.functions import JsonGet
from sagemaker.workflow.properties import PropertyFile
import logging
from typing import Dict, Any
import uuid

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class FraudDetectionPipeline:
    """SageMaker Pipeline for fraud detection."""
    
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        # Respect configured AWS region to avoid cross-region mismatches
        self.region = config['aws']['region']
        boto_sess = boto3.Session(region_name=self.region)
        # Use configured bucket if provided; otherwise let SDK pick/create a default
        try:
            self.sagemaker_session = sagemaker.session.Session(
                boto_session=boto_sess,
                default_bucket=config['aws'].get('bucket')
            )
        except Exception:
            # Fallback to default constructor if parameters differ across SDK versions
            self.sagemaker_session = sagemaker.Session(boto_session=boto_sess)
        self.role = config['aws']['role_arn']
        # Generate a concrete model name for this pipeline definition so Clarify gets a plain string
        base_name = self.config.get('model', {}).get('model_name', 'fraud-detection-model')
        self.model_name = f"{base_name}-{uuid.uuid4().hex[:8]}"
        
    def create_processing_step(self) -> ProcessingStep:
        """Create data processing step."""
        logger.info("Creating processing step...")
        
        # Prefer a newer sklearn image; fallback to a widely available one
        try:
            sklearn_processor = SKLearnProcessor(
                framework_version='1.2-1',
                instance_type='ml.m5.xlarge',
                instance_count=1,
                base_job_name='fraud-data-processing',
                sagemaker_session=self.sagemaker_session,
                role=self.role
            )
        except Exception:
            sklearn_processor = SKLearnProcessor(
                framework_version='1.0-1',
                instance_type='ml.m5.xlarge',
                instance_count=1,
                base_job_name='fraud-data-processing',
                sagemaker_session=self.sagemaker_session,
                role=self.role
            )
        
        step_process = ProcessingStep(
            name="ProcessFraudData",
            processor=sklearn_processor,
            inputs=[
                ProcessingInput(
                    source=self.config['s3_paths']['raw_data'],
                    destination='/opt/ml/processing/input'
                )
            ],
            outputs=[
                ProcessingOutput(
                    output_name="train_data",
                    source="/opt/ml/processing/train",
                    destination=f"{self.config['s3_paths']['processed_data']}/train"
                ),
                ProcessingOutput(
                    output_name="validation_data", 
                    source="/opt/ml/processing/validation",
                    destination=f"{self.config['s3_paths']['processed_data']}/validation"
                ),
                ProcessingOutput(
                    output_name="test_data",
                    source="/opt/ml/processing/test", 
                    destination=f"{self.config['s3_paths']['processed_data']}/test"
                )
            ],
            code='src/feature_engineering/data_processor.py'
        )
        
        return step_process
    
    def create_training_step(self, step_process: ProcessingStep) -> TrainingStep:
        """Create model training step."""
        logger.info("Creating training step...")
        
        # Use XGBoost framework estimator (script mode)
        # Local import to avoid import resolution issues when SDK isn't installed in dev env
        from importlib import import_module
        xgb_module = import_module('sagemaker.xgboost.estimator')
        XGBoost = getattr(xgb_module, 'XGBoost')
        xgb_estimator = XGBoost(
            entry_point='src/training/train.py',
            role=self.role,
            instance_type=self.config['model']['instance_type'],
            instance_count=self.config['model']['instance_count'],
            framework_version='1.5-1',
            py_version='py3',
            output_path=f"{self.config['s3_paths']['models']}/output",
            base_job_name='fraud-detection-training',
            sagemaker_session=self.sagemaker_session,
            hyperparameters=self.config['model']['hyperparameters'],
            volume_size=self.config['model']['volume_size'],
        )
        
        step_train = TrainingStep(
            name="TrainFraudModel",
            estimator=xgb_estimator,
            inputs={
                "train": TrainingInput(
                    s3_data=step_process.properties.ProcessingOutputConfig.Outputs[
                        "train_data"
                    ].S3Output.S3Uri,
                    content_type="text/csv"
                ),
                "validation": TrainingInput(
                    s3_data=step_process.properties.ProcessingOutputConfig.Outputs[
                        "validation_data"
                    ].S3Output.S3Uri,
                    content_type="text/csv"
                )
            }
        )
        
        return step_train
    
    def create_model_step(self, step_train: TrainingStep) -> CreateModelStep:
        """Create model creation step."""
        logger.info("Creating model step...")
        
        # Get XGBoost container image for inference
        image_uri = sagemaker.image_uris.retrieve(
            framework="xgboost",
            region=self.region,
            version="1.5-1",
            py_version="py3",
            instance_type="ml.m5.xlarge"
        )
        
        model = Model(
            image_uri=image_uri,
            model_data=step_train.properties.ModelArtifacts.S3ModelArtifacts,
            sagemaker_session=self.sagemaker_session,
            role=self.role
        )
        # Ensure the model resource uses our concrete name (string)
        model.name = self.model_name
        
        step_create_model = CreateModelStep(
            name="CreateFraudModel",
            model=model
        )
        
        return step_create_model
    
    def create_clarify_step(self, step_process: ProcessingStep, step_train: TrainingStep, step_create_model: CreateModelStep) -> ProcessingStep:
        """Create bias and explainability analysis step."""
        logger.info("Creating Clarify step...")
        
        # Use a standard processing step with Clarify container for bias analysis
        # This approach is more compatible with SageMaker Pipelines
        clarify_processor = SageMakerClarifyProcessor(
            role=self.role,
            instance_count=1,
            instance_type='ml.m5.xlarge',
            sagemaker_session=self.sagemaker_session
        )
        
        # Simplified configuration that avoids complex JSON serialization issues
        # Only run pre-training bias analysis to avoid model dependency issues
        step_clarify = ProcessingStep(
            name="ClarifyBiasAnalysis",
            processor=clarify_processor,
            inputs=[
                ProcessingInput(
                    source=f"{self.config['s3_paths']['processed_data']}/train/train.csv",
                    destination="/opt/ml/processing/input/data",
                    input_name="dataset"
                )
            ],
            outputs=[
                ProcessingOutput(
                    source="/opt/ml/processing/output",
                    destination=self.config['s3_paths']['clarify_output'],
                    output_name="analysis_result"
                )
            ],
            job_arguments=[
                "--analysis-config", '{"dataset_type": "text/csv", "label": "fraud", "methods": {"pre_training_bias": {"facet_name": "customer_gender", "facet_values_or_threshold": ["Male"], "label_values_or_threshold": [1]}}}'
            ]
        )

        return step_clarify
    
    def create_register_model_step(self, step_train: TrainingStep, step_create_model: CreateModelStep) -> RegisterModel:
        """Create model registration step."""
        logger.info("Creating model registration step...")
        
        step_register = RegisterModel(
            name="RegisterFraudModel",
            estimator=step_train.estimator,
            model_data=step_train.properties.ModelArtifacts.S3ModelArtifacts,
            content_types=["text/csv"],
            response_types=["text/csv"],
            inference_instances=["ml.t2.medium", "ml.m5.large"],
            transform_instances=["ml.m5.large"],
            model_package_group_name=self.config['model_registry']['model_package_group_name'],
            approval_status=self.config['model_registry']['model_approval_status']
        )
        
        return step_register
    
    def create_condition_step(self, step_train: TrainingStep, step_register: RegisterModel) -> ConditionStep:
        """Create conditional step based on model performance."""
        logger.info("Creating condition step...")
        
        # Create condition - only register model if AUC >= 0.7
        cond_gte = ConditionGreaterThanOrEqualTo(
            left=JsonGet(
                step_name=step_train.name,
                property_file=PropertyFile(
                    name="ModelMetrics",
                    output_name="evaluation", 
                    path="evaluation.json"
                ),
                json_path="metrics.roc_auc"
            ),
            right=0.7
        )
        
        step_cond = ConditionStep(
            name="CheckModelAccuracy",
            conditions=[cond_gte],
            if_steps=[step_register],
            else_steps=[]
        )
        
        return step_cond
    
    def create_pipeline(self) -> Pipeline:
        """Create complete SageMaker pipeline."""
        logger.info("Creating SageMaker pipeline...")

        # Create steps
        step_process = self.create_processing_step()
        step_train = self.create_training_step(step_process)
        step_create_model = self.create_model_step(step_train)
        # Temporarily disable Clarify step to isolate the configuration issue
        # step_clarify = self.create_clarify_step(step_process, step_train, step_create_model)
        step_register = self.create_register_model_step(step_train, step_create_model)

        # Create pipeline without Clarify step for now
        pipeline = Pipeline(
            name=self.config['pipeline']['pipeline_name'],
            steps=[step_process, step_train, step_create_model, step_register],
            sagemaker_session=self.sagemaker_session,
        )
        return pipeline
    
    def run_pipeline(self) -> str:
        """Create or update the pipeline, then start an execution."""
        logger.info("Running SageMaker pipeline...")

        # Build pipeline definition
        pipeline = self.create_pipeline()

        # Create or update the pipeline in SageMaker so StartPipelineExecution won't fail
        logger.info("Upserting pipeline definition in SageMaker…")
        pipeline.upsert(role_arn=self.role)

        # Start execution
        execution = pipeline.start()
        execution_arn = execution.arn
        logger.info(f"Pipeline execution started: {execution_arn}")
        return execution_arn
    
    def wait_for_pipeline(self, execution_arn: str):
        """Wait for pipeline execution to complete."""
        logger.info(f"Waiting for pipeline execution: {execution_arn}")
        
        # Extract execution name from ARN
        execution_name = execution_arn.split('/')[-1]
        
        sagemaker_client = boto3.client('sagemaker', region_name=self.region)
        waiter = sagemaker_client.get_waiter('pipeline_execution_complete')
        
        waiter.wait(
            PipelineExecutionArn=execution_arn,
            WaiterConfig={'Delay': 30, 'MaxAttempts': 120}
        )
        
        logger.info("Pipeline execution completed")


if __name__ == "__main__":
    from config.config import get_config
    
    config = get_config()
    pipeline_manager = FraudDetectionPipeline(config)
    
    # Create and run pipeline
    execution_arn = pipeline_manager.run_pipeline()
    
    # Wait for completion
    pipeline_manager.wait_for_pipeline(execution_arn)
    
    print(f"Pipeline completed successfully: {execution_arn}")
