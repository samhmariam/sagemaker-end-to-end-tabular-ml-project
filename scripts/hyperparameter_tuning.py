"""Hyperparameter tuning for fraud detection model."""

import boto3
import sagemaker
from sagemaker.tuner import HyperparameterTuner, IntegerParameter, ContinuousParameter
from sagemaker.xgboost.estimator import XGBoost
from sagemaker.inputs import TrainingInput
import logging
import time
from typing import Dict, Any

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class FraudModelTuner:
    """Hyperparameter tuner for fraud detection model."""
    
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.sagemaker_session = sagemaker.Session()
        self.role = config['aws']['role_arn']
        self.region = config['aws']['region']
    
    def create_estimator(self) -> XGBoost:
        """Create XGBoost estimator for tuning."""
        logger.info("Creating XGBoost estimator...")
        
        estimator = XGBoost(
            entry_point='src/training/train.py',
            instance_type=self.config['model']['instance_type'],
            instance_count=self.config['model']['instance_count'],
            framework_version='1.5-1',
            py_version='py3',
            output_path=f"{self.config['s3_paths']['models']}tuning/",
            base_job_name='fraud-detection-tuning',
            sagemaker_session=self.sagemaker_session,
            role=self.role,
            volume_size=self.config['model']['volume_size'],
            # Expose validation AUC in logs with a custom name that HPO can match
            metric_definitions=[
                {
                    # Name must match the tuner's objective_metric_name; SageMaker allows colon here
                    'Name': 'validation:auc',
                    'Regex': 'validation[-:_]auc[:=]([0-9.]+)'
                },
                {
                    'Name': 'train:auc',
                    'Regex': 'train[-:_]auc[:=]([0-9.]+)'
                }
            ],
            # Static hyperparameters
            hyperparameters={
                'objective': self.config['model']['hyperparameters']['objective'],
                'eval_metric': self.config['model']['hyperparameters']['eval_metric'],
                'num_round': self.config['model']['hyperparameters']['num_round'],
                'early_stopping_rounds': self.config['model']['hyperparameters']['early_stopping_rounds'],
            }
        )
        
        return estimator
    
    def create_tuner(self, estimator) -> HyperparameterTuner:
        """Create hyperparameter tuner."""
        logger.info("Creating hyperparameter tuner...")
        
        # Define hyperparameter ranges
        hyperparameter_ranges = {
            'max_depth': IntegerParameter(
                self.config['tuning']['hyperparameter_ranges']['max_depth']['IntegerParameterRange']['MinValue'],
                self.config['tuning']['hyperparameter_ranges']['max_depth']['IntegerParameterRange']['MaxValue']
            ),
            'eta': ContinuousParameter(
                self.config['tuning']['hyperparameter_ranges']['eta']['ContinuousParameterRange']['MinValue'],
                self.config['tuning']['hyperparameter_ranges']['eta']['ContinuousParameterRange']['MaxValue']
            ),
            'gamma': ContinuousParameter(
                self.config['tuning']['hyperparameter_ranges']['gamma']['ContinuousParameterRange']['MinValue'],
                self.config['tuning']['hyperparameter_ranges']['gamma']['ContinuousParameterRange']['MaxValue']
            ),
            'min_child_weight': IntegerParameter(
                self.config['tuning']['hyperparameter_ranges']['min_child_weight']['IntegerParameterRange']['MinValue'],
                self.config['tuning']['hyperparameter_ranges']['min_child_weight']['IntegerParameterRange']['MaxValue']
            ),
            'subsample': ContinuousParameter(
                self.config['tuning']['hyperparameter_ranges']['subsample']['ContinuousParameterRange']['MinValue'],
                self.config['tuning']['hyperparameter_ranges']['subsample']['ContinuousParameterRange']['MaxValue']
            )
        }
        
        tuner = HyperparameterTuner(
            estimator=estimator,
            objective_metric_name=self.config['tuning']['objective_metric_name'],
            objective_type=self.config['tuning']['objective_type'],
            hyperparameter_ranges=hyperparameter_ranges,
            max_jobs=self.config['tuning']['max_jobs'],
            max_parallel_jobs=self.config['tuning']['max_parallel_jobs'],
            base_tuning_job_name='fraud-detection-tuning'
        )
        
        return tuner
    
    def run_tuning(self, train_path: str, validation_path: str) -> str:
        """Run hyperparameter tuning job."""
        logger.info("Starting hyperparameter tuning...")
        
        # Create estimator and tuner
        estimator = self.create_estimator()
        tuner = self.create_tuner(estimator)
        
        # Define training inputs
        training_inputs = {
            'train': TrainingInput(
                s3_data=train_path,
                content_type='text/csv'
            ),
            'validation': TrainingInput(
                s3_data=validation_path,
                content_type='text/csv'
            )
        }
        
        # Start tuning job
        logger.info("Starting tuning job with fit()...")
        tuner.fit(training_inputs, wait=False)
        
        # Give the tuning job a moment to register before accessing latest_tuning_job
        time.sleep(5)
        
        tuning_job_name = tuner.latest_tuning_job.name
        logger.info(f"Hyperparameter tuning job started: {tuning_job_name}")
        
        return tuning_job_name
    
    def get_best_training_job(self, tuning_job_name: str) -> Dict[str, Any]:
        """Get best training job from tuning results."""
        logger.info(f"Getting best training job from {tuning_job_name}")
        
        sagemaker_client = boto3.client('sagemaker', region_name=self.region)
        
        response = sagemaker_client.describe_hyper_parameter_tuning_job(
            HyperParameterTuningJobName=tuning_job_name
        )
        
        best_training_job = response.get('BestTrainingJob', {})
        
        if best_training_job:
            best_job_name = best_training_job['TrainingJobName']
            best_metrics = best_training_job['FinalHyperParameterTuningJobObjectiveMetric']
            best_hyperparameters = best_training_job['TunedHyperParameters']
            
            logger.info(f"Best training job: {best_job_name}")
            logger.info(f"Best metric value: {best_metrics['Value']}")
            logger.info(f"Best hyperparameters: {best_hyperparameters}")
            
            return {
                'training_job_name': best_job_name,
                'metric_value': best_metrics['Value'],
                'hyperparameters': best_hyperparameters
            }
        else:
            logger.warning("No best training job found")
            return {}
    
    def wait_for_tuning(self, tuning_job_name: str, delay: int = 60, max_attempts: int = 240):
        """Wait for tuning job to reach a terminal state by polling describe API.

        Terminal states: Completed, Stopped, Failed
        """
        logger.info(f"Waiting for tuning job to complete: {tuning_job_name}")

        sagemaker_client = boto3.client('sagemaker', region_name=self.region)

        # Give the job a moment to be created before first describe call
        time.sleep(30)
        
        attempts = 0
        start = time.time()
        last_status = None
        job_not_found_count = 0

        while attempts < max_attempts:
            try:
                resp = sagemaker_client.describe_hyper_parameter_tuning_job(
                    HyperParameterTuningJobName=tuning_job_name
                )
                status = resp.get('HyperParameterTuningJobStatus')
                if status != last_status:
                    logger.info(f"Tuning job status: {status}")
                    last_status = status
                
                # Reset job not found counter since we found the job
                job_not_found_count = 0
                
            except sagemaker_client.exceptions.ResourceNotFound:
                job_not_found_count += 1
                logger.info(f"Tuning job {tuning_job_name} not found yet (attempt {job_not_found_count}), waiting...")
                
                # If we can't find the job after many attempts, it might not exist
                if job_not_found_count > 10:
                    logger.error(f"Tuning job {tuning_job_name} not found after {job_not_found_count} attempts")
                    raise RuntimeError(f"Tuning job {tuning_job_name} not found in region {self.region}")
                
                time.sleep(delay)
                attempts += 1
                continue
            except Exception as e:
                logger.error(f"Error checking tuning job status: {e}")
                time.sleep(delay)
                attempts += 1
                continue

            # Check for terminal states
            if status in {"Completed", "Stopped"}:
                elapsed = int(time.time() - start)
                logger.info(f"Hyperparameter tuning finished with status {status} after {elapsed}s")
                
                # Try to get best training job, but don't fail if it's not available yet
                best_training_job = resp.get('BestTrainingJob')
                if best_training_job:
                    logger.info(f"Best training job: {best_training_job.get('TrainingJobName', 'Unknown')}")
                else:
                    logger.warning("Best training job not available yet, but tuning job is complete")
                return
                
            elif status == "Failed":
                reason = resp.get('FailureReason', 'Unknown reason')
                elapsed = int(time.time() - start)
                raise RuntimeError(
                    f"Tuning job failed after {elapsed}s. Reason: {reason}"
                )

            attempts += 1
            time.sleep(delay)

        raise TimeoutError(
            f"Timed out waiting for tuning job {tuning_job_name} after {max_attempts} attempts"
        )
    
    def get_tuning_analytics(self, tuning_job_name: str) -> Dict[str, Any]:
        """Get analytics from hyperparameter tuning job."""
        from sagemaker.analytics import HyperparameterTuningJobAnalytics
        
        analytics = HyperparameterTuningJobAnalytics(
            hyperparameter_tuning_job_name=tuning_job_name,
            sagemaker_session=self.sagemaker_session
        )
        
        df = analytics.dataframe()
        
        # Get summary statistics
        summary = {
            'total_jobs': len(df),
            'completed_jobs': len(df[df['TrainingJobStatus'] == 'Completed']),
            'failed_jobs': len(df[df['TrainingJobStatus'] == 'Failed']),
            'best_objective_value': df['FinalObjectiveValue'].max(),
            'worst_objective_value': df['FinalObjectiveValue'].min(),
            'average_objective_value': df['FinalObjectiveValue'].mean()
        }
        
        logger.info(f"Tuning analytics: {summary}")
        return summary
    
    def list_recent_tuning_jobs(self, max_results: int = 10) -> list:
        """List recent hyperparameter tuning jobs."""
        sagemaker_client = boto3.client('sagemaker', region_name=self.region)
        
        try:
            response = sagemaker_client.list_hyper_parameter_tuning_jobs(
                MaxResults=max_results,
                SortBy='CreationTime',
                SortOrder='Descending'
            )
            
            jobs = []
            for job_summary in response.get('HyperParameterTuningJobSummaries', []):
                jobs.append({
                    'name': job_summary['HyperParameterTuningJobName'],
                    'status': job_summary['HyperParameterTuningJobStatus'],
                    'creation_time': job_summary['CreationTime'],
                    'strategy': job_summary.get('Strategy', 'Unknown')
                })
            
            return jobs
        except Exception as e:
            logger.error(f"Error listing tuning jobs: {e}")
            return []


def run_hyperparameter_tuning(config: Dict[str, Any]) -> Dict[str, Any]:
    """Main function to run hyperparameter tuning."""
    logger.info("Starting hyperparameter tuning process...")
    
    tuner = FraudModelTuner(config)
    
    # Define S3 paths for training data
    train_path = f"{config['s3_paths']['processed_data']}train.csv"
    validation_path = f"{config['s3_paths']['processed_data']}validation.csv"
    
    # Run tuning
    tuning_job_name = tuner.run_tuning(train_path, validation_path)
    
    # Wait for completion
    tuner.wait_for_tuning(tuning_job_name)
    
    # Get best results
    best_job_info = tuner.get_best_training_job(tuning_job_name)
    tuning_analytics = tuner.get_tuning_analytics(tuning_job_name)
    
    return {
        'tuning_job_name': tuning_job_name,
        'best_training_job': best_job_info,
        'analytics': tuning_analytics
    }


def main() -> None:
    """CLI entry point for running hyperparameter tuning."""
    import sys
    import os

    # Add project root to path
    sys.path.append(os.path.dirname(os.path.dirname(__file__)))
    from config.config import get_config

    config = get_config()
    results = run_hyperparameter_tuning(config)

    print("🎯 Hyperparameter Tuning Results:")
    print(f"📊 Tuning Job: {results['tuning_job_name']}")
    print(f"🏆 Best Training Job: {results['best_training_job']['training_job_name']}")
    print(f"📈 Best Metric Value: {results['best_training_job']['metric_value']:.4f}")
    print(f"⚙️  Best Hyperparameters: {results['best_training_job']['hyperparameters']}")


if __name__ == "__main__":
    main()
