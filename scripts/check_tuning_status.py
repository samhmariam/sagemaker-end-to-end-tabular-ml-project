#!/usr/bin/env python3
"""
Utility script to check and manage hyperparameter tuning jobs.
Use this if your tuning job appears stuck while it's actually completed on AWS Console.
"""

import boto3
import sys
import os
from typing import Optional

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(__file__)))
from config.config import get_config


def check_tuning_job_status(tuning_job_name: str, region: str = None) -> dict:
    """Check the current status of a hyperparameter tuning job."""
    if not region:
        config = get_config()
        region = config['aws']['region']
    
    sagemaker_client = boto3.client('sagemaker', region_name=region)
    
    try:
        response = sagemaker_client.describe_hyper_parameter_tuning_job(
            HyperParameterTuningJobName=tuning_job_name
        )
        
        status = response.get('HyperParameterTuningJobStatus')
        best_training_job = response.get('BestTrainingJob', {})
        training_job_status_counts = response.get('TrainingJobStatusCounters', {})
        
        print(f"🔍 Tuning Job Status Check: {tuning_job_name}")
        print("=" * 60)
        print(f"📊 Overall Status: {status}")
        print(f"📅 Creation Time: {response.get('CreationTime')}")
        print(f"📅 Last Modified: {response.get('LastModifiedTime')}")
        
        if response.get('HyperParameterTuningEndTime'):
            print(f"🏁 End Time: {response.get('HyperParameterTuningEndTime')}")
        
        print(f"🔢 Training Job Counts:")
        for status_type, count in training_job_status_counts.items():
            print(f"  • {status_type}: {count}")
        
        if best_training_job:
            print(f"🏆 Best Training Job: {best_training_job.get('TrainingJobName')}")
            if 'FinalHyperParameterTuningJobObjectiveMetric' in best_training_job:
                metric = best_training_job['FinalHyperParameterTuningJobObjectiveMetric']
                print(f"📈 Best Metric: {metric.get('MetricName')} = {metric.get('Value')}")
        else:
            print("⚠️  No best training job found yet")
        
        if response.get('FailureReason'):
            print(f"❌ Failure Reason: {response.get('FailureReason')}")
        
        return response
        
    except sagemaker_client.exceptions.ResourceNotFound:
        print(f"❌ Tuning job '{tuning_job_name}' not found in region {region}")
        return None
    except Exception as e:
        print(f"❌ Error checking tuning job: {str(e)}")
        return None


def stop_tuning_job(tuning_job_name: str, region: str = None) -> bool:
    """Stop a running hyperparameter tuning job."""
    if not region:
        config = get_config()
        region = config['aws']['region']
    
    sagemaker_client = boto3.client('sagemaker', region_name=region)
    
    try:
        # First check if it's stoppable
        response = sagemaker_client.describe_hyper_parameter_tuning_job(
            HyperParameterTuningJobName=tuning_job_name
        )
        
        status = response.get('HyperParameterTuningJobStatus')
        if status in ['Completed', 'Stopped', 'Failed']:
            print(f"⚠️  Tuning job is already in terminal state: {status}")
            return False
        
        # Stop the job
        sagemaker_client.stop_hyper_parameter_tuning_job(
            HyperParameterTuningJobName=tuning_job_name
        )
        
        print(f"🛑 Stop signal sent to tuning job: {tuning_job_name}")
        return True
        
    except Exception as e:
        print(f"❌ Error stopping tuning job: {str(e)}")
        return False


def list_recent_tuning_jobs(region: str = None, max_results: int = 10) -> list:
    """List recent hyperparameter tuning jobs."""
    if not region:
        config = get_config()
        region = config['aws']['region']
    
    sagemaker_client = boto3.client('sagemaker', region_name=region)
    
    try:
        response = sagemaker_client.list_hyper_parameter_tuning_jobs(
            MaxResults=max_results,
            SortBy='CreationTime',
            SortOrder='Descending'
        )
        
        jobs = response.get('HyperParameterTuningJobSummaries', [])
        
        print(f"📋 Recent Hyperparameter Tuning Jobs (Last {len(jobs)}):")
        print("=" * 80)
        
        for i, job in enumerate(jobs, 1):
            name = job.get('HyperParameterTuningJobName')
            status = job.get('HyperParameterTuningJobStatus')
            creation_time = job.get('CreationTime')
            
            print(f"{i:2}. {name}")
            print(f"    Status: {status}")
            print(f"    Created: {creation_time}")
            print()
        
        return jobs
        
    except Exception as e:
        print(f"❌ Error listing tuning jobs: {str(e)}")
        return []


def main():
    """Main CLI interface."""
    if len(sys.argv) < 2:
        print("🛠️  Hyperparameter Tuning Job Manager")
        print("=" * 40)
        print("Usage:")
        print("  python check_tuning_status.py check <job-name>     # Check job status")
        print("  python check_tuning_status.py stop <job-name>      # Stop running job")
        print("  python check_tuning_status.py list                 # List recent jobs")
        print()
        print("Examples:")
        print("  python check_tuning_status.py check fraud-detection-tuni-250819-1806")
        print("  python check_tuning_status.py list")
        sys.exit(1)
    
    command = sys.argv[1].lower()
    
    if command == "list":
        list_recent_tuning_jobs()
    
    elif command == "check":
        if len(sys.argv) < 3:
            print("❌ Please provide a tuning job name")
            sys.exit(1)
        
        job_name = sys.argv[2]
        check_tuning_job_status(job_name)
    
    elif command == "stop":
        if len(sys.argv) < 3:
            print("❌ Please provide a tuning job name")
            sys.exit(1)
        
        job_name = sys.argv[2]
        response = input(f"⚠️  Are you sure you want to stop '{job_name}'? (y/N): ")
        if response.lower() == 'y':
            stop_tuning_job(job_name)
        else:
            print("🚫 Operation cancelled")
    
    else:
        print(f"❌ Unknown command: {command}")
        print("Available commands: check, stop, list")
        sys.exit(1)


if __name__ == "__main__":
    main()
