#!/usr/bin/env python3
"""Test script to verify S3 paths are correctly constructed without double slashes."""

from config.config import get_config

def test_s3_paths():
    """Test that S3 paths don't have double slashes."""
    config = get_config()
    
    # Test the constructions that were causing issues
    clarify_input = f"{config['s3_paths']['processed_data']}/train/train.csv"
    clarify_output = config['s3_paths']['clarify_output']
    batch_input = f"{config['s3_paths']['batch_inference']}/input/batch_input.csv"
    models_output = f"{config['s3_paths']['models']}/output"
    
    print('Fixed path constructions:')
    print(f'Clarify input: {clarify_input}')
    print(f'Clarify output: {clarify_output}')
    print(f'Batch input: {batch_input}')
    print(f'Models output: {models_output}')
    
    # Verify no double slashes (excluding the s3:// protocol)
    paths_to_check = [clarify_input, clarify_output, batch_input, models_output]
    all_good = True
    
    for path in paths_to_check:
        # Remove s3:// prefix for checking double slashes
        path_without_protocol = path.replace('s3://', '', 1)
        if '//' in path_without_protocol:
            print(f'ERROR: Double slash found in {path}')
            all_good = False
        else:
            print(f'OK: {path}')
    
    if all_good:
        print('\n✅ All paths are correctly formatted without double slashes!')
    else:
        print('\n❌ Found double slashes in some paths!')
    
    return all_good

if __name__ == "__main__":
    test_s3_paths()
