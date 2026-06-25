"""
Upload REM model artifacts to HuggingFace
"""

import os
from huggingface_hub import HfApi, login

def upload_to_huggingface():
    """Upload REM model artifacts to HuggingFace"""
    
    # HuggingFace configuration
    repo_id = "Kashish-jain/Parkinsons-trained-model"
    model_type = "REM"  # Create REM folder
    
    # Files to upload
    files_to_upload = {
        "c:\\Users\\shrey\\Downloads\\REmm\\models\\output\\rem_ensemble.pkl": f"{model_type}/rem_ensemble.pkl",
        "c:\\Users\\shrey\\Downloads\\REmm\\models\\output\\modality_result.json": f"{model_type}/modality_result.json",
        "c:\\Users\\shrey\\Downloads\\REmm\\models\\output\\training_report.txt": f"{model_type}/training_report.txt",
    }
    
    # Initialize API
    api = HfApi()
    
    print("="*60)
    print("HUGGINGFACE MODEL UPLOAD")
    print("="*60)
    print(f"\nRepo ID: {repo_id}")
    print(f"Uploading to folder: {model_type}/")
    print(f"\nFiles to upload:")
    for local_path, remote_path in files_to_upload.items():
        print(f"  - {os.path.basename(local_path)} → {remote_path}")
    
    # Upload each file
    print(f"\nStarting upload...\n")
    
    for local_path, remote_path in files_to_upload.items():
        if not os.path.exists(local_path):
            print(f"❌ File not found: {local_path}")
            continue
        
        try:
            # Get file size
            file_size_mb = os.path.getsize(local_path) / (1024 * 1024)
            
            print(f"Uploading {os.path.basename(local_path)} ({file_size_mb:.2f} MB)...")
            
            # Upload file
            api.upload_file(
                path_or_fileobj=local_path,
                path_in_repo=remote_path,
                repo_id=repo_id,
                repo_type="model"
            )
            
            print(f"✅ Successfully uploaded: {remote_path}\n")
            
        except Exception as e:
            print(f"❌ Error uploading {os.path.basename(local_path)}: {str(e)}\n")
    
    print("="*60)
    print("UPLOAD COMPLETE")
    print("="*60)
    print(f"\nYour model is available at:")
    print(f"https://huggingface.co/{repo_id}")
    print(f"\nREM folder: https://huggingface.co/{repo_id}/tree/main/REM")


if __name__ == "__main__":
    print("\n⚠️  Before running this script:")
    print("1. Visit: https://huggingface.co/settings/tokens")
    print("2. Create a new token with 'write' permissions")
    print("3. The script will prompt you to login\n")
    
    try:
        # This will prompt for HuggingFace token if not already logged in
        upload_to_huggingface()
    except Exception as e:
        print(f"\n❌ Error: {str(e)}")
        print("\nTroubleshooting:")
        print("- Make sure you're logged in to HuggingFace")
        print("- Run: huggingface-cli login")
        print("- Then run this script again")
