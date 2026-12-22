# Coral TPU Model Manager
# Manage and download models for the Coral TPU
import argparse
import pathlib
import sys
import requests
from coral import model_files

def list_available_models():
    """List all available models"""
    print("Available Vision Models:")
    print("-" * 50)
    for name, info in model_files.VISION.items():
        print(f"  {name}: {info.get('description', 'No description')}")
    
    print("\nAvailable LLM Models:")
    print("-" * 50)
    for name, info in model_files.LLM.items():
        print(f"  {name}: {info.get('description', 'No description')}")

def download_model(model_name, output_dir=None):
    """Download a specific model"""
    if model_name not in model_files.VISION and model_name not in model_files.LLM:
        sys.exit(f"Model '{model_name}' not found. Use --list to see available models.")
    
    if output_dir:
        output_path = pathlib.Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
    else:
        output_path = model_files.models_dir()
    
    print(f"Downloading {model_name}...")
    
    # This would use the actual download logic from model_files
    # For now, we'll just show the path where it would be downloaded
    model_path = output_path / model_name
    print(f"Model will be saved to: {model_path}")
    print("Note: Actual download implementation needed")

def main():
    ap = argparse.ArgumentParser(description="Coral TPU Model Manager")
    subparsers = ap.add_subparsers(dest='command', help='Command to execute')
    
    # List command
    list_parser = subparsers.add_parser('list', help='List available models')
    
    # Download command
    download_parser = subparsers.add_parser('download', help='Download a model')
    download_parser.add_argument('model', help='Model name to download')
    download_parser.add_argument('--output-dir', help='Output directory for the model')
    
    args = ap.parse_args()
    
    if args.command == 'list':
        list_available_models()
    elif args.command == 'download':
        download_model(args.model, args.output_dir)
    else:
        ap.print_help()

if __name__ == "__main__":
    main()
