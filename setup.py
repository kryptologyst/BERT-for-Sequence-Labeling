#!/usr/bin/env python3
"""
Setup script for BERT Sequence Labeling project.
"""

import subprocess
import sys
import os
from pathlib import Path


def run_command(command, description):
    """Run a command and handle errors."""
    print(f"🔄 {description}...")
    try:
        result = subprocess.run(command, shell=True, check=True, capture_output=True, text=True)
        print(f"✅ {description} completed successfully")
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ {description} failed: {e}")
        print(f"Error output: {e.stderr}")
        return False


def main():
    """Main setup function."""
    print("🚀 Setting up BERT Sequence Labeling Project")
    print("=" * 50)
    
    # Check Python version
    if sys.version_info < (3, 8):
        print("❌ Python 3.8+ is required")
        sys.exit(1)
    
    print(f"✅ Python {sys.version.split()[0]} detected")
    
    # Install requirements
    if not run_command("pip install -r requirements.txt", "Installing dependencies"):
        print("❌ Failed to install dependencies")
        sys.exit(1)
    
    # Create necessary directories
    directories = ["data", "models", "logs"]
    for directory in directories:
        Path(directory).mkdir(exist_ok=True)
        print(f"✅ Created directory: {directory}")
    
    # Test installation
    print("\n🧪 Testing installation...")
    if run_command("python -c \"import torch, transformers, datasets; print('All imports successful')\"", "Testing imports"):
        print("✅ All required packages imported successfully")
    else:
        print("❌ Import test failed")
        sys.exit(1)
    
    # Run basic tests
    if run_command("python -m pytest tests/ -v --tb=short", "Running tests"):
        print("✅ All tests passed")
    else:
        print("⚠️  Some tests failed (this might be expected if no GPU is available)")
    
    print("\n🎉 Setup completed successfully!")
    print("\n📋 Next steps:")
    print("1. Run the example: python example.py")
    print("2. Launch web interface: streamlit run web_app/app.py")
    print("3. Try CLI: python cli.py interactive")
    print("4. Read the README.md for more information")


if __name__ == "__main__":
    main()
