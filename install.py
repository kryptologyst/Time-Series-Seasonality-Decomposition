#!/usr/bin/env python3
"""
Installation script for the time series analysis project.
"""

import subprocess
import sys
import os

def install_requirements():
    """Install required packages."""
    print("Installing required packages...")
    try:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"])
        print("✓ All packages installed successfully!")
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ Error installing packages: {e}")
        return False

def main():
    """Main installation function."""
    print("="*50)
    print("TIME SERIES ANALYSIS PROJECT - INSTALLATION")
    print("="*50)
    
    if install_requirements():
        print("\n🎉 Installation completed successfully!")
        print("\nNext steps:")
        print("1. Run main analysis: python main.py")
        print("2. Launch Streamlit app: streamlit run src/streamlit_app.py")
        print("3. Run tests: python tests/test_components.py")
    else:
        print("\n❌ Installation failed. Please check the error messages above.")
        return 1
    
    return 0

if __name__ == "__main__":
    sys.exit(main())
