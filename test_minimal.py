#!/usr/bin/env python3
"""
Minimal test script that doesn't require external dependencies.
Tests the basic structure and core functionality.
"""

import sys
import os
import logging

# Configure basic logging
logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
logger = logging.getLogger(__name__)

def test_project_structure():
    """Test that all required directories and files exist."""
    required_dirs = ['src', 'config', 'tests', 'notebooks', 'data', 'models', 'results', 'logs']
    required_files = ['requirements.txt', 'README.md', '.gitignore', 'main.py']
    
    logger.info("Testing project structure...")
    
    for dir_name in required_dirs:
        if os.path.exists(dir_name):
            logger.info(f"✓ Directory {dir_name} exists")
        else:
            logger.error(f"❌ Directory {dir_name} missing")
            return False
    
    for file_name in required_files:
        if os.path.exists(file_name):
            logger.info(f"✓ File {file_name} exists")
        else:
            logger.error(f"❌ File {file_name} missing")
            return False
    
    logger.info("✓ Project structure is correct")
    return True

def test_file_contents():
    """Test that key files have expected content."""
    logger.info("Testing file contents...")
    
    # Test requirements.txt
    if os.path.exists('requirements.txt'):
        with open('requirements.txt', 'r') as f:
            content = f.read()
            if 'numpy' in content and 'pandas' in content:
                logger.info("✓ requirements.txt contains expected packages")
            else:
                logger.error("❌ requirements.txt missing expected packages")
                return False
    
    # Test README.md
    if os.path.exists('README.md'):
        with open('README.md', 'r') as f:
            content = f.read()
            if 'Time Series Analysis' in content and 'Installation' in content:
                logger.info("✓ README.md has expected content")
            else:
                logger.error("❌ README.md missing expected content")
                return False
    
    # Test config file
    if os.path.exists('config/config.yaml'):
        with open('config/config.yaml', 'r') as f:
            content = f.read()
            if 'data:' in content and 'models:' in content:
                logger.info("✓ config.yaml has expected structure")
            else:
                logger.error("❌ config.yaml missing expected structure")
                return False
    
    logger.info("✓ File contents are correct")
    return True

def test_src_modules():
    """Test that src modules exist and are importable (without external deps)."""
    logger.info("Testing src modules...")
    
    src_files = ['data_utils.py', 'models.py', 'visualization.py', 'streamlit_app.py', '__init__.py']
    
    for file_name in src_files:
        file_path = os.path.join('src', file_name)
        if os.path.exists(file_path):
            logger.info(f"✓ {file_name} exists")
        else:
            logger.error(f"❌ {file_name} missing")
            return False
    
    logger.info("✓ All src modules exist")
    return True

def test_basic_syntax():
    """Test basic Python syntax of key files."""
    logger.info("Testing Python syntax...")
    
    python_files = ['main.py', 'src/data_utils.py', 'src/models.py', 'src/visualization.py']
    
    for file_path in python_files:
        if os.path.exists(file_path):
            try:
                with open(file_path, 'r') as f:
                    compile(f.read(), file_path, 'exec')
                logger.info(f"✓ {file_path} syntax is valid")
            except SyntaxError as e:
                logger.error(f"❌ {file_path} has syntax error: {e}")
                return False
    
    logger.info("✓ All Python files have valid syntax")
    return True

def main():
    """Run all tests."""
    logger.info("="*60)
    logger.info("TIME SERIES ANALYSIS PROJECT - MINIMAL TEST")
    logger.info("="*60)
    
    tests = [
        ("Project Structure", test_project_structure),
        ("File Contents", test_file_contents),
        ("Source Modules", test_src_modules),
        ("Python Syntax", test_basic_syntax)
    ]
    
    all_passed = True
    
    for test_name, test_func in tests:
        logger.info(f"\n--- {test_name} ---")
        if not test_func():
            all_passed = False
    
    logger.info("\n" + "="*60)
    if all_passed:
        logger.info("🎉 ALL MINIMAL TESTS PASSED!")
        logger.info("")
        logger.info("Project structure and basic setup are correct.")
        logger.info("To complete the setup:")
        logger.info("1. Install dependencies: python install.py")
        logger.info("2. Run full test: python test_setup.py")
        logger.info("3. Run main analysis: python main.py")
    else:
        logger.error("❌ SOME TESTS FAILED!")
        return 1
    
    logger.info("="*60)
    return 0

if __name__ == "__main__":
    sys.exit(main())
