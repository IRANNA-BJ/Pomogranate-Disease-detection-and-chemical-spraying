#!/usr/bin/env python3
"""
System Setup Script for Agricultural Robot
=========================================

Complete system setup and verification script.
"""

import os
import sys
import subprocess
import importlib
from pathlib import Path


class SystemSetup:
    """Complete system setup and verification"""
    
    def __init__(self):
        self.project_root = Path(__file__).parent.parent
        self.required_packages = [
            'opencv-python',
            'numpy',
            'pillow',
            'flask',
            'requests',
            'tensorflow',  # or tflite-runtime for Raspberry Pi
        ]
    
    def check_python_version(self):
        """Check Python version compatibility"""
        print("🐍 Checking Python version...")
        version = sys.version_info
        if version.major == 3 and version.minor >= 7:
            print(f"✅ Python {version.major}.{version.minor}.{version.micro} - Compatible")
            return True
        else:
            print(f"❌ Python {version.major}.{version.minor}.{version.micro} - Requires Python 3.7+")
            return False
    
    def install_requirements(self):
        """Install required packages"""
        print("📦 Installing required packages...")
        
        for package in self.required_packages:
            try:
                print(f"Installing {package}...")
                subprocess.check_call([sys.executable, '-m', 'pip', 'install', package])
                print(f"✅ {package} installed")
            except subprocess.CalledProcessError:
                print(f"⚠️  Failed to install {package}")
    
    def verify_installation(self):
        """Verify all components are working"""
        print("🔍 Verifying installation...")
        
        # Test imports
        test_imports = [
            ('cv2', 'OpenCV'),
            ('numpy', 'NumPy'),
            ('PIL', 'Pillow'),
            ('flask', 'Flask'),
            ('requests', 'Requests')
        ]
        
        for module, name in test_imports:
            try:
                importlib.import_module(module)
                print(f"✅ {name} - OK")
            except ImportError:
                print(f"❌ {name} - Failed")
    
    def create_directories(self):
        """Create necessary directories"""
        print("📁 Creating project directories...")
        
        directories = [
            'data/logs',
            'data/results', 
            'data/field_data',
            'models/trained_models',
            'config'
        ]
        
        for directory in directories:
            dir_path = self.project_root / directory
            dir_path.mkdir(parents=True, exist_ok=True)
            print(f"✅ Created: {directory}")
    
    def run_complete_setup(self):
        """Run complete system setup"""
        print("🚀 Starting Agricultural Robot System Setup")
        print("=" * 50)
        
        if not self.check_python_version():
            return False
        
        self.install_requirements()
        self.verify_installation()
        self.create_directories()
        
        print("\n✅ System setup complete!")
        print("🎯 Next steps:")
        print("1. Train model: python models/fruit_disease_classifier.py")
        print("2. Run system: python main.py")
        
        return True


if __name__ == "__main__":
    setup = SystemSetup()
    setup.run_complete_setup()
