#!/usr/bin/env python3
"""
Raspberry Pi Deployment Assistant
=================================

Helps prepare and deploy the agricultural robot system to Raspberry Pi
using WinSCP and Real VNC workflow.
"""

import os
import sys
import json
import shutil
from pathlib import Path


class PiDeploymentAssistant:
    """Assists with Raspberry Pi deployment preparation"""
    
    def __init__(self):
        self.project_root = Path(__file__).parent.parent
        self.deployment_files = [
            'main.py',
            'requirements.txt',
            'core/',
            'models/',
            'web/',
            'config/',
            'scripts/',
            'data/'
        ]
    
    def create_deployment_package(self):
        """Create a deployment-ready package"""
        print("📦 Creating Raspberry Pi deployment package...")
        
        # Create deployment directory
        deploy_dir = self.project_root / "pi_deployment"
        if deploy_dir.exists():
            shutil.rmtree(deploy_dir)
        deploy_dir.mkdir()
        
        # Copy essential files
        for item in self.deployment_files:
            source = self.project_root / item
            dest = deploy_dir / item
            
            if source.is_file():
                shutil.copy2(source, dest)
                print(f"✅ Copied: {item}")
            elif source.is_dir():
                shutil.copytree(source, dest)
                print(f"✅ Copied directory: {item}")
            else:
                print(f"⚠️  Not found: {item}")
        
        # Create Pi-specific requirements
        self.create_pi_requirements(deploy_dir)
        
        # Create deployment scripts
        self.create_pi_setup_script(deploy_dir)
        
        print(f"\n✅ Deployment package ready: {deploy_dir}")
        print("\n📋 Next steps:")
        print("1. Use WinSCP to transfer 'pi_deployment' folder to /home/pi/agrifinal1")
        print("2. Connect via Real VNC")
        print("3. Run: cd /home/pi/agrifinal1 && python3 pi_setup.py")
        
        return deploy_dir
    
    def create_pi_requirements(self, deploy_dir):
        """Create Pi-optimized requirements.txt"""
        pi_requirements = [
            "# Raspberry Pi optimized requirements",
            "tflite-runtime>=2.8.0",  # Lighter than full TensorFlow
            "opencv-python>=4.5.0",
            "numpy>=1.19.0",
            "pillow>=8.0.0",
            "flask>=2.0.0",
            "requests>=2.25.0",
            "RPi.GPIO>=0.7.0",  # Pi-specific
            "picamera>=1.13",   # Pi camera support
            "gdown>=4.0.0",     # For dataset download
            "matplotlib>=3.3.0",
            "scikit-learn>=0.24.0"
        ]
        
        req_file = deploy_dir / "requirements_pi.txt"
        with open(req_file, 'w') as f:
            f.write('\n'.join(pi_requirements))
        
        print("✅ Created Pi-optimized requirements")
    
    def create_pi_setup_script(self, deploy_dir):
        """Create Pi setup script"""
        setup_script = '''#!/usr/bin/env python3
"""
Raspberry Pi Setup Script
========================
Run this script on your Raspberry Pi after transferring files.
"""

import os
import sys
import subprocess
from pathlib import Path

def run_command(cmd, description):
    """Run command with error handling"""
    print(f"🔄 {description}...")
    try:
        result = subprocess.run(cmd, shell=True, check=True, capture_output=True, text=True)
        print(f"✅ {description} completed")
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ {description} failed: {e}")
        return False

def main():
    print("🍓 Raspberry Pi Agricultural Robot Setup")
    print("=" * 50)
    
    # Check if running on Pi
    try:
        with open('/proc/cpuinfo', 'r') as f:
            if 'Raspberry Pi' not in f.read():
                print("⚠️  This doesn't appear to be a Raspberry Pi")
    except:
        pass
    
    # Update system
    print("\\n1. Updating system packages...")
    run_command("sudo apt update && sudo apt upgrade -y", "System update")
    
    # Install system dependencies
    print("\\n2. Installing system dependencies...")
    deps = [
        "python3-pip",
        "python3-opencv", 
        "python3-picamera",
        "python3-rpi.gpio",
        "libatlas-base-dev",
        "libhdf5-dev",
        "libhdf5-serial-dev",
        "libatlas-base-dev",
        "libjasper-dev",
        "libqtgui4",
        "libqt4-test"
    ]
    
    for dep in deps:
        run_command(f"sudo apt install -y {dep}", f"Installing {dep}")
    
    # Install Python packages
    print("\\n3. Installing Python packages...")
    run_command("pip3 install -r requirements_pi.txt", "Python packages installation")
    
    # Enable camera
    print("\\n4. Camera configuration...")
    print("📷 Please enable camera interface:")
    print("   sudo raspi-config")
    print("   → Interface Options → Camera → Enable")
    print("   → Reboot when prompted")
    
    # Create directories
    print("\\n5. Creating directories...")
    directories = ['data/logs', 'data/results', 'data/field_data', 'models/trained_models']
    for directory in directories:
        Path(directory).mkdir(parents=True, exist_ok=True)
        print(f"✅ Created: {directory}")
    
    # Set permissions
    print("\\n6. Setting permissions...")
    run_command("sudo usermod -a -G video,gpio pi", "Adding user to groups")
    
    # Test installation
    print("\\n7. Testing installation...")
    test_commands = [
        ("python3 -c 'import cv2; print(f\\"OpenCV: {cv2.__version__}\\")'", "OpenCV test"),
        ("python3 -c 'import tflite_runtime; print(\\"TFLite Runtime: OK\\")'", "TensorFlow Lite test"),
        ("python3 -c 'import RPi.GPIO; print(\\"GPIO: OK\\")'", "GPIO test")
    ]
    
    for cmd, desc in test_commands:
        run_command(cmd, desc)
    
    print("\\n🎉 Setup complete!")
    print("\\n🚀 To start the system:")
    print("   python3 main.py")
    print("\\n📱 For mobile camera:")
    print("   python3 main.py --camera mobile --ip YOUR_PHONE_IP")
    print("\\n🌐 For web interface:")
    print("   python3 main.py --mode web")
    
    print("\\n📋 Recommended next steps:")
    print("1. Reboot Pi: sudo reboot")
    print("2. Test camera: raspistill -o test.jpg")
    print("3. Run system: python3 main.py")

if __name__ == "__main__":
    main()
'''
        
        setup_file = deploy_dir / "pi_setup.py"
        with open(setup_file, 'w') as f:
            f.write(setup_script)
        setup_file.chmod(0o755)
        
        print("✅ Created Pi setup script")
    
    def create_winscp_instructions(self):
        """Create WinSCP transfer instructions"""
        instructions = """
🔄 WinSCP Transfer Instructions
==============================

1. **Connect to Raspberry Pi**:
   - Host: [Your Pi IP Address]
   - Username: pi
   - Password: [Your Pi Password]
   - Protocol: SFTP
   - Port: 22

2. **Create Directory**:
   - Navigate to /home/pi/
   - Create new folder: agrifinal1

3. **Transfer Files**:
   - From local: pi_deployment/* 
   - To remote: /home/pi/agrifinal1/
   - Transfer all files and folders

4. **Set Permissions** (via VNC terminal):
   chmod +x /home/pi/agrifinal1/pi_setup.py
   chmod +x /home/pi/agrifinal1/main.py

5. **Run Setup**:
   cd /home/pi/agrifinal1
   python3 pi_setup.py
"""
        
        instructions_file = self.project_root / "WINSCP_INSTRUCTIONS.txt"
        with open(instructions_file, 'w') as f:
            f.write(instructions)
        
        print("✅ Created WinSCP instructions")
    
    def create_vnc_workflow(self):
        """Create VNC workflow guide"""
        workflow = """
🖥️ Real VNC Workflow
===================

**After transferring files via WinSCP:**

1. **Connect via VNC**:
   - Open Real VNC Viewer
   - Connect to Pi IP address
   - Login with Pi credentials

2. **Open Terminal** (in VNC):
   - Click terminal icon or Ctrl+Alt+T

3. **Navigate to Project**:
   cd /home/pi/agrifinal1

4. **Run Setup**:
   python3 pi_setup.py

5. **Test System**:
   python3 main.py --mode test

6. **Start Robot**:
   python3 main.py

**Useful VNC Commands:**
- View logs: tail -f data/logs/agricultural_robot.log
- Check camera: raspistill -o test.jpg
- System info: python3 main.py --mode test
- Web interface: python3 main.py --mode web

**Mobile Camera Setup:**
1. Install IP Webcam app on phone
2. Start server, note IP
3. Run: python3 main.py --camera mobile --ip PHONE_IP
"""
        
        workflow_file = self.project_root / "VNC_WORKFLOW.txt"
        with open(workflow_file, 'w') as f:
            f.write(workflow)
        
        print("✅ Created VNC workflow guide")
    
    def run_deployment_prep(self):
        """Run complete deployment preparation"""
        print("🍓 Preparing Raspberry Pi Deployment")
        print("=" * 50)
        
        # Create deployment package
        deploy_dir = self.create_deployment_package()
        
        # Create instruction files
        self.create_winscp_instructions()
        self.create_vnc_workflow()
        
        print(f"\n🎉 Deployment preparation complete!")
        print(f"\n📁 Files ready for transfer:")
        print(f"   Source: {deploy_dir}")
        print(f"   Destination: /home/pi/agrifinal1 (on Pi)")
        
        print(f"\n📋 Instruction files created:")
        print(f"   - WINSCP_INSTRUCTIONS.txt")
        print(f"   - VNC_WORKFLOW.txt")
        print(f"   - RASPBERRY_PI_DEPLOYMENT.md")
        
        return True


if __name__ == "__main__":
    assistant = PiDeploymentAssistant()
    assistant.run_deployment_prep()
