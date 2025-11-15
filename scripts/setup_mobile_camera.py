#!/usr/bin/env python3
"""
Mobile Camera Setup Script
==========================

Quick setup script to help configure mobile camera for fruit disease detection.
Provides step-by-step instructions and automated testing.

Author: AI Assistant
Date: 2025-10-25
"""

import os
import sys
import time
import subprocess
import requests
from pathlib import Path


def print_header(title):
    """Print formatted header"""
    print("\n" + "=" * 60)
    print(f"📱 {title}")
    print("=" * 60)


def print_step(step_num, description):
    """Print formatted step"""
    print(f"\n🔧 Step {step_num}: {description}")
    print("-" * 40)


def check_dependencies():
    """Check if required dependencies are installed"""
    print_step(1, "Checking Dependencies")
    
    required_packages = [
        ('cv2', 'opencv-python'),
        ('numpy', 'numpy'),
        ('PIL', 'Pillow'),
        ('flask', 'flask'),
        ('requests', 'requests')
    ]
    
    missing_packages = []
    
    for package, pip_name in required_packages:
        try:
            __import__(package)
            print(f"✅ {package} - OK")
        except ImportError:
            print(f"❌ {package} - Missing")
            missing_packages.append(pip_name)
    
    if missing_packages:
        print(f"\n📦 Installing missing packages...")
        for package in missing_packages:
            try:
                subprocess.check_call([sys.executable, '-m', 'pip', 'install', package])
                print(f"✅ Installed {package}")
            except subprocess.CalledProcessError:
                print(f"❌ Failed to install {package}")
    
    return len(missing_packages) == 0


def setup_ip_webcam():
    """Guide user through IP Webcam setup"""
    print_step(2, "IP Webcam Setup (Recommended)")
    
    print("📱 IP Webcam App Setup:")
    print("1. Install 'IP Webcam' app from Google Play Store")
    print("2. Open the app on your Android phone")
    print("3. Scroll down and tap 'Start server'")
    print("4. Note the IP address displayed (e.g., http://192.168.1.100:8080)")
    print("5. Ensure your phone and computer are on the same WiFi network")
    
    print("\n🔍 Testing IP Webcam Connection:")
    while True:
        ip_address = input("Enter your phone's IP address (e.g., 192.168.1.100): ").strip()
        if not ip_address:
            continue
        
        port = input("Enter port (default 8080): ").strip() or "8080"
        
        try:
            test_url = f"http://{ip_address}:{port}/"
            print(f"🔄 Testing connection to {test_url}...")
            
            response = requests.get(test_url, timeout=5)
            if response.status_code == 200:
                print("✅ IP Webcam connection successful!")
                
                # Test video stream
                video_url = f"http://{ip_address}:{port}/video"
                print(f"🎥 Video stream URL: {video_url}")
                
                return ip_address, port
            else:
                print(f"❌ Connection failed (status: {response.status_code})")
        
        except Exception as e:
            print(f"❌ Connection failed: {str(e)}")
            print("\n💡 Troubleshooting:")
            print("- Check if IP Webcam server is running on your phone")
            print("- Verify IP address is correct")
            print("- Ensure both devices are on same WiFi network")
            print("- Try accessing the URL in your web browser first")
        
        retry = input("\nTry again? (y/n): ").strip().lower()
        if retry != 'y':
            break
    
    return None, None


def setup_droidcam():
    """Guide user through DroidCam setup"""
    print_step(3, "DroidCam Setup (Alternative)")
    
    print("📱 DroidCam Setup:")
    print("1. Install 'DroidCam' app from Google Play Store or App Store")
    print("2. Install DroidCam client on your computer from dev47apps.com")
    print("3. Open DroidCam app on your phone")
    print("4. Note the WiFi IP and Port (e.g., 192.168.1.100:4747)")
    print("5. Test connection using DroidCam client first")
    
    ip_address = input("Enter DroidCam IP address: ").strip()
    port = input("Enter DroidCam port (default 4747): ").strip() or "4747"
    
    return ip_address, port


def setup_web_interface():
    """Setup web interface for mobile image upload"""
    print_step(4, "Web Interface Setup")
    
    print("🌐 Mobile Web Interface:")
    print("This creates a web page that you can access from your mobile browser")
    print("to upload images for analysis.")
    
    # Check if model exists
    model_files = list(Path('.').glob('*.tflite'))
    if not model_files:
        print("❌ No TensorFlow Lite model found in current directory")
        print("Please ensure you have a .tflite model file")
        return False
    
    model_path = model_files[0]
    print(f"📊 Using model: {model_path}")
    
    # Get computer's IP address
    try:
        import socket
        hostname = socket.gethostname()
        local_ip = socket.gethostbyname(hostname)
        print(f"💻 Your computer's IP: {local_ip}")
    except:
        local_ip = "YOUR_COMPUTER_IP"
    
    print(f"\n🚀 To start web interface, run:")
    print(f"python mobile_web_interface.py {model_path}")
    print(f"\n📱 Then access from mobile browser:")
    print(f"http://{local_ip}:5000")
    
    return True


def create_usage_examples():
    """Create usage example scripts"""
    print_step(5, "Creating Usage Examples")
    
    # IP Webcam example
    ip_webcam_example = '''#!/usr/bin/env python3
"""
IP Webcam Usage Example
Run this after setting up IP Webcam on your phone
"""

import sys
from mobile_camera_inference import MobileCameraInference

# Configuration
MODEL_PATH = "fruit_disease_model.tflite"  # Update with your model path
PHONE_IP = "192.168.1.100"  # Update with your phone's IP
PORT = 8080

def main():
    try:
        # Initialize inference
        inference = MobileCameraInference(MODEL_PATH)
        
        # Run IP Webcam inference
        print("🚀 Starting IP Webcam inference...")
        inference.run_ip_webcam_inference(
            ip_address=PHONE_IP,
            port=PORT,
            display_window=True,
            save_results=True
        )
    
    except Exception as e:
        print(f"❌ Error: {e}")

if __name__ == "__main__":
    main()
'''
    
    with open("example_ip_webcam.py", 'w') as f:
        f.write(ip_webcam_example)
    
    # Web interface example
    web_example = '''#!/usr/bin/env python3
"""
Web Interface Usage Example
Run this to start the mobile web interface
"""

from mobile_web_interface import run_web_interface

# Configuration
MODEL_PATH = "fruit_disease_model.tflite"  # Update with your model path

def main():
    print("🌐 Starting mobile web interface...")
    print("📱 Access from mobile browser at: http://YOUR_COMPUTER_IP:5000")
    
    run_web_interface(MODEL_PATH, host='0.0.0.0', port=5000)

if __name__ == "__main__":
    main()
'''
    
    with open("example_web_interface.py", 'w') as f:
        f.write(web_example)
    
    print("✅ Created example_ip_webcam.py")
    print("✅ Created example_web_interface.py")


def main():
    """Main setup function"""
    print_header("Mobile Camera Setup for Fruit Disease Detection")
    
    print("🎯 This script will help you set up mobile camera integration")
    print("Choose your preferred method:")
    print("1. IP Webcam (Android) - Real-time video stream")
    print("2. DroidCam (Android/iOS) - Wireless camera")
    print("3. Web Interface - Upload images via browser")
    print("4. Complete setup guide")
    
    choice = input("\nEnter your choice (1-4): ").strip()
    
    if choice == '1':
        if check_dependencies():
            ip, port = setup_ip_webcam()
            if ip and port:
                print(f"\n🚀 Ready to use IP Webcam!")
                print(f"Run: python mobile_camera_inference.py --model YOUR_MODEL.tflite --mode ip-webcam --ip {ip} --port {port}")
    
    elif choice == '2':
        if check_dependencies():
            ip, port = setup_droidcam()
            if ip and port:
                print(f"\n🚀 Ready to use DroidCam!")
                print(f"Run: python mobile_camera_inference.py --model YOUR_MODEL.tflite --mode droidcam --ip {ip} --port {port}")
    
    elif choice == '3':
        if check_dependencies():
            setup_web_interface()
    
    elif choice == '4':
        check_dependencies()
        setup_ip_webcam()
        setup_droidcam()
        setup_web_interface()
        create_usage_examples()
    
    else:
        print("❌ Invalid choice")
    
    print("\n" + "=" * 60)
    print("🎉 Setup complete!")
    print("📚 Check the created example files for usage instructions")
    print("💡 For help: python mobile_camera_inference.py --mode help-ip")
    print("=" * 60)


if __name__ == "__main__":
    main()
