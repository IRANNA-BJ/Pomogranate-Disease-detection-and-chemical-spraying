#!/bin/bash
# 🚀 Agricultural Robot - One-Click Install and Run
# Run this script on Raspberry Pi after transferring files

echo "🚀 AGRICULTURAL ROBOT - AUTOMATIC SETUP"
echo "========================================"

# Check if running on Pi
echo "🔍 Checking system..."
if [[ -f /proc/cpuinfo ]] && grep -q "Raspberry Pi" /proc/cpuinfo; then
    echo "✅ Raspberry Pi detected"
else
    echo "⚠️  This script is designed for Raspberry Pi"
fi

# Update system
echo "📦 Updating system packages..."
sudo apt update

# Install system dependencies
echo "🔧 Installing system dependencies..."
sudo apt install -y python3-pip python3-opencv python3-picamera python3-rpi.gpio

# Install Python packages
echo "🐍 Installing Python packages..."
pip3 install -r requirements.txt
pip3 install tflite-runtime

# Set permissions
echo "🔐 Setting permissions..."
chmod +x *.py
chmod +x scripts/*.py

# Create directories
echo "📁 Creating directories..."
mkdir -p data/logs data/results data/field_data

# Test IP Webcam
echo "📱 Testing IP Webcam connection..."
python3 test_ip_webcam.py

echo ""
echo "🎉 SETUP COMPLETE!"
echo "=================="
echo ""
echo "🚀 To start your agricultural robot:"
echo "   python3 main.py"
echo ""
echo "🌐 For web interface:"
echo "   python3 main.py --mode web"
echo ""
echo "🧪 For testing:"
echo "   python3 main.py --mode test"
echo ""
echo "📱 Your IP Webcam: http://10.134.9.44:8080"
echo ""
echo "🎯 Ready to detect fruit diseases!"
