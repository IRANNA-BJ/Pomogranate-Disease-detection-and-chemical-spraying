# AI-Based Agriculture Robot  
Real-Time Plant Disease Detection + Automatic Spraying (Raspberry Pi + TensorFlow Lite)

This project is an autonomous agriculture robot that detects fruit/plant diseases in real-time using a TensorFlow Lite model and automatically sprays chemicals using a relay + pump system. The robot moves through farmland, identifies diseased areas, and applies targeted treatment to reduce chemical waste and improve accuracy.

## Features
- Real-time disease detection (MobileNetV2 + TFLite)
- Autonomous robot movement using Raspberry Pi
- Automatic spraying when disease is detected
- Mobile IP camera integration for image feed
- Efficient AI model (~45ms inference)
- Web interface for monitoring/control
- Obstacle detection using ultrasonic sensor

## Hardware Used
- Raspberry Pi 4
- L298N Motor Driver
- 4 × DC Motors
- HC-SR04 Ultrasonic Sensor
- SG90 Servo Motor
- Relay Module
- 12V Water Pump
- 18650 Battery Pack
- Mobile Phone for IP Camera

## Project Structure
AgriRobot/
│── code/  
│── model/  
│── docs/  
│── photos/  
│── screenshots/  
│── README.md  
│── .gitignore  

## AI Model Information
- Base Model: MobileNetV2 (Transfer Learning)
- Accuracy: 93.7%
- Classes: Healthy, Diseased
- Model Size: 2.6 MB (TFLite)
- Inference Speed: ~45ms on Raspberry Pi

## How to Run
### Install dependencies:
pip install -r requirements.txt

### Connect mobile IP camera:
Use IP Webcam app → http://<ip>:8080/video

### Run robot:
python main.py --mode robot

### Test hardware:
python test_hardware.py

## Results
- 91.3% real-world accuracy  
- 58% reduction in chemical usage  
- 4+ hours continuous runtime  
- Stable autonomous navigation  

## Prototype & Outputs
- Prototype images → /photos  
- Detection screenshots → /screenshots  

## Full Report
Complete report → /docs/report.md

## Future Scope
- GPS-based navigation  
- Solar charging  
- Multi-disease detection  
- Cloud dashboard  
- Spray intensity control  

## Author
Iranna Babu Jangannavar 
B.E. Engineering 

