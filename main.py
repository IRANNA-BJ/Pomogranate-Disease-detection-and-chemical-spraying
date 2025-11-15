#!/usr/bin/env python3
"""
🤖 Agricultural Robot - Intelligent Obstacle Avoidance System
============================================================

Complete agricultural robot system with AI disease detection and intelligent obstacle avoidance.
Features ultrasonic sensor mounted on servo motor for smart navigation.

Features:
- AI-based fruit disease detection using TensorFlow Lite
- Intelligent obstacle avoidance with ultrasonic sensor + servo motor
- Automatic spraying system with relay control
- L298N motor driver control for 4 DC motors
- Real-time logging and monitoring
- Production-ready modular code structure

Hardware Setup:
- Raspberry Pi 4 Model B
- L298N Motor Driver: GPIO 17, 27, 22, 23
- Relay (Pump): GPIO 24
- Ultrasonic TRIG: GPIO 5, ECHO: GPIO 6 (with voltage divider)
- Servo Motor: GPIO 12
- Common 5V and GND for all components

Author: Agricultural Robot Team
Date: 2025-11-06
Version: 3.0 - Intelligent Obstacle Avoidance
"""

import os
import sys
import time
import cv2
import numpy as np
import logging
import argparse
import threading
import queue
from datetime import datetime
from pathlib import Path
from typing import Dict, Any, Optional

# GPIO imports with fallback for development
try:
    import RPi.GPIO as GPIO
    from gpiozero import Servo
    GPIO_AVAILABLE = True
    SERVO_AVAILABLE = True
    print("✅ Hardware control libraries loaded successfully")
except ImportError as e:
    GPIO_AVAILABLE = False
    SERVO_AVAILABLE = False
    print(f"⚠️  Hardware libraries not available: {e}")
    print("🔧 Running in simulation mode")

# Add project root to Python path
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

# Import core modules
try:
    from core.optimized_camera_manager import OptimizedCameraManager as CameraManager
    from core.inference_engine import InferenceEngine
    from core.config_manager import ConfigManager
except ImportError as e:
    print(f"❌ Import error: {e}")
    print("🔧 Please ensure all core modules are available")
    sys.exit(1)


def setup_logging(log_level: str = "INFO"):
    """Setup logging configuration"""
    log_dir = Path("data/logs")
    log_dir.mkdir(parents=True, exist_ok=True)
    
    logging.basicConfig(
        level=getattr(logging, log_level.upper()),
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_dir / "agricultural_robot.log"),
            logging.StreamHandler()
        ]
    )
    
    return logging.getLogger(__name__)


def print_banner():
    """Print application banner"""
    banner = """
🤖 =============================================== 🤖
   AGRICULTURAL ROBOT SYSTEM v3.0
   Intelligent Obstacle Avoidance & Disease Detection
🤖 =============================================== 🤖

Features:
✅ AI Disease Detection (TensorFlow Lite)
✅ Intelligent Obstacle Avoidance (Ultrasonic + Servo)
✅ Automatic Spraying System
✅ L298N Motor Control (4 DC Motors)
✅ Real-time Navigation & Monitoring
✅ Production-Ready Modular Code

Hardware:
🔧 Raspberry Pi 4 Model B
🔧 L298N Motor Driver + 4 DC Motors
🔧 HC-SR04 Ultrasonic Sensor + SG90 Servo
🔧 Relay + Motor Pump for Spraying
🔧 AI Camera for Disease Detection

"""
    print(banner)


class IntelligentAgriculturalRobot:
    """
    Intelligent Agricultural Robot with Obstacle Avoidance and Disease Detection
    
    This class integrates all robot functionalities:
    - AI-powered disease detection using TensorFlow Lite
    - Intelligent obstacle avoidance with ultrasonic sensor and servo
    - Automatic spraying system with relay control
    - L298N motor driver for 4 DC motors
    - Real-time monitoring and logging
    """
    
    def __init__(self, config_path: str = "config/robot_config.json", field_mode: bool = False, 
                 camera_type: str = "auto", mobile_ip: str = None, mobile_port: int = 8080):
        """
        Initialize the Intelligent Agricultural Robot
        
        Args:
            config_path: Path to configuration file
            field_mode: Enable field deployment mode (hardware control)
            camera_type: Type of camera ('auto', 'mobile', 'module', 'usb')
            mobile_ip: IP address for mobile camera
            mobile_port: Port for mobile camera
        """
        self.logger = logging.getLogger(__name__)
        self.field_mode = field_mode
        self.running = False
        
        # Store camera configuration
        self.camera_type = camera_type
        self.mobile_ip = mobile_ip
        self.mobile_port = mobile_port
        
        # Load configuration
        self.config_manager = ConfigManager(config_path)
        
        # Hardware initialization flags
        self.gpio_initialized = False
        self.servo = None
        
        # Robot state variables
        self.vehicle_moving = False
        self.obstacle_detected = False
        self.is_spraying = False
        self.detection_active = True
        
        # Obstacle avoidance parameters
        self.obstacle_threshold = 20.0  # 20cm threshold
        self.scan_left_angle = 120      # Left scan angle
        self.scan_right_angle = 60      # Right scan angle
        self.center_angle = 90          # Center position
        self.last_distance_check = 0
        self.distance_check_interval = 0.5  # Check every 0.5 seconds
        
        # GPIO pin assignments
        self.setup_gpio_pins()
        
        # Initialize hardware components
        if self.field_mode and GPIO_AVAILABLE:
            self.initialize_hardware()
        else:
            self.logger.warning("⚠️  Running in simulation mode - hardware control disabled")
        
        # Initialize AI components
        self.initialize_ai_system()
        
        # Statistics tracking
        self.stats = {
            'session_start': time.time(),
            'obstacles_detected': 0,
            'left_turns': 0,
            'right_turns': 0,
            'diseases_detected': 0,
            'spray_actions': 0,
            'distance_measurements': 0
        }
        
        # ==========================================
        # PERFORMANCE OPTIMIZATION - THREADING SYSTEM
        # ==========================================
        
        # AI Detection Threading Components
        self.ai_detection_thread = None
        self.ai_thread_running = False
        self.frame_queue = queue.Queue(maxsize=2)  # Small queue to prevent memory buildup
        self.result_queue = queue.Queue(maxsize=5)  # Results from AI detection
        self.detection_lock = threading.Lock()
        
        # Performance optimization settings
        self.last_spray_time = 0
        self.spray_cooldown = 4.0  # 4 second cooldown between sprays
        self.detection_cooldown = 1.5  # 1.5 second cooldown between detections
        self.last_detection_time = 0
        self.current_detection_result = None
        self.frame_skip_counter = 0
        self.frame_skip_rate = 2  # Process every 2nd frame for AI detection
        
        # Camera buffer management
        self.camera_reset_threshold = 10  # Reset camera if no frames for 10 seconds
        self.last_frame_time = time.time()
        
        self.logger.info("🤖 Intelligent Agricultural Robot initialized successfully")
        self.logger.info("⚡ Performance optimizations enabled: Multi-threaded AI detection")
    
    def setup_gpio_pins(self):
        """Setup GPIO pin assignments from configuration"""
        gpio_config = self.config_manager.get_gpio_config()
        
        # Motor control pins (L298N)
        self.motor_pins = gpio_config.get('motor_pins', {
            'IN1': 17, 'IN2': 27, 'IN3': 22, 'IN4': 23
        })
        
        # Relay pin for pump
        self.relay_pin = gpio_config.get('relay_pin', 24)
        
        # Ultrasonic sensor pins
        ultrasonic_pins = gpio_config.get('ultrasonic_pins', {})
        self.trig_pin = ultrasonic_pins.get('trig', 5)
        self.echo_pin = ultrasonic_pins.get('echo', 6)
        
        # Servo motor pin
        self.servo_pin = gpio_config.get('servo_pin', 12)
        
        self.logger.info(f"📍 GPIO pins configured:")
        self.logger.info(f"   Motors: IN1={self.motor_pins['IN1']}, IN2={self.motor_pins['IN2']}, IN3={self.motor_pins['IN3']}, IN4={self.motor_pins['IN4']}")
        self.logger.info(f"   Relay: GPIO {self.relay_pin}")
        self.logger.info(f"   Ultrasonic: TRIG={self.trig_pin}, ECHO={self.echo_pin}")
        self.logger.info(f"   Servo: GPIO {self.servo_pin}")
    
    def initialize_hardware(self):
        """Initialize all hardware components"""
        try:
            self.logger.info("🔧 Initializing hardware components...")
            
            # Setup GPIO mode
            GPIO.setmode(GPIO.BCM)
            GPIO.setwarnings(False)
            
            # Initialize motor control pins
            for pin_name, pin_number in self.motor_pins.items():
                GPIO.setup(pin_number, GPIO.OUT)
                GPIO.output(pin_number, GPIO.LOW)
            
            # Initialize relay pin
            GPIO.setup(self.relay_pin, GPIO.OUT)
            GPIO.output(self.relay_pin, GPIO.LOW)
            
            # Initialize ultrasonic sensor pins
            GPIO.setup(self.trig_pin, GPIO.OUT)
            GPIO.setup(self.echo_pin, GPIO.IN)
            GPIO.output(self.trig_pin, GPIO.LOW)
            
            # Initialize servo motor
            if SERVO_AVAILABLE:
                self.servo = Servo(self.servo_pin)
                self.set_servo_angle(self.center_angle)  # Center position
                self.logger.info(f"✅ Servo motor initialized at center position ({self.center_angle}°)")
            
            self.gpio_initialized = True
            self.logger.info("✅ Hardware initialization complete")
            
        except Exception as e:
            self.logger.error(f"❌ Hardware initialization failed: {e}")
            self.gpio_initialized = False
    
    def initialize_ai_system(self):
        """Initialize AI disease detection system"""
        try:
            self.logger.info("🧠 Initializing AI disease detection system...")
            
            # Initialize camera manager with mobile camera support
            camera_config = self.config_manager.get_camera_config()
            
            # Override camera configuration if mobile camera is specified
            if self.camera_type == 'mobile' or self.mobile_ip:
                camera_config.update({
                    'camera_type': 'mobile',
                    'mobile_ip': self.mobile_ip,
                    'mobile_port': self.mobile_port
                })
                self.logger.info(f"📱 Configuring mobile camera: {self.mobile_ip}:{self.mobile_port}")
            elif self.camera_type != 'auto':
                camera_config['camera_type'] = self.camera_type
                self.logger.info(f"📷 Configuring camera type: {self.camera_type}")
            
            self.camera_manager = CameraManager(camera_config)
            
            # Find and load AI model
            model_path = self.config_manager.find_model_file()
            if not model_path:
                raise FileNotFoundError("No TensorFlow Lite model found")
            
            # Initialize inference engine
            detection_config = self.config_manager.get_detection_config()
            self.inference_engine = InferenceEngine(
                model_path,
                confidence_threshold=detection_config.get('confidence_threshold', 0.7)
            )
            
            self.logger.info("✅ AI system initialized successfully")
            
        except Exception as e:
            self.logger.error(f"❌ AI system initialization failed: {e}")
            raise
    
    # ==========================================
    # MOTOR CONTROL METHODS
    # ==========================================
    
    def move_forward(self):
        """Start vehicle moving forward"""
        if not self.gpio_initialized:
            self.logger.info("🚜 Moving forward... (SIMULATION)")
            self.vehicle_moving = True
            return
        
        try:
            # L298N Forward movement: IN1=HIGH, IN2=LOW, IN3=HIGH, IN4=LOW
            GPIO.output(self.motor_pins['IN1'], GPIO.HIGH)
            GPIO.output(self.motor_pins['IN2'], GPIO.LOW)
            GPIO.output(self.motor_pins['IN3'], GPIO.HIGH)
            GPIO.output(self.motor_pins['IN4'], GPIO.LOW)
            
            self.vehicle_moving = True
            self.logger.info("🚜 Moving forward...")
            
        except Exception as e:
            self.logger.error(f"❌ Error moving forward: {e}")
    
    def move_backward(self):
        """Move vehicle backward"""
        if not self.gpio_initialized:
            self.logger.info("⬇️ Moving backward... (SIMULATION)")
            return
        
        try:
            # L298N Backward movement: IN1=LOW, IN2=HIGH, IN3=LOW, IN4=HIGH
            GPIO.output(self.motor_pins['IN1'], GPIO.LOW)
            GPIO.output(self.motor_pins['IN2'], GPIO.HIGH)
            GPIO.output(self.motor_pins['IN3'], GPIO.LOW)
            GPIO.output(self.motor_pins['IN4'], GPIO.HIGH)
            
            self.logger.info("⬇️ Moving backward...")
            
        except Exception as e:
            self.logger.error(f"❌ Error moving backward: {e}")
    
    def turn_left(self):
        """Turn vehicle left"""
        if not self.gpio_initialized:
            self.logger.info("⬅️ Turning left... (SIMULATION)")
            return
        
        try:
            # Left turn: Left motor backward, Right motor forward
            GPIO.output(self.motor_pins['IN1'], GPIO.LOW)
            GPIO.output(self.motor_pins['IN2'], GPIO.HIGH)
            GPIO.output(self.motor_pins['IN3'], GPIO.HIGH)
            GPIO.output(self.motor_pins['IN4'], GPIO.LOW)
            
            self.stats['left_turns'] += 1
            self.logger.info("⬅️ Turning left...")
            
        except Exception as e:
            self.logger.error(f"❌ Error turning left: {e}")
    
    def turn_right(self):
        """Turn vehicle right"""
        if not self.gpio_initialized:
            self.logger.info("➡️ Turning right... (SIMULATION)")
            return
        
        try:
            # Right turn: Left motor forward, Right motor backward
            GPIO.output(self.motor_pins['IN1'], GPIO.HIGH)
            GPIO.output(self.motor_pins['IN2'], GPIO.LOW)
            GPIO.output(self.motor_pins['IN3'], GPIO.LOW)
            GPIO.output(self.motor_pins['IN4'], GPIO.HIGH)
            
            self.stats['right_turns'] += 1
            self.logger.info("➡️ Turning right...")
            
        except Exception as e:
            self.logger.error(f"❌ Error turning right: {e}")
    
    def stop_vehicle(self):
        """Stop vehicle movement"""
        if not self.gpio_initialized:
            self.logger.info("⏸️ Stopping vehicle... (SIMULATION)")
            self.vehicle_moving = False
            return
        
        try:
            # Stop all motors by setting all pins LOW
            GPIO.output(self.motor_pins['IN1'], GPIO.LOW)
            GPIO.output(self.motor_pins['IN2'], GPIO.LOW)
            GPIO.output(self.motor_pins['IN3'], GPIO.LOW)
            GPIO.output(self.motor_pins['IN4'], GPIO.LOW)
            
            self.vehicle_moving = False
            self.logger.info("⏸️ Vehicle stopped")
            
        except Exception as e:
            self.logger.error(f"❌ Error stopping vehicle: {e}")
    
    # ==========================================
    # ULTRASONIC SENSOR METHODS
    # ==========================================
    
    def get_distance(self):
        """
        Measure distance using HC-SR04 ultrasonic sensor
        
        Returns:
            float: Distance in centimeters, or None if measurement fails
        """
        if not self.gpio_initialized:
            # Return simulated distance for testing
            return 50.0
        
        try:
            # Ensure trigger is low
            GPIO.output(self.trig_pin, GPIO.LOW)
            time.sleep(0.00002)  # 20 microseconds settle time
            
            # Send 10 microsecond pulse to trigger
            GPIO.output(self.trig_pin, GPIO.HIGH)
            time.sleep(0.00001)  # 10 microseconds
            GPIO.output(self.trig_pin, GPIO.LOW)
            
            # Wait for echo to go high (start of pulse)
            pulse_start = time.time()
            timeout_start = time.time()
            
            while GPIO.input(self.echo_pin) == 0:
                pulse_start = time.time()
                if (pulse_start - timeout_start) > 0.02:  # 20ms timeout
                    self.logger.debug("⚠️ Ultrasonic sensor timeout (echo start)")
                    return None
            
            # Wait for echo to go low (end of pulse)
            pulse_end = time.time()
            timeout_start = time.time()
            
            while GPIO.input(self.echo_pin) == 1:
                pulse_end = time.time()
                if (pulse_end - timeout_start) > 0.02:  # 20ms timeout
                    self.logger.debug("⚠️ Ultrasonic sensor timeout (echo end)")
                    return None
            
            # Calculate distance
            pulse_duration = pulse_end - pulse_start
            distance = (pulse_duration * 34300) / 2  # Speed of sound = 343 m/s
            
            # Validate distance reading (HC-SR04 range: 2cm to 400cm)
            if 2 <= distance <= 400:
                self.stats['distance_measurements'] += 1
                return distance
            else:
                self.logger.debug(f"Invalid distance reading: {distance:.1f}cm")
                return None
                
        except Exception as e:
            self.logger.error(f"❌ Error measuring distance: {e}")
            return None
    
    # ==========================================
    # SERVO MOTOR METHODS
    # ==========================================
    
    def set_servo_angle(self, angle):
        """
        Set servo motor to specific angle
        
        Args:
            angle (int): Angle in degrees (60° to 120°, 90° = center)
        """
        if not self.servo:
            self.logger.debug(f"🔄 Servo angle set to {angle}° (SIMULATION)")
            return
        
        try:
            # Convert angle to servo value (-1 to 1)
            # 60° = -1, 90° = 0, 120° = 1
            servo_value = (angle - 90) / 30.0
            servo_value = max(-1, min(1, servo_value))  # Clamp to valid range
            
            self.servo.value = servo_value
            self.logger.info(f"🔄 Servo rotated to {angle}°")
            
            # Allow time for servo to reach position
            time.sleep(0.5)
            
        except Exception as e:
            self.logger.error(f"❌ Error setting servo angle: {e}")
    
    # ==========================================
    # INTELLIGENT OBSTACLE AVOIDANCE
    # ==========================================
    
    def scan_for_obstacles(self):
        """
        Intelligent obstacle scanning using servo-mounted ultrasonic sensor
        Scans left (120°) and right (60°) to determine best direction
        
        Returns:
            dict: Scan results with distances and recommended direction
        """
        print("🚧 Obstacle detected! Scanning left and right...")
        self.logger.info("🚧 Obstacle detected! Scanning left and right...")
        
        # Immediately stop vehicle when obstacle detected
        if self.vehicle_moving:
            self.stop_vehicle()
            time.sleep(0.3)  # Brief pause for stability
        
        scan_results = {
            'left_distance': None,
            'right_distance': None,
            'recommended_direction': None
        }
        
        try:
            # Scan left side (120°)
            self.set_servo_angle(self.scan_left_angle)  # 120° for left scan
            time.sleep(0.6)  # Allow servo to reach position and settle
            scan_results['left_distance'] = self.get_distance()
            
            if scan_results['left_distance']:
                self.logger.info(f"📏 Left side distance: {scan_results['left_distance']:.1f}cm")
            else:
                self.logger.warning("⚠️ Left side scan failed")
            
            # Scan right side (60°)
            self.set_servo_angle(self.scan_right_angle)  # 60° for right scan
            time.sleep(0.6)  # Allow servo to reach position and settle
            scan_results['right_distance'] = self.get_distance()
            
            if scan_results['right_distance']:
                self.logger.info(f"📏 Right side distance: {scan_results['right_distance']:.1f}cm")
            else:
                self.logger.warning("⚠️ Right side scan failed")
            
            # Determine which direction has more space
            if scan_results['left_distance'] and scan_results['right_distance']:
                # Both sides scanned successfully - choose side with more space
                if scan_results['left_distance'] > scan_results['right_distance']:
                    scan_results['recommended_direction'] = 'left'
                    print(f"⬅ Left side clear — turning left and moving forward... (Left: {scan_results['left_distance']:.1f}cm > Right: {scan_results['right_distance']:.1f}cm)")
                    self.logger.info(f"⬅ Left side clear — turning left and moving forward... (Left: {scan_results['left_distance']:.1f}cm > Right: {scan_results['right_distance']:.1f}cm)")
                else:
                    scan_results['recommended_direction'] = 'right'
                    print(f"➡ Right side clear — turning right and moving forward... (Right: {scan_results['right_distance']:.1f}cm > Left: {scan_results['left_distance']:.1f}cm)")
                    self.logger.info(f"➡ Right side clear — turning right and moving forward... (Right: {scan_results['right_distance']:.1f}cm > Left: {scan_results['left_distance']:.1f}cm)")
            
            elif scan_results['left_distance']:
                # Only left side readable - go left
                scan_results['recommended_direction'] = 'left'
                print(f"⬅ Left side clear — turning left and moving forward... (Left: {scan_results['left_distance']:.1f}cm, Right: failed)")
                self.logger.info(f"⬅ Left side clear — turning left and moving forward... (Left: {scan_results['left_distance']:.1f}cm, Right: failed)")
            
            elif scan_results['right_distance']:
                # Only right side readable - go right
                scan_results['recommended_direction'] = 'right'
                print(f"➡ Right side clear — turning right and moving forward... (Right: {scan_results['right_distance']:.1f}cm, Left: failed)")
                self.logger.info(f"➡ Right side clear — turning right and moving forward... (Right: {scan_results['right_distance']:.1f}cm, Left: failed)")
            
            else:
                # Both sides failed - default to right turn
                scan_results['recommended_direction'] = 'right'
                print("➡ Both sides scan failed — defaulting to right turn...")
                self.logger.warning("⚠️ Both sides scan failed — defaulting to right turn...")
            
            return scan_results
            
        except Exception as e:
            self.logger.error(f"❌ Error during obstacle scanning: {e}")
            # Default to right turn on error
            scan_results['recommended_direction'] = 'right'
            print("➡ Scan error — defaulting to right turn...")
            return scan_results
    
    def perform_obstacle_avoidance(self):
        """
        Execute intelligent obstacle avoidance maneuver
        1. Scan left and right using servo-mounted ultrasonic sensor
        2. Turn toward direction with more space
        3. Move straight forward in that direction automatically
        4. Return servo to center position
        5. Continue until next obstacle detected
        """
        self.stats['obstacles_detected'] += 1
        
        try:
            # Scan for best direction using servo-mounted ultrasonic sensor
            scan_results = self.scan_for_obstacles()
            direction = scan_results['recommended_direction']
            
            # Execute turn toward the direction with more space
            if direction == 'left':
                # Turn left and move forward automatically
                self.turn_left()
                time.sleep(1.2)  # Turn duration for left turn
                self.stats['left_turns'] += 1
            else:
                # Turn right and move forward automatically  
                self.turn_right()
                time.sleep(1.2)  # Turn duration for right turn
                self.stats['right_turns'] += 1
            
            # Return servo to center position (90°) after turning
            self.set_servo_angle(self.center_angle)  # 90° center position
            time.sleep(0.5)  # Allow servo to reach center
            
            # Move straight forward in the chosen direction automatically
            self.move_forward()
            print("✅ Path clear — continuing straight...")
            self.logger.info("✅ Path clear — continuing straight...")
            
            # Reset obstacle detection flag to continue normal operation
            self.obstacle_detected = False
            
        except Exception as e:
            self.logger.error(f"❌ Error during obstacle avoidance: {e}")
            # Ensure servo returns to center and robot continues moving
            try:
                self.set_servo_angle(self.center_angle)
            except:
                pass
            self.move_forward()
            self.obstacle_detected = False
    
    def check_for_obstacles(self):
        """
        Continuously check for obstacles while moving
        
        Returns:
            bool: True if obstacle detected, False otherwise
        """
        current_time = time.time()
        
        # Check distance at regular intervals
        if (current_time - self.last_distance_check) < self.distance_check_interval:
            return self.obstacle_detected
        
        self.last_distance_check = current_time
        
        # Measure distance
        distance = self.get_distance()
        
        if distance is None:
            # Sensor error, assume no obstacle
            return False
        
        # Check if obstacle is detected
        if distance < self.obstacle_threshold:
            if not self.obstacle_detected:
                self.logger.info(f"🚧 Obstacle detected at {distance:.1f}cm!")
                self.obstacle_detected = True
                self.perform_obstacle_avoidance()
                return True
        else:
            if self.obstacle_detected:
                self.logger.info(f"✅ Path clear ({distance:.1f}cm). Resuming normal operation.")
                self.obstacle_detected = False
        
        return self.obstacle_detected
    
    # ==========================================
    # OPTIMIZED AI DISEASE DETECTION METHODS
    # ==========================================
    
    def start_ai_detection_thread(self):
        """
        Start the AI detection thread for non-blocking inference
        PERFORMANCE OPTIMIZATION: Runs AI detection in separate thread
        """
        if self.ai_detection_thread is None or not self.ai_detection_thread.is_alive():
            self.ai_thread_running = True
            self.ai_detection_thread = threading.Thread(
                target=self._ai_detection_worker,
                daemon=True,
                name="AIDetectionThread"
            )
            self.ai_detection_thread.start()
            self.logger.info("⚡ AI Detection thread started for real-time performance")
    
    def stop_ai_detection_thread(self):
        """
        Stop the AI detection thread safely
        """
        self.ai_thread_running = False
        if self.ai_detection_thread and self.ai_detection_thread.is_alive():
            self.ai_detection_thread.join(timeout=2.0)
            self.logger.info("🛑 AI Detection thread stopped")
    
    def _ai_detection_worker(self):
        """
        AI Detection worker thread - runs continuously in background
        PERFORMANCE OPTIMIZATION: Non-blocking AI inference
        """
        self.logger.info("🧠 AI Detection worker thread started")
        
        while self.ai_thread_running:
            try:
                # Get frame from queue (non-blocking with timeout)
                try:
                    frame = self.frame_queue.get(timeout=0.5)
                except queue.Empty:
                    continue
                
                # Check cooldown to prevent repeated detections
                current_time = time.time()
                if (current_time - self.last_detection_time) < self.detection_cooldown:
                    self.frame_queue.task_done()
                    continue
                
                # Run AI inference (this is the heavy operation)
                result = self._run_ai_inference(frame)
                
                # Update last detection time
                self.last_detection_time = current_time
                
                # Put result in queue for main thread
                if result:
                    try:
                        self.result_queue.put_nowait(result)
                    except queue.Full:
                        # Remove oldest result if queue is full
                        try:
                            self.result_queue.get_nowait()
                            self.result_queue.put_nowait(result)
                        except queue.Empty:
                            pass
                
                self.frame_queue.task_done()
                
            except Exception as e:
                self.logger.error(f"❌ Error in AI detection worker: {e}")
                time.sleep(0.1)  # Brief pause on error
        
        self.logger.info("🛑 AI Detection worker thread ended")
    
    def _run_ai_inference(self, frame):
        """
        Run AI inference on frame (called from worker thread)
        PERFORMANCE OPTIMIZATION: Isolated inference with error handling
        """
        if frame is None or frame.size == 0:
            return None
        
        try:
            # Run TensorFlow Lite inference
            result = self.inference_engine.predict_frame(frame)
            
            if result and result['predicted_class'] == 'Anthracnose' and result['is_confident']:
                # Check spray cooldown to prevent repeated spraying
                current_time = time.time()
                if (current_time - self.last_spray_time) >= self.spray_cooldown:
                    result['trigger_spray'] = True
                    self.logger.info(f"🦠 Disease detected! (Confidence: {result['confidence']:.2f})")
                else:
                    result['trigger_spray'] = False
                    self.logger.debug(f"🦠 Disease detected but spray on cooldown (Confidence: {result['confidence']:.2f})")
            else:
                result['trigger_spray'] = False if result else None
            
            return result
            
        except Exception as e:
            self.logger.error(f"❌ Error in AI inference: {e}")
            return None
    
    def submit_frame_for_detection(self, frame):
        """
        Submit frame for AI detection (non-blocking)
        PERFORMANCE OPTIMIZATION: Frame skipping and queue management
        """
        if frame is None or not self.ai_thread_running:
            return
        
        # Frame skipping for performance
        self.frame_skip_counter += 1
        if self.frame_skip_counter < self.frame_skip_rate:
            return
        self.frame_skip_counter = 0
        
        # Submit frame to AI detection queue (non-blocking)
        try:
            # Clear old frames if queue is full (keep only latest)
            if self.frame_queue.full():
                try:
                    self.frame_queue.get_nowait()
                except queue.Empty:
                    pass
            
            # Add new frame
            self.frame_queue.put_nowait(frame.copy())
            
        except queue.Full:
            # Queue is full, skip this frame
            pass
    
    def get_latest_detection_result(self):
        """
        Get latest AI detection result (non-blocking)
        PERFORMANCE OPTIMIZATION: Non-blocking result retrieval
        """
        try:
            result = self.result_queue.get_nowait()
            
            # Handle spray trigger
            if result and result.get('trigger_spray', False):
                self.stats['diseases_detected'] += 1
                if not self.is_spraying:
                    # Trigger spray in separate thread to avoid blocking
                    spray_thread = threading.Thread(
                        target=self.activate_spray_system,
                        daemon=True,
                        name="SprayThread"
                    )
                    spray_thread.start()
            
            return result
            
        except queue.Empty:
            return None
    
    # ==========================================
    # SPRAYING SYSTEM METHODS
    # ==========================================
    
    def activate_spray_system(self, duration: float = 3.0):
        """
        Activate the spraying system with cooldown protection
        PERFORMANCE OPTIMIZATION: Prevents repeated spraying
        
        Args:
            duration: Duration in seconds to spray
        """
        current_time = time.time()
        
        # Check cooldown to prevent repeated spraying
        if (current_time - self.last_spray_time) < self.spray_cooldown:
            self.logger.debug(f"Spray system on cooldown ({self.spray_cooldown - (current_time - self.last_spray_time):.1f}s remaining)")
            return
        
        if self.is_spraying:
            self.logger.debug("Spray system already active")
            return
        
        self.logger.info(f"💧 Activating spray system for {duration:.1f} seconds...")
        self.is_spraying = True
        self.last_spray_time = current_time
        self.stats['spray_actions'] += 1
        
        # Stop vehicle during spraying
        was_moving = self.vehicle_moving
        if was_moving:
            self.stop_vehicle()
        
        if not self.gpio_initialized:
            self.logger.info("💧 Spraying... (SIMULATION)")
            time.sleep(duration)
        else:
            try:
                # Turn on relay (pump)
                GPIO.output(self.relay_pin, GPIO.HIGH)
                self.logger.info("💧 Pump activated")
                
                # Spray for specified duration
                time.sleep(duration)
                
                # Turn off relay (pump)
                GPIO.output(self.relay_pin, GPIO.LOW)
                self.logger.info("💧 Pump deactivated")
                
            except Exception as e:
                self.logger.error(f"❌ Error controlling spray system: {e}")
                # Ensure pump is turned off
                try:
                    GPIO.output(self.relay_pin, GPIO.LOW)
                except:
                    pass
        
        self.is_spraying = False
        self.logger.info("✅ Spraying complete")
        
        # Resume movement if was moving before
        if was_moving:
            self.move_forward()
    
    # ==========================================
    # MAIN ROBOT OPERATION
    # ==========================================
    
    def run(self, display_window: bool = True):
        """
        OPTIMIZED Main robot operation loop with real-time performance
        PERFORMANCE OPTIMIZATION: Multi-threaded AI detection, smooth camera feed
        """
        self.logger.info("🚀 Starting optimized intelligent agricultural robot operation")
        
        # Initialize camera system
        if not self.camera_manager.initialize_camera():
            self.logger.error("❌ Camera initialization failed")
            return
        
        self.logger.info("📷 Camera system ready")
        
        # Start AI detection thread for non-blocking inference
        self.start_ai_detection_thread()
        
        print("\n🤖 Intelligent Agricultural Robot Active (OPTIMIZED)")
        print("=" * 60)
        print("🧠 AI Disease Detection: ENABLED (Multi-threaded)")
        print("🚧 Intelligent Obstacle Avoidance: ENABLED")
        print("💧 Automatic Spraying: ENABLED (4s cooldown)")
        print("🚜 Motor Control: ENABLED")
        print("⚡ Performance: OPTIMIZED for Raspberry Pi")
        print("\nControls:")
        print("  'q' - Quit")
        print("  'p' - Pause/Resume")
        print("  's' - Manual spray")
        print("  'd' - Check distance")
        print("  'r' - Reset camera buffer")
        print("=" * 60)
        
        self.running = True
        paused = False
        frame_count = 0
        fps_start_time = time.time()
        
        # Start moving forward
        self.logger.info("🚀 Starting forward movement...")
        self.move_forward()
        
        try:
            while self.running:
                current_time = time.time()
                
                # PERFORMANCE OPTIMIZATION: Get frame from camera (non-blocking)
                ret, frame = self.camera_manager.get_frame()
                if not ret or frame is None:
                    # Camera buffer management - reset if no frames for too long
                    if (current_time - self.last_frame_time) > self.camera_reset_threshold:
                        self.logger.warning("⚠️ Camera timeout - attempting buffer reset")
                        self._reset_camera_buffer()
                        self.last_frame_time = current_time
                    time.sleep(0.05)  # Short delay to prevent CPU spinning
                    continue
                
                self.last_frame_time = current_time
                frame_count += 1
                
                # PERFORMANCE OPTIMIZATION: Submit frame for AI detection (non-blocking)
                if not paused and self.detection_active and not self.is_spraying:
                    self.submit_frame_for_detection(frame)
                
                # PERFORMANCE OPTIMIZATION: Get latest AI results (non-blocking)
                detection_result = self.get_latest_detection_result()
                if detection_result:
                    self.current_detection_result = detection_result
                
                # Check for obstacles (only when moving and not paused)
                if self.vehicle_moving and not paused and not self.is_spraying:
                    obstacle_detected = self.check_for_obstacles()
                    if obstacle_detected:
                        # Skip other processing during obstacle avoidance
                        continue
                
                # PERFORMANCE OPTIMIZATION: Display frame with overlays (optimized)
                if display_window:
                    display_frame = frame.copy()  # Work on copy to avoid blocking
                    
                    # Add detection overlay if we have results
                    if self.current_detection_result:
                        display_frame = self.add_detection_overlay(display_frame, self.current_detection_result)
                    
                    # Add status information
                    self.add_status_overlay(display_frame, paused)
                    
                    # Show frame
                    cv2.imshow('Intelligent Agricultural Robot - Real-time Optimized', display_frame)
                
                # Handle keyboard input (non-blocking)
                key = cv2.waitKey(1) & 0xFF
                
                if key == ord('q'):
                    break
                elif key == ord('p'):
                    paused = not paused
                    status = "PAUSED" if paused else "RESUMED"
                    print(f"⏸️ Operation {status}")
                    self.logger.info(f"Operation {status}")
                elif key == ord('s'):
                    # Manual spray activation
                    print("💧 Manual spray activated")
                    spray_thread = threading.Thread(target=self.activate_spray_system, daemon=True)
                    spray_thread.start()
                elif key == ord('d'):
                    # Manual distance check
                    distance = self.get_distance()
                    if distance:
                        print(f"📏 Current distance: {distance:.1f}cm")
                    else:
                        print("❌ Distance measurement failed")
                elif key == ord('r'):
                    # Reset camera buffer
                    print("🔄 Resetting camera buffer...")
                    self._reset_camera_buffer()
                
                # PERFORMANCE OPTIMIZATION: Calculate and log FPS periodically
                if frame_count % 30 == 0:  # Every 30 frames
                    elapsed = current_time - fps_start_time
                    if elapsed > 0:
                        fps = frame_count / elapsed
                        self.logger.debug(f"⚡ Camera FPS: {fps:.1f}")
                        if fps < 10:  # Low FPS warning
                            self.logger.warning(f"⚠️ Low camera FPS detected: {fps:.1f}")
        
        except KeyboardInterrupt:
            self.logger.info("🛑 Operation stopped by user")
        
        finally:
            self.cleanup()
    
    def _reset_camera_buffer(self):
        """
        Reset camera buffer to prevent freezing
        PERFORMANCE OPTIMIZATION: Camera buffer management
        """
        try:
            if hasattr(self.camera_manager, 'reset_buffer'):
                self.camera_manager.reset_buffer()
            else:
                # Flush camera buffer by reading several frames
                for _ in range(5):
                    self.camera_manager.get_frame()
            self.logger.info("🔄 Camera buffer reset completed")
        except Exception as e:
            self.logger.error(f"❌ Error resetting camera buffer: {e}")
    
    def add_detection_overlay(self, frame, result):
        """Add AI detection overlay to frame"""
        if not result:
            return frame
        
        height, width = frame.shape[:2]
        
        # Determine colors and text
        if result['predicted_class'] == 'Anthracnose':
            color = (0, 0, 255)  # Red for disease
            status = "🦠 DISEASE DETECTED"
        else:
            color = (0, 255, 0)  # Green for healthy
            status = "🍎 HEALTHY"
        
        # Add text overlay
        cv2.putText(frame, status, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
        cv2.putText(frame, f"Confidence: {result['confidence']:.3f}", (10, 65),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        
        return frame
    
    def add_status_overlay(self, frame, paused):
        """Add system status overlay to frame"""
        height, width = frame.shape[:2]
        
        # Status information
        status_text = f"Status: {'PAUSED' if paused else 'ACTIVE'}"
        cv2.putText(frame, status_text, (width - 200, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        # Obstacle detection status
        if self.obstacle_detected:
            cv2.putText(frame, "OBSTACLE DETECTED", (width - 200, 60),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 165, 255), 2)
        
        # Spraying status
        if self.is_spraying:
            cv2.putText(frame, "SPRAYING", (width - 200, 90),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 255), 2)
        
        # Statistics
        cv2.putText(frame, f"Obstacles: {self.stats['obstacles_detected']}", (10, height - 90),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        cv2.putText(frame, f"Diseases: {self.stats['diseases_detected']}", (10, height - 70),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        cv2.putText(frame, f"Sprays: {self.stats['spray_actions']}", (10, height - 50),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        cv2.putText(frame, f"Turns: L{self.stats['left_turns']} R{self.stats['right_turns']}", (10, height - 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        return frame
    
    def cleanup(self):
        """
        Cleanup system resources including AI detection thread
        PERFORMANCE OPTIMIZATION: Proper thread cleanup
        """
        self.logger.info("🧹 Cleaning up system resources...")
        
        # Stop AI detection thread first
        self.stop_ai_detection_thread()
        
        # Stop vehicle
        if self.vehicle_moving:
            self.stop_vehicle()
        
        # Turn off spray system
        if self.is_spraying:
            try:
                if self.gpio_initialized:
                    GPIO.output(self.relay_pin, GPIO.LOW)
                self.is_spraying = False
            except:
                pass
        
        # Cleanup servo motor
        if self.servo:
            try:
                self.servo.close()
                self.logger.info("✅ Servo motor cleaned up")
            except Exception as e:
                self.logger.error(f"❌ Error cleaning up servo: {e}")
        
        # Cleanup camera
        if hasattr(self, 'camera_manager'):
            self.camera_manager.release()
        
        # Cleanup GPIO
        if self.gpio_initialized:
            try:
                GPIO.cleanup()
                self.logger.info("✅ GPIO cleaned up")
            except:
                pass
        
        # Close OpenCV windows
        cv2.destroyAllWindows()
        
        # Clear queues
        try:
            while not self.frame_queue.empty():
                self.frame_queue.get_nowait()
            while not self.result_queue.empty():
                self.result_queue.get_nowait()
        except:
            pass
        
        # Print final statistics
        runtime = time.time() - self.stats['session_start']
        print("\n" + "=" * 60)
        print("📊 FINAL SESSION STATISTICS")
        print("=" * 60)
        print(f"Runtime: {runtime:.1f} seconds")
        print(f"Obstacles Detected: {self.stats['obstacles_detected']}")
        print(f"Left Turns: {self.stats['left_turns']}")
        print(f"Right Turns: {self.stats['right_turns']}")
        print(f"Diseases Detected: {self.stats['diseases_detected']}")
        print(f"Spray Actions: {self.stats['spray_actions']}")
        print(f"Distance Measurements: {self.stats['distance_measurements']}")
        print("=" * 60)
        
        self.logger.info("✅ Cleanup complete")
        print("👋 Intelligent Agricultural Robot System stopped")


def main():
    """Main application entry point"""
    
    # Print banner
    print_banner()
    
    # Parse command line arguments
    parser = argparse.ArgumentParser(
        description='Intelligent Agricultural Robot System - Obstacle Avoidance & Disease Detection',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py --field-mode                       # Start intelligent robot (field deployment)
  python main.py --field-mode --threaded            # With legacy threading option (built-in to v3.0)
  python main.py --field-mode --camera mobile --ip 192.168.1.100  # Use mobile camera
  python main.py --no-display                       # Run headless mode
  python main.py --config custom_config.json        # Use custom configuration
        """
    )
    
    # Camera options
    parser.add_argument('--camera', type=str,
                       choices=['auto', 'module', 'mobile', 'usb'],
                       default='auto',
                       help='Camera type (default: auto-detect)')
    
    parser.add_argument('--ip', type=str,
                       help='Mobile camera IP address')
    
    parser.add_argument('--port', type=int, default=8080,
                       help='Mobile camera port (default: 8080)')
    
    # Configuration
    parser.add_argument('--config', type=str, default='config/robot_config.json',
                       help='Configuration file path')
    
    # Display options
    parser.add_argument('--no-display', action='store_true',
                       help='Run without display window (headless mode)')
    
    # Threading option (for backward compatibility)
    parser.add_argument('--threaded', action='store_true',
                       help='Use multi-threaded controller (legacy option, always enabled in v3.0)')
    
    # Field deployment
    parser.add_argument('--field-mode', action='store_true',
                       help='Enable field deployment mode (required for hardware control)')
    
    # Logging
    parser.add_argument('--log-level', type=str, default='INFO',
                       choices=['DEBUG', 'INFO', 'WARNING', 'ERROR'],
                       help='Logging level (default: INFO)')
    
    args = parser.parse_args()
    
    # Setup logging
    logger = setup_logging(args.log_level)
    logger.info("🚀 Starting Intelligent Agricultural Robot System")
    
    # Handle legacy threaded option
    if args.threaded:
        logger.info("ℹ️  --threaded option detected: Multi-threading is built-in to v3.0 (no additional action needed)")
        print("ℹ️  Multi-threading is built-in to v3.0 - proceeding with intelligent robot system...")
    
    try:
        # Determine camera configuration
        camera_type = args.camera
        mobile_ip = None
        mobile_port = args.port
        
        # Parse mobile IP if provided
        if args.ip:
            mobile_ip = args.ip
            camera_type = 'mobile'
            # Extract IP from URL if needed
            if mobile_ip.startswith('http://'):
                mobile_ip = mobile_ip.replace('http://', '').split(':')[0]
        
        # Initialize robot system with camera configuration
        robot = IntelligentAgriculturalRobot(
            config_path=args.config,
            field_mode=args.field_mode,
            camera_type=camera_type,
            mobile_ip=mobile_ip,
            mobile_port=mobile_port
        )
        
        # Start robot operation
        robot.run(display_window=not args.no_display)
        
    except KeyboardInterrupt:
        logger.info("🛑 System stopped by user")
        print("\n👋 Intelligent Agricultural Robot System stopped")
    
    except Exception as e:
        logger.error(f"❌ System error: {e}")
        print(f"❌ Error: {e}")
        print("💡 Check logs in data/logs/ for details")
        sys.exit(1)


if __name__ == "__main__":
    main()
