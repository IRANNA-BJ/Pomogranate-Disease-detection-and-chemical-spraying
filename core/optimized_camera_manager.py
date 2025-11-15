#!/usr/bin/env python3
"""
Optimized Camera Manager for Real-time Performance
=================================================

This module provides an optimized camera manager specifically designed for
real-time performance on Raspberry Pi with agricultural robot applications.

Key optimizations:
- Buffer management to prevent camera freezing
- Non-blocking frame capture
- Automatic buffer flushing
- Error recovery mechanisms
- FPS monitoring and optimization

Author: Agricultural Robot Team
Date: 2025-11-06
Version: 3.1 - Performance Optimized
"""

import cv2
import time
import threading
import logging
from typing import Tuple, Optional
import numpy as np

class OptimizedCameraManager:
    """
    Optimized Camera Manager for real-time performance
    PERFORMANCE OPTIMIZATION: Prevents camera freezing and lag
    """
    
    def __init__(self, camera_config: dict):
        """
        Initialize optimized camera manager
        
        Args:
            camera_config: Camera configuration dictionary
        """
        self.logger = logging.getLogger(__name__)
        self.camera_config = camera_config
        self.cap = None
        self.is_initialized = False
        
        # Performance optimization settings
        self.buffer_size = 1  # Minimal buffer to reduce lag
        self.frame_timeout = 5.0  # Timeout for frame capture
        self.last_successful_frame_time = time.time()
        self.frame_skip_on_lag = True
        self.target_fps = 15  # Target FPS for smooth operation
        
        # Camera settings for optimal performance
        self.camera_width = camera_config.get('width', 640)
        self.camera_height = camera_config.get('height', 480)
        self.camera_fps = camera_config.get('fps', self.target_fps)
        
        # Threading for non-blocking operations
        self.frame_lock = threading.Lock()
        self.latest_frame = None
        self.latest_frame_time = 0
        
        self.logger.info("🎥 Optimized Camera Manager initialized")
    
    def initialize_camera(self) -> bool:
        """
        Initialize camera with optimized settings
        PERFORMANCE OPTIMIZATION: Optimized camera initialization
        
        Returns:
            bool: True if initialization successful
        """
        try:
            self.logger.info("📷 Initializing optimized camera system...")
            
            # Determine camera index
            camera_type = self.camera_config.get('camera_type', 'auto')
            camera_index = self._get_camera_index(camera_type)
            
            # Initialize camera with optimized settings
            self.cap = cv2.VideoCapture(camera_index)
            
            if not self.cap.isOpened():
                self.logger.error(f"❌ Failed to open camera at index {camera_index}")
                return False
            
            # Set optimized camera properties
            self._configure_camera_properties()
            
            # Test camera capture
            if not self._test_camera_capture():
                self.logger.error("❌ Camera capture test failed")
                return False
            
            self.is_initialized = True
            self.logger.info("✅ Optimized camera system initialized successfully")
            self.logger.info(f"📊 Camera settings: {self.camera_width}x{self.camera_height} @ {self.camera_fps}fps")
            
            return True
            
        except Exception as e:
            self.logger.error(f"❌ Camera initialization failed: {e}")
            return False
    
    def _get_camera_index(self, camera_type: str):
        """
        Get appropriate camera source based on type
        PERFORMANCE OPTIMIZATION: Smart camera detection including mobile cameras
        """
        if camera_type == 'mobile':
            # Mobile camera via IP
            mobile_ip = self.camera_config.get('mobile_ip')
            mobile_port = self.camera_config.get('mobile_port', 8080)
            
            if mobile_ip:
                # Handle different URL formats
                if mobile_ip.startswith('http://'):
                    camera_url = f"{mobile_ip}/video"
                else:
                    camera_url = f"http://{mobile_ip}:{mobile_port}/video"
                
                self.logger.info(f"📱 Using mobile camera: {camera_url}")
                return camera_url
            else:
                self.logger.warning("⚠️ Mobile camera IP not provided, falling back to auto-detect")
                return self._auto_detect_camera()
        
        elif camera_type == 'module':
            return 0  # Raspberry Pi camera module
        elif camera_type == 'usb':
            return 1  # USB camera
        else:
            # Auto-detect available camera
            return self._auto_detect_camera()
    
    def _auto_detect_camera(self):
        """Auto-detect available local camera"""
        for index in [0, 1, 2]:
            test_cap = cv2.VideoCapture(index)
            if test_cap.isOpened():
                test_cap.release()
                self.logger.info(f"📷 Auto-detected camera at index {index}")
                return index
        return 0  # Default fallback
    
    def _configure_camera_properties(self):
        """
        Configure camera properties for optimal performance
        PERFORMANCE OPTIMIZATION: Optimized camera settings
        """
        try:
            # Set resolution for optimal performance
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.camera_width)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.camera_height)
            
            # Set FPS for smooth operation
            self.cap.set(cv2.CAP_PROP_FPS, self.camera_fps)
            
            # Minimize buffer size to reduce lag
            self.cap.set(cv2.CAP_PROP_BUFFERSIZE, self.buffer_size)
            
            # Additional optimizations
            self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc('M', 'J', 'P', 'G'))
            
            # Auto-exposure and white balance for consistent performance
            self.cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.25)  # Reduced auto-exposure
            
            self.logger.info("⚙️ Camera properties configured for optimal performance")
            
        except Exception as e:
            self.logger.warning(f"⚠️ Some camera properties could not be set: {e}")
    
    def _test_camera_capture(self) -> bool:
        """
        Test camera capture functionality
        PERFORMANCE OPTIMIZATION: Verify camera is working
        """
        try:
            for attempt in range(3):
                ret, frame = self.cap.read()
                if ret and frame is not None and frame.size > 0:
                    self.logger.info(f"✅ Camera capture test successful (attempt {attempt + 1})")
                    return True
                time.sleep(0.1)
            
            self.logger.error("❌ Camera capture test failed after 3 attempts")
            return False
            
        except Exception as e:
            self.logger.error(f"❌ Camera capture test error: {e}")
            return False
    
    def get_frame(self) -> Tuple[bool, Optional[np.ndarray]]:
        """
        Get frame from camera with optimization
        PERFORMANCE OPTIMIZATION: Non-blocking frame capture with buffer management
        
        Returns:
            Tuple[bool, Optional[np.ndarray]]: (success, frame)
        """
        if not self.is_initialized or not self.cap:
            return False, None
        
        try:
            # Flush buffer to get latest frame (prevents lag)
            if self.frame_skip_on_lag:
                self._flush_camera_buffer()
            
            # Capture frame
            ret, frame = self.cap.read()
            
            if ret and frame is not None and frame.size > 0:
                self.last_successful_frame_time = time.time()
                
                # Store latest frame for threading
                with self.frame_lock:
                    self.latest_frame = frame.copy()
                    self.latest_frame_time = time.time()
                
                return True, frame
            else:
                # Handle failed capture
                current_time = time.time()
                if (current_time - self.last_successful_frame_time) > self.frame_timeout:
                    self.logger.warning("⚠️ Camera frame timeout - attempting recovery")
                    self.reset_buffer()
                
                return False, None
                
        except Exception as e:
            self.logger.error(f"❌ Error capturing frame: {e}")
            return False, None
    
    def _flush_camera_buffer(self):
        """
        Flush camera buffer to get latest frame
        PERFORMANCE OPTIMIZATION: Prevents lag from buffered frames
        """
        try:
            # Read and discard buffered frames
            for _ in range(self.buffer_size + 1):
                self.cap.grab()
        except Exception as e:
            self.logger.debug(f"Buffer flush warning: {e}")
    
    def reset_buffer(self):
        """
        Reset camera buffer to recover from freezing
        PERFORMANCE OPTIMIZATION: Camera recovery mechanism
        """
        try:
            self.logger.info("🔄 Resetting camera buffer...")
            
            if self.cap:
                # Flush buffer by reading several frames
                for _ in range(10):
                    ret, _ = self.cap.read()
                    if not ret:
                        break
                    time.sleep(0.01)
                
                # Reset camera properties
                self._configure_camera_properties()
                
            self.last_successful_frame_time = time.time()
            self.logger.info("✅ Camera buffer reset completed")
            
        except Exception as e:
            self.logger.error(f"❌ Error resetting camera buffer: {e}")
    
    def get_camera_info(self) -> dict:
        """
        Get current camera information
        PERFORMANCE OPTIMIZATION: Camera diagnostics
        """
        if not self.cap:
            return {}
        
        try:
            info = {
                'width': int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
                'height': int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
                'fps': self.cap.get(cv2.CAP_PROP_FPS),
                'buffer_size': int(self.cap.get(cv2.CAP_PROP_BUFFERSIZE)),
                'is_opened': self.cap.isOpened(),
                'last_frame_time': self.last_successful_frame_time
            }
            return info
        except Exception as e:
            self.logger.error(f"❌ Error getting camera info: {e}")
            return {}
    
    def release(self):
        """
        Release camera resources
        PERFORMANCE OPTIMIZATION: Proper resource cleanup
        """
        try:
            self.logger.info("🔒 Releasing camera resources...")
            
            if self.cap:
                self.cap.release()
                self.cap = None
            
            self.is_initialized = False
            self.logger.info("✅ Camera resources released")
            
        except Exception as e:
            self.logger.error(f"❌ Error releasing camera: {e}")
    
    def __del__(self):
        """Destructor to ensure cleanup"""
        self.release()


# Backward compatibility - use optimized version
CameraManager = OptimizedCameraManager
