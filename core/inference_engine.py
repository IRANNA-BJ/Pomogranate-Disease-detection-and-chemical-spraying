#!/usr/bin/env python3
"""
Inference Engine for Agricultural Robot
======================================

AI-powered fruit disease detection using TensorFlow Lite.
"""

import time
import logging
import numpy as np
import cv2
from typing import Dict, Any, List
from pathlib import Path

try:
    import tflite_runtime.interpreter as tflite
    TF_LITE_AVAILABLE = True
except ImportError:
    try:
        import tensorflow as tf
        tflite = tf.lite
        TF_LITE_AVAILABLE = True
    except ImportError:
        TF_LITE_AVAILABLE = False


class InferenceEngine:
    """AI inference engine for fruit disease detection"""
    
    def __init__(self, model_path: str, confidence_threshold: float = 0.8):
        """
        Initialize inference engine with enhanced settings
        
        Args:
            model_path: Path to the TensorFlow Lite model
            confidence_threshold: Minimum confidence score to consider a detection valid (default: 0.8)
        """
        self.model_path = Path(model_path)
        self.confidence_threshold = confidence_threshold
        self.logger = logging.getLogger(__name__)
        
        if not TF_LITE_AVAILABLE:
            raise ImportError("TensorFlow Lite not available")
        
        if not self.model_path.exists():
            raise FileNotFoundError(f"Model file not found: {model_path}")
        
        # Load model
        self._load_model()
        
        # Performance tracking
        self.inference_times = []
        self.prediction_count = 0
        self.consecutive_detections = 0
        self.required_consecutive = 3  # Require 3 consecutive detections to prevent false positives
        
        # For motion detection
        self.prev_frame = None
        self.motion_threshold = 10.0  # Threshold for motion detection
        
        self.logger.info(f"✅ Inference engine initialized with model: {model_path}")
        self.logger.info(f"🔍 Confidence threshold: {self.confidence_threshold}")
    
    def _load_model(self):
        """Load TensorFlow Lite model"""
        try:
            self.interpreter = tflite.Interpreter(model_path=str(self.model_path))
            self.interpreter.allocate_tensors()
            
            # Get input and output details
            self.input_details = self.interpreter.get_input_details()
            self.output_details = self.interpreter.get_output_details()
            
            # Extract input shape
            self.input_shape = self.input_details[0]['shape']
            self.img_height = self.input_shape[1]
            self.img_width = self.input_shape[2]
            
            # Class names (can be made configurable)
            self.class_names = ['Anthracnose', 'Healthy']
            
            self.logger.info(f"📊 Model input shape: {self.input_shape}")
            
        except Exception as e:
            raise RuntimeError(f"Failed to load model: {e}")
    
    def get_plant_roi(self, frame: np.ndarray, roi_height_ratio: float = 0.6) -> np.ndarray:
        """
        Extract region of interest where plants are expected
        
        Args:
            frame: Input frame from camera
            roi_height_ratio: Ratio of frame height to include in ROI (0-1)
            
        Returns:
            ROI frame focusing on the plant area
        """
        height, width = frame.shape[:2]
        roi_height = int(height * roi_height_ratio)
        return frame[-roi_height:, :]
    
    def has_significant_motion(self, frame: np.ndarray, prev_frame: np.ndarray) -> bool:
        """
        Check if there's significant motion between frames
        
        Args:
            frame: Current frame
            prev_frame: Previous frame for comparison
            
        Returns:
            bool: True if significant motion is detected
        """
        if prev_frame is None or frame is None:
            return True
            
        try:
            # Convert to grayscale
            gray1 = cv2.cvtColor(prev_frame, cv2.COLOR_BGR2GRAY)
            gray2 = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            
            # Compute absolute difference
            diff = cv2.absdiff(gray1, gray2)
            mean_diff = np.mean(diff)
            
            return mean_diff > self.motion_threshold
            
        except Exception as e:
            self.logger.warning(f"Motion detection failed: {e}")
            return True
    
    def preprocess_frame(self, frame: np.ndarray) -> np.ndarray:
        """
        Preprocess frame for inference with enhanced validation
        
        Args:
            frame: Input frame from camera
            
        Returns:
            Preprocessed frame ready for inference or None if preprocessing fails
        """
        try:
            # Validate input frame
            if frame is None or frame.size == 0:
                self.logger.warning("Empty frame received")
                return None
                
            # Convert BGR to RGB (OpenCV uses BGR)
            if len(frame.shape) == 3 and frame.shape[2] == 3:
                frame_rgb = frame[:, :, ::-1]  # BGR to RGB
            else:
                frame_rgb = frame
            
            # Resize to model input size
            frame_resized = cv2.resize(frame_rgb, (self.img_width, self.img_height))
            
            # Convert to float and normalize
            frame_array = frame_resized.astype(np.float32) / 255.0
            
            # Add batch dimension
            frame_array = np.expand_dims(frame_array, axis=0)
            
            return frame_array
            
        except Exception as e:
            self.logger.error(f"Frame preprocessing failed: {e}")
            return None
    
    def predict(self, frame_array: np.ndarray) -> Dict[str, Any]:
        """Run inference on preprocessed frame"""
        start_time = time.time()
        
        try:
            # Set input tensor
            self.interpreter.set_tensor(self.input_details[0]['index'], frame_array)
            
            # Run inference
            self.interpreter.invoke()
            
            # Get output
            output_data = self.interpreter.get_tensor(self.output_details[0]['index'])
            confidence = float(output_data[0][0])
            
            # Determine predicted class
            predicted_class_idx = 1 if confidence > 0.5 else 0
            predicted_class = self.class_names[predicted_class_idx]
            
            # Adjust confidence for display
            display_confidence = confidence if predicted_class_idx == 1 else (1 - confidence)
            
            # Calculate inference time
            inference_time = time.time() - start_time
            self.inference_times.append(inference_time)
            self.prediction_count += 1
            
            # Determine if prediction is confident enough
            is_confident = display_confidence >= self.confidence_threshold
            
            result = {
                'predicted_class': predicted_class,
                'confidence': display_confidence,
                'raw_output': confidence,
                'is_confident': is_confident,
                'inference_time_ms': inference_time * 1000,
                'class_probabilities': {
                    'Anthracnose': 1 - confidence,
                    'Healthy': confidence
                },
                'timestamp': time.time()
            }
            
            return result
            
        except Exception as e:
            self.logger.error(f"Inference failed: {e}")
            return None
    
    def predict_frame(self, frame: np.ndarray) -> Dict[str, Any]:
        """
        Complete prediction pipeline from raw frame with motion detection and ROI
        
        Args:
            frame: Raw frame from camera
            
        Returns:
            Detection results or None if processing fails
        """
        if frame is None or frame.size == 0:
            self.logger.warning("Empty frame received for prediction")
            return None
            
        try:
            # Check for significant motion
            motion_detected = self.has_significant_motion(frame, self.prev_frame)
            self.prev_frame = frame.copy()
            
            if not motion_detected:
                self.logger.debug("No significant motion detected, skipping frame")
                return None
                
            # Get region of interest (focus on plant area)
            roi = self.get_plant_roi(frame)
            
            # Preprocess frame
            frame_array = self.preprocess_frame(roi)
            if frame_array is None:
                return None
                
            # Run inference
            result = self.predict(frame_array)
            
            # Check for consecutive detections to reduce false positives
            if result and result['is_confident']:
                self.consecutive_detections += 1
                if self.consecutive_detections < self.required_consecutive:
                    result['is_confident'] = False
                    self.logger.debug(f"Potential detection, waiting for {self.required_consecutive} consecutive detections")
            else:
                self.consecutive_detections = 0
                
            return result
            
        except Exception as e:
            self.logger.error(f"Error in predict_frame: {e}")
            return None
    
    def get_performance_stats(self) -> Dict[str, float]:
        """Get performance statistics"""
        if not self.inference_times:
            return {}
        
        times_ms = [t * 1000 for t in self.inference_times]
        
        return {
            'total_predictions': self.prediction_count,
            'avg_inference_time_ms': np.mean(times_ms),
            'min_inference_time_ms': np.min(times_ms),
            'max_inference_time_ms': np.max(times_ms),
            'std_inference_time_ms': np.std(times_ms),
            'fps_estimate': 1000 / np.mean(times_ms) if times_ms else 0
        }
    
    def reset_stats(self):
        """Reset performance statistics"""
        self.inference_times = []
        self.prediction_count = 0
        self.logger.info("📊 Performance statistics reset")
    
    def update_confidence_threshold(self, threshold: float):
        """Update confidence threshold"""
        self.confidence_threshold = threshold
        self.logger.info(f"🎯 Confidence threshold updated to: {threshold}")
    
    def is_disease_detected(self, result: Dict[str, Any]) -> bool:
        """Check if disease is detected with confidence"""
        if not result:
            return False
        
        return (result['predicted_class'] == 'Anthracnose' and 
                result['is_confident'])
    
    def get_model_info(self) -> Dict[str, Any]:
        """Get model information"""
        return {
            'model_path': str(self.model_path),
            'input_shape': self.input_shape,
            'class_names': self.class_names,
            'confidence_threshold': self.confidence_threshold,
            'total_predictions': self.prediction_count
        }
