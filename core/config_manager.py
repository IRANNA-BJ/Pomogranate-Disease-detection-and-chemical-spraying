#!/usr/bin/env python3
"""
Configuration Manager for Agricultural Robot
==========================================

Centralized configuration management for the entire system.
"""

import json
import logging
from pathlib import Path
from typing import Dict, Any, Optional


class ConfigManager:
    """Manages configuration for the agricultural robot system"""
    
    def __init__(self, config_path: str = "config/robot_config.json"):
        """Initialize configuration manager"""
        self.config_path = Path(config_path)
        self.config = self._load_config()
        self.logger = logging.getLogger(__name__)
    
    def _load_config(self) -> Dict[str, Any]:
        """Load configuration from file"""
        default_config = {
            "camera": {
                "mobile_ip": None,
                "mobile_port": 8080,
                "resolution": [640, 480],
                "fps": 30,
                "fallback_enabled": True
            },
            "detection": {
                "confidence_threshold": 0.7,
                "detection_interval": 2.0,
                "spray_delay": 1.0,
                "save_detections": True
            },
            "gpio": {
                "motor_pins": {
                    "IN1": 17,
                    "IN2": 27,
                    "IN3": 22,
                    "IN4": 23
                },
                "relay_pin": 24,
                "ena_pin": None,
                "enb_pin": None
            },
            "movement": {
                "forward_time": 5.0,
                "turn_time": 2.0,
                "pause_time": 1.0
            },
            "field_settings": {
                "field_name": "Agricultural Field",
                "crop_type": "Fruit Trees",
                "operator": "Agricultural Robot",
                "auto_spray": True,
                "log_level": "INFO"
            },
            "model": {
                "model_path": "models/trained_models/fruit_disease_model.tflite",
                "class_names": ["Anthracnose", "Healthy"]
            }
        }
        
        if self.config_path.exists():
            try:
                with open(self.config_path, 'r') as f:
                    user_config = json.load(f)
                    # Merge with defaults
                    self._deep_update(default_config, user_config)
                    return default_config
            except Exception as e:
                print(f"⚠️  Error loading config: {e}, using defaults")
        else:
            # Create config directory and save default config
            self.config_path.parent.mkdir(parents=True, exist_ok=True)
            self._save_config(default_config)
        
        return default_config
    
    def _deep_update(self, base_dict: Dict, update_dict: Dict):
        """Deep update dictionary"""
        for key, value in update_dict.items():
            if key in base_dict and isinstance(base_dict[key], dict) and isinstance(value, dict):
                self._deep_update(base_dict[key], value)
            else:
                base_dict[key] = value
    
    def _save_config(self, config: Dict[str, Any]):
        """Save configuration to file"""
        try:
            with open(self.config_path, 'w') as f:
                json.dump(config, f, indent=2)
        except Exception as e:
            print(f"⚠️  Error saving config: {e}")
    
    def get(self, key_path: str, default=None):
        """Get configuration value using dot notation"""
        keys = key_path.split('.')
        value = self.config
        
        try:
            for key in keys:
                value = value[key]
            return value
        except (KeyError, TypeError):
            return default
    
    def set(self, key_path: str, value: Any):
        """Set configuration value using dot notation"""
        keys = key_path.split('.')
        config = self.config
        
        # Navigate to parent
        for key in keys[:-1]:
            if key not in config:
                config[key] = {}
            config = config[key]
        
        # Set value
        config[keys[-1]] = value
        
        # Save to file
        self._save_config(self.config)
    
    def find_model_file(self) -> Optional[str]:
        """Find available model file"""
        # Check configured path first
        model_path = self.get('model.model_path')
        if model_path and Path(model_path).exists():
            return model_path
        
        # Search for .tflite files
        search_paths = [
            Path('.'),
            Path('models'),
            Path('models/trained_models')
        ]
        
        for search_path in search_paths:
            if search_path.exists():
                tflite_files = list(search_path.glob('*.tflite'))
                if tflite_files:
                    return str(tflite_files[0])
        
        return None
    
    def get_camera_config(self) -> Dict[str, Any]:
        """Get camera configuration"""
        return self.get('camera', {})
    
    def get_detection_config(self) -> Dict[str, Any]:
        """Get detection configuration"""
        return self.get('detection', {})
    
    def get_gpio_config(self) -> Dict[str, Any]:
        """Get GPIO configuration"""
        return self.get('gpio', {})
    
    def update_mobile_ip(self, ip_address: str, port: int = 8080):
        """Update mobile camera IP configuration"""
        self.set('camera.mobile_ip', ip_address)
        self.set('camera.mobile_port', port)
        self.logger.info(f"Updated mobile camera IP: {ip_address}:{port}")
    
    def __str__(self):
        """String representation of configuration"""
        return json.dumps(self.config, indent=2)
