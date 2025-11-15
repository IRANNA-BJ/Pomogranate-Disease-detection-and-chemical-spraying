"""
Core Agricultural Robot System Modules
=====================================

This package contains the core components of the agricultural robot system.
"""

__version__ = "2.0.0"
__author__ = "Agricultural Robot Team"

from .robot_controller import AgriculturalRobotController
from .camera_manager import CameraManager
from .inference_engine import InferenceEngine
from .config_manager import ConfigManager

__all__ = [
    'AgriculturalRobotController',
    'CameraManager', 
    'InferenceEngine',
    'ConfigManager'
]
