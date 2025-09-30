"""
Configuration management for QB evaluation system
"""

import yaml
from pathlib import Path
from typing import Dict, Any, Optional
import logging

logger = logging.getLogger(__name__)


class Config:
    """
    Configuration manager for QB evaluation system
    """
    
    def __init__(self, config_path: str = "config/config.yaml"):
        """
        Initialize configuration from YAML file
        
        Args:
            config_path: Path to configuration file
        """
        self.config_path = Path(config_path)
        self._config = self._load_config()
        
    def _load_config(self) -> Dict[str, Any]:
        """
        Load configuration from YAML file
        
        Returns:
            Configuration dictionary
        """
        try:
            with open(self.config_path, 'r') as file:
                config = yaml.safe_load(file)
            logger.info(f"Loaded configuration from {self.config_path}")
            return config
        except FileNotFoundError:
            logger.warning(f"Config file not found: {self.config_path}. Using defaults.")
            return self._get_default_config()
        except yaml.YAMLError as e:
            logger.error(f"Error parsing config file: {e}. Using defaults.")
            return self._get_default_config()
    
    def _get_default_config(self) -> Dict[str, Any]:
        """
        Get default configuration
        
        Returns:
            Default configuration dictionary
        """
        return {
            'model': {
                'detector': {
                    'type': 'yolov8',
                    'weights': 'yolov8n.pt',
                    'confidence_threshold': 0.5,
                    'iou_threshold': 0.45
                },
                'tracker': {
                    'type': 'deepsort',
                    'max_cosine_distance': 0.2,
                    'nn_budget': 100
                }
            },
            'video': {
                'fps': 30,
                'target_resolution': [1280, 720],
                'frame_extraction': True
            },
            'qb_detection': {
                'formation_analysis': True,
                'ball_interaction': True,
                'jersey_number_ocr': False,
                'snap_position_threshold': 2.0
            },
            'metrics': {
                'ball_placement': {
                    'accuracy_threshold': 2.0,
                    'catchable_zone_radius': 3.0
                },
                'arm_strength': {
                    'min_throw_distance': 5.0,
                    'max_ball_speed': 60.0
                },
                'pressure_analysis': {
                    'pressure_radius': 5.0,
                    'pocket_collapse_threshold': 0.7
                }
            },
            'api': {
                'host': '0.0.0.0',
                'port': 8000,
                'debug': True,
                'max_file_size': 100
            },
            'logging': {
                'level': 'INFO',
                'format': '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
            }
        }
    
    def get(self, key: str, default: Any = None) -> Any:
        """
        Get configuration value by key (supports nested keys with dots)
        
        Args:
            key: Configuration key (e.g., 'model.detector.confidence_threshold')
            default: Default value if key not found
            
        Returns:
            Configuration value
        """
        keys = key.split('.')
        value = self._config
        
        try:
            for k in keys:
                value = value[k]
            return value
        except (KeyError, TypeError):
            return default
    
    def get_config_dict(self) -> Dict[str, Any]:
        """
        Get the entire configuration dictionary
        
        Returns:
            Configuration dictionary
        """
        return self._config.copy()
    
    def update(self, key: str, value: Any) -> None:
        """
        Update configuration value
        
        Args:
            key: Configuration key (supports nested keys with dots)
            value: New value
        """
        keys = key.split('.')
        config = self._config
        
        # Navigate to the parent of the target key
        for k in keys[:-1]:
            if k not in config:
                config[k] = {}
            config = config[k]
        
        # Set the value
        config[keys[-1]] = value
        logger.info(f"Updated config: {key} = {value}")
    
    def save(self, path: Optional[str] = None) -> None:
        """
        Save configuration to file
        
        Args:
            path: Optional path to save config (defaults to original path)
        """
        save_path = Path(path) if path else self.config_path
        save_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(save_path, 'w') as file:
            yaml.dump(self._config, file, default_flow_style=False, indent=2)
        
        logger.info(f"Configuration saved to {save_path}")
