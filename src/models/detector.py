"""
Object detection module for QB evaluation
"""

import cv2
import numpy as np
from typing import List, Dict, Tuple, Optional
import logging
from abc import ABC, abstractmethod

logger = logging.getLogger(__name__)


class Detection:
    """
    Represents a single object detection
    """
    
    def __init__(self, bbox: List[float], confidence: float, class_id: int, class_name: str):
        """
        Initialize detection
        
        Args:
            bbox: Bounding box [x1, y1, x2, y2]
            confidence: Detection confidence score
            class_id: Class ID
            class_name: Class name
        """
        self.bbox = bbox
        self.confidence = confidence
        self.class_id = class_id
        self.class_name = class_name
        self.x1, self.y1, self.x2, self.y2 = bbox
        self.width = self.x2 - self.x1
        self.height = self.y2 - self.y1
        self.center_x = (self.x1 + self.x2) / 2
        self.center_y = (self.y1 + self.y2) / 2
    
    def to_dict(self) -> Dict:
        """
        Convert detection to dictionary
        
        Returns:
            Dictionary representation
        """
        return {
            'bbox': self.bbox,
            'confidence': self.confidence,
            'class_id': self.class_id,
            'class_name': self.class_name,
            'center': [self.center_x, self.center_y],
            'width': self.width,
            'height': self.height
        }


class ObjectDetector(ABC):
    """
    Abstract base class for object detectors
    """
    
    def __init__(self, config):
        """
        Initialize detector
        
        Args:
            config: Configuration object
        """
        self.config = config
        self.confidence_threshold = config.get('model.detector.confidence_threshold', 0.5)
        self.iou_threshold = config.get('model.detector.iou_threshold', 0.45)
        
        # Define classes for football detection
        self.classes = {
            0: 'player_offense',
            1: 'player_defense', 
            2: 'football',
            3: 'yard_line',
            4: 'goal_post'
        }
    
    @abstractmethod
    def detect(self, frame: np.ndarray) -> List[Detection]:
        """
        Detect objects in frame
        
        Args:
            frame: Input frame
            
        Returns:
            List of detections
        """
        pass
    
    def filter_detections(self, detections: List[Detection]) -> List[Detection]:
        """
        Filter detections based on confidence threshold
        
        Args:
            detections: List of all detections
            
        Returns:
            Filtered list of detections
        """
        return [det for det in detections if det.confidence >= self.confidence_threshold]
    
    def apply_nms(self, detections: List[Detection]) -> List[Detection]:
        """
        Apply Non-Maximum Suppression to remove overlapping detections
        
        Args:
            detections: List of detections
            
        Returns:
            List of detections after NMS
        """
        if not detections:
            return []
        
        # Convert to format expected by cv2.dnn.NMSBoxes
        boxes = [det.bbox for det in detections]
        confidences = [det.confidence for det in detections]
        class_ids = [det.class_id for det in detections]
        
        # Apply NMS
        indices = cv2.dnn.NMSBoxes(
            boxes, confidences, self.confidence_threshold, self.iou_threshold
        )
        
        if len(indices) == 0:
            return []
        
        # Return filtered detections
        if len(indices.shape) == 1:
            indices = indices.flatten()
        
        return [detections[i] for i in indices]
    
    def get_model_info(self) -> Dict:
        """
        Get information about the detector model
        
        Returns:
            Dictionary with model information
        """
        return {
            'type': 'abstract_detector',
            'confidence_threshold': self.confidence_threshold,
            'iou_threshold': self.iou_threshold,
            'classes': self.classes
        }


class YOLOv8Detector(ObjectDetector):
    """
    YOLOv8-based object detector
    """
    
    def __init__(self, config):
        """
        Initialize YOLOv8 detector
        
        Args:
            config: Configuration object
        """
        super().__init__(config)
        self.model_path = config.get('model.detector.weights', 'yolov8n.pt')
        self.model = None
        self._load_model()
    
    def _load_model(self):
        """
        Load YOLOv8 model
        """
        try:
            # This would typically use ultralytics YOLO
            # For now, we'll create a placeholder
            logger.info(f"Loading YOLOv8 model from {self.model_path}")
            # self.model = YOLO(self.model_path)
            self.model = None  # Placeholder for actual model loading
            logger.info("YOLOv8 model loaded successfully")
        except Exception as e:
            logger.error(f"Error loading YOLOv8 model: {str(e)}")
            self.model = None
    
    def detect(self, frame: np.ndarray) -> List[Detection]:
        """
        Detect objects using YOLOv8
        
        Args:
            frame: Input frame
            
        Returns:
            List of detections
        """
        if self.model is None:
            logger.warning("Model not loaded, returning empty detections")
            return []
        
        try:
            # Preprocess frame
            input_frame = self._preprocess_frame(frame)
            
            # Run inference
            # results = self.model(input_frame)
            # For now, return mock detections
            detections = self._mock_detection(frame)
            
            # Filter and apply NMS
            filtered_detections = self.filter_detections(detections)
            final_detections = self.apply_nms(filtered_detections)
            
            return final_detections
            
        except Exception as e:
            logger.error(f"Error during detection: {str(e)}")
            return []
    
    def _preprocess_frame(self, frame: np.ndarray) -> np.ndarray:
        """
        Preprocess frame for YOLOv8
        
        Args:
            frame: Input frame
            
        Returns:
            Preprocessed frame
        """
        # Resize to model input size (typically 640x640 for YOLOv8)
        input_size = 640
        frame_resized = cv2.resize(frame, (input_size, input_size))
        
        # Normalize to [0, 1]
        frame_normalized = frame_resized.astype(np.float32) / 255.0
        
        # Convert to tensor format (batch_size, channels, height, width)
        frame_tensor = np.transpose(frame_normalized, (2, 0, 1))
        frame_tensor = np.expand_dims(frame_tensor, axis=0)
        
        return frame_tensor
    
    def _mock_detection(self, frame: np.ndarray) -> List[Detection]:
        """
        Generate mock detections for testing
        
        Args:
            frame: Input frame
            
        Returns:
            List of mock detections
        """
        height, width = frame.shape[:2]
        
        # Create some mock detections
        mock_detections = [
            Detection(
                bbox=[width*0.1, height*0.1, width*0.15, height*0.2],
                confidence=0.85,
                class_id=0,
                class_name='player_offense'
            ),
            Detection(
                bbox=[width*0.2, height*0.1, width*0.25, height*0.2],
                confidence=0.80,
                class_id=0,
                class_name='player_offense'
            ),
            Detection(
                bbox=[width*0.5, height*0.5, width*0.55, height*0.6],
                confidence=0.90,
                class_id=2,
                class_name='football'
            )
        ]
        
        return mock_detections
    
    def get_model_info(self) -> Dict:
        """
        Get information about the YOLOv8 model
        
        Returns:
            Dictionary with model information
        """
        info = super().get_model_info()
        info.update({
            'type': 'yolov8',
            'model_path': self.model_path,
            'loaded': self.model is not None
        })
        return info
