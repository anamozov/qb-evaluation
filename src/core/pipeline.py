"""
QB Evaluation Pipeline - Main processing pipeline for quarterback analysis
"""

import cv2
import numpy as np
from typing import Dict, List, Tuple, Optional, Any
import logging
from pathlib import Path
import yaml

from ..models.detector import ObjectDetector
from ..models.tracker import MultiObjectTracker
from ..core.qb_identifier import QBIdentifier
from ..core.event_detector import EventDetector
from ..metrics.calculator import MetricsCalculator
from ..utils.video_processor import VideoProcessor
from ..utils.config import Config

logger = logging.getLogger(__name__)


class QBEvaluationPipeline:
    """
    Main pipeline for QB evaluation processing
    """
    
    def __init__(self, config_path: str = "config/config.yaml"):
        """
        Initialize the QB evaluation pipeline
        
        Args:
            config_path: Path to configuration file
        """
        self.config = Config(config_path)
        self.logger = logging.getLogger(__name__)
        
        # Initialize components
        self.detector = ObjectDetector(self.config)
        self.tracker = MultiObjectTracker(self.config)
        self.qb_identifier = QBIdentifier(self.config)
        self.event_detector = EventDetector(self.config)
        self.metrics_calculator = MetricsCalculator(self.config)
        self.video_processor = VideoProcessor(self.config)
        
        self.last_processing_time = 0.0
        
    def process_play(self, video_file: str, play_metadata: Optional[Dict] = None) -> Dict[str, Any]:
        """
        Process a single play video and generate QB evaluation metrics
        
        Args:
            video_file: Path to video file
            play_metadata: Optional metadata about the play
            
        Returns:
            Dictionary containing evaluation results
        """
        import time
        start_time = time.time()
        
        try:
            # Step 1: Extract and preprocess frames
            self.logger.info(f"Processing video: {video_file}")
            frames = self.video_processor.extract_frames(video_file)
            
            if not frames:
                raise ValueError("No frames extracted from video")
            
            # Step 2: Detect and track objects
            self.logger.info("Running object detection and tracking...")
            detections = []
            tracks = []
            
            for frame in frames:
                detection = self.detector.detect(frame)
                detections.append(detection)
                track = self.tracker.update(detection, frame)
                tracks.append(track)
            
            # Step 3: Identify QB and key events
            self.logger.info("Identifying QB and detecting key events...")
            qb_id = self.qb_identifier.identify_quarterback(tracks, play_metadata)
            
            if qb_id is None:
                self.logger.warning("Could not identify QB in this play")
                return self._create_error_result("QB identification failed")
            
            events = self.event_detector.detect_key_events(tracks, qb_id, frames)
            
            # Step 4: Calculate metrics
            self.logger.info("Calculating QB metrics...")
            metrics = self.metrics_calculator.calculate_all_metrics(
                tracks, qb_id, events, frames, play_metadata
            )
            
            # Calculate processing time
            self.last_processing_time = time.time() - start_time
            
            # Create result
            result = {
                'play_id': play_metadata.get('id', 'unknown') if play_metadata else 'unknown',
                'qb_id': qb_id,
                'qb_metrics': metrics,
                'events': events,
                'confidence_scores': self._calculate_confidence(metrics),
                'processing_time': self.last_processing_time,
                'status': 'success'
            }
            
            self.logger.info(f"Successfully processed play in {self.last_processing_time:.2f}s")
            return result
            
        except Exception as e:
            self.logger.error(f"Error processing play: {str(e)}")
            return self._create_error_result(str(e))
    
    def process_batch(self, video_files: List[str], play_metadata_list: Optional[List[Dict]] = None) -> List[Dict[str, Any]]:
        """
        Process multiple video files in batch
        
        Args:
            video_files: List of video file paths
            play_metadata_list: Optional list of metadata for each play
            
        Returns:
            List of evaluation results
        """
        results = []
        
        for i, video_file in enumerate(video_files):
            metadata = play_metadata_list[i] if play_metadata_list and i < len(play_metadata_list) else None
            result = self.process_play(video_file, metadata)
            results.append(result)
        
        return results
    
    def _calculate_confidence(self, metrics: Dict[str, Any]) -> Dict[str, float]:
        """
        Calculate confidence scores for the metrics
        
        Args:
            metrics: Dictionary of calculated metrics
            
        Returns:
            Dictionary of confidence scores
        """
        confidence_scores = {}
        
        # Simple confidence calculation based on data availability
        for metric_name, metric_value in metrics.items():
            if isinstance(metric_value, dict):
                # For complex metrics, calculate average confidence
                confidences = [v.get('confidence', 0.5) for v in metric_value.values() if isinstance(v, dict)]
                confidence_scores[metric_name] = np.mean(confidences) if confidences else 0.5
            else:
                # For simple metrics, use a default confidence
                confidence_scores[metric_name] = 0.7
        
        return confidence_scores
    
    def _create_error_result(self, error_message: str) -> Dict[str, Any]:
        """
        Create error result structure
        
        Args:
            error_message: Error description
            
        Returns:
            Error result dictionary
        """
        return {
            'play_id': 'error',
            'qb_id': None,
            'qb_metrics': {},
            'events': {},
            'confidence_scores': {},
            'processing_time': self.last_processing_time,
            'status': 'error',
            'error_message': error_message
        }
    
    def get_model_info(self) -> Dict[str, Any]:
        """
        Get information about the models and pipeline configuration
        
        Returns:
            Dictionary with model information
        """
        return {
            'detector_model': self.detector.get_model_info(),
            'tracker_model': self.tracker.get_model_info(),
            'config': self.config.get_config_dict(),
            'version': '1.0.0'
        }
