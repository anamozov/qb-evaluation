"""
Multi-object tracking module for QB evaluation
"""

import numpy as np
from typing import List, Dict, Tuple, Optional
import logging
from abc import ABC, abstractmethod

logger = logging.getLogger(__name__)


class Track:
    """
    Represents a tracked object
    """
    
    def __init__(self, track_id: int, detection, frame_id: int):
        """
        Initialize track
        
        Args:
            track_id: Unique track identifier
            detection: Initial detection
            frame_id: Frame number where track was created
        """
        self.track_id = track_id
        self.class_id = detection.class_id
        self.class_name = detection.class_name
        self.detections = [detection]
        self.frame_ids = [frame_id]
        self.active = True
        self.age = 1
        self.hits = 1
        self.time_since_update = 0
        
        # Position history
        self.positions = [(detection.center_x, detection.center_y)]
        self.velocities = []
        
    def update(self, detection, frame_id: int):
        """
        Update track with new detection
        
        Args:
            detection: New detection
            frame_id: Current frame number
        """
        self.detections.append(detection)
        self.frame_ids.append(frame_id)
        self.hits += 1
        self.time_since_update = 0
        
        # Update position history
        old_pos = self.positions[-1]
        new_pos = (detection.center_x, detection.center_y)
        self.positions.append(new_pos)
        
        # Calculate velocity
        if len(self.positions) > 1:
            velocity = (
                new_pos[0] - old_pos[0],
                new_pos[1] - old_pos[1]
            )
            self.velocities.append(velocity)
        
        # Keep only recent history
        if len(self.positions) > 10:
            self.positions = self.positions[-10:]
        if len(self.velocities) > 10:
            self.velocities = self.velocities[-10:]
    
    def predict_next_position(self) -> Tuple[float, float]:
        """
        Predict next position based on velocity history
        
        Returns:
            Predicted (x, y) position
        """
        if not self.velocities:
            return self.positions[-1]
        
        # Simple linear prediction
        avg_velocity = np.mean(self.velocities[-3:], axis=0) if len(self.velocities) >= 3 else self.velocities[-1]
        last_pos = self.positions[-1]
        
        return (
            last_pos[0] + avg_velocity[0],
            last_pos[1] + avg_velocity[1]
        )
    
    def get_current_detection(self):
        """
        Get the most recent detection
        
        Returns:
            Most recent detection
        """
        return self.detections[-1] if self.detections else None
    
    def get_trajectory(self) -> List[Tuple[float, float]]:
        """
        Get position trajectory
        
        Returns:
            List of (x, y) positions
        """
        return self.positions.copy()
    
    def to_dict(self) -> Dict:
        """
        Convert track to dictionary
        
        Returns:
            Dictionary representation
        """
        return {
            'track_id': self.track_id,
            'class_id': self.class_id,
            'class_name': self.class_name,
            'active': self.active,
            'age': self.age,
            'hits': self.hits,
            'time_since_update': self.time_since_update,
            'current_position': self.positions[-1] if self.positions else None,
            'trajectory': self.positions
        }


class MultiObjectTracker(ABC):
    """
    Abstract base class for multi-object trackers
    """
    
    def __init__(self, config):
        """
        Initialize tracker
        
        Args:
            config: Configuration object
        """
        self.config = config
        self.tracks = {}
        self.next_track_id = 1
        self.max_disappeared = 30  # frames
        self.min_hits = 3
        
    @abstractmethod
    def update(self, detections: List, frame: np.ndarray) -> List[Track]:
        """
        Update tracks with new detections
        
        Args:
            detections: List of detections from current frame
            frame: Current frame
            
        Returns:
            List of active tracks
        """
        pass
    
    def _calculate_distance(self, pos1: Tuple[float, float], pos2: Tuple[float, float]) -> float:
        """
        Calculate Euclidean distance between two positions
        
        Args:
            pos1: First position (x, y)
            pos2: Second position (x, y)
            
        Returns:
            Distance
        """
        return np.sqrt((pos1[0] - pos2[0])**2 + (pos1[1] - pos2[1])**2)
    
    def _associate_detections_to_tracks(self, detections: List, tracks: List[Track]) -> Tuple[List, List]:
        """
        Associate detections to existing tracks
        
        Args:
            detections: List of detections
            tracks: List of active tracks
            
        Returns:
            Tuple of (matched_pairs, unmatched_detections, unmatched_tracks)
        """
        if not detections or not tracks:
            return [], detections, tracks
        
        # Calculate distance matrix
        distance_matrix = np.zeros((len(detections), len(tracks)))
        
        for i, detection in enumerate(detections):
            for j, track in enumerate(tracks):
                if track.positions:
                    distance = self._calculate_distance(
                        (detection.center_x, detection.center_y),
                        track.positions[-1]
                    )
                    distance_matrix[i, j] = distance
        
        # Simple greedy assignment
        matched_pairs = []
        unmatched_detections = list(range(len(detections)))
        unmatched_tracks = list(range(len(tracks)))
        
        # Sort by distance
        indices = np.unravel_index(np.argsort(distance_matrix.ravel()), distance_matrix.shape)
        
        for i, j in zip(indices[0], indices[1]):
            if i in unmatched_detections and j in unmatched_tracks:
                # Check if distance is reasonable (threshold)
                if distance_matrix[i, j] < 100:  # pixels
                    matched_pairs.append((i, j))
                    unmatched_detections.remove(i)
                    unmatched_tracks.remove(j)
        
        return matched_pairs, unmatched_detections, unmatched_tracks
    
    def get_model_info(self) -> Dict:
        """
        Get information about the tracker
        
        Returns:
            Dictionary with tracker information
        """
        return {
            'type': 'abstract_tracker',
            'max_disappeared': self.max_disappeared,
            'min_hits': self.min_hits,
            'active_tracks': len([t for t in self.tracks.values() if t.active])
        }


class DeepSORTTracker(MultiObjectTracker):
    """
    DeepSORT-based multi-object tracker
    """
    
    def __init__(self, config):
        """
        Initialize DeepSORT tracker
        
        Args:
            config: Configuration object
        """
        super().__init__(config)
        self.max_cosine_distance = config.get('model.tracker.max_cosine_distance', 0.2)
        self.nn_budget = config.get('model.tracker.nn_budget', 100)
        
        # Initialize DeepSORT components (placeholder)
        self.encoder = None  # Would be initialized with actual DeepSORT encoder
        self.tracker = None  # Would be initialized with actual DeepSORT tracker
        
    def update(self, detections: List, frame: np.ndarray) -> List[Track]:
        """
        Update tracks using DeepSORT
        
        Args:
            detections: List of detections from current frame
            frame: Current frame
            
        Returns:
            List of active tracks
        """
        try:
            # Convert detections to DeepSORT format
            detection_boxes = []
            detection_scores = []
            detection_features = []
            
            for detection in detections:
                detection_boxes.append(detection.bbox)
                detection_scores.append(detection.confidence)
                # Extract features (placeholder)
                detection_features.append(self._extract_features(detection, frame))
            
            # Update tracker
            if self.tracker is None:
                # Initialize tracker on first frame
                self._initialize_tracker()
            
            # For now, use simple tracking logic
            tracks = self._simple_tracking_update(detections, frame)
            
            return tracks
            
        except Exception as e:
            logger.error(f"Error in DeepSORT tracking: {str(e)}")
            return []
    
    def _extract_features(self, detection, frame: np.ndarray) -> np.ndarray:
        """
        Extract features for DeepSORT (placeholder)
        
        Args:
            detection: Detection object
            frame: Current frame
            
        Returns:
            Feature vector
        """
        # This would typically use a CNN to extract appearance features
        # For now, return a simple feature vector
        return np.random.rand(128)  # Placeholder 128-dim feature vector
    
    def _initialize_tracker(self):
        """
        Initialize DeepSORT tracker (placeholder)
        """
        logger.info("Initializing DeepSORT tracker")
        # self.tracker = DeepSort(...)
        pass
    
    def _simple_tracking_update(self, detections: List, frame: np.ndarray) -> List[Track]:
        """
        Simple tracking update (fallback when DeepSORT is not available)
        
        Args:
            detections: List of detections
            frame: Current frame
            
        Returns:
            List of active tracks
        """
        active_tracks = [track for track in self.tracks.values() if track.active]
        
        # Associate detections to tracks
        matched_pairs, unmatched_detections, unmatched_tracks = self._associate_detections_to_tracks(
            detections, active_tracks
        )
        
        # Update matched tracks
        for det_idx, track_idx in matched_pairs:
            track = active_tracks[track_idx]
            track.update(detections[det_idx], len(track.frame_ids))
        
        # Create new tracks for unmatched detections
        for det_idx in unmatched_detections:
            track_id = self.next_track_id
            self.next_track_id += 1
            
            track = Track(track_id, detections[det_idx], len(track.frame_ids))
            self.tracks[track_id] = track
        
        # Mark unmatched tracks as potentially lost
        for track_idx in unmatched_tracks:
            track = active_tracks[track_idx]
            track.time_since_update += 1
            
            if track.time_since_update > self.max_disappeared:
                track.active = False
        
        # Age all tracks
        for track in self.tracks.values():
            if track.active:
                track.age += 1
        
        # Return active tracks
        return [track for track in self.tracks.values() if track.active]
    
    def get_model_info(self) -> Dict:
        """
        Get information about the DeepSORT tracker
        
        Returns:
            Dictionary with tracker information
        """
        info = super().get_model_info()
        info.update({
            'type': 'deepsort',
            'max_cosine_distance': self.max_cosine_distance,
            'nn_budget': self.nn_budget
        })
        return info
