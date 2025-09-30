"""
Video processing utilities for QB evaluation
"""

import cv2
import numpy as np
from typing import List, Optional, Tuple
import logging
from pathlib import Path

logger = logging.getLogger(__name__)


class VideoProcessor:
    """
    Video processing utilities for frame extraction and preprocessing
    """
    
    def __init__(self, config):
        """
        Initialize video processor
        
        Args:
            config: Configuration object
        """
        self.config = config
        self.target_fps = config.get('video.fps', 30)
        self.target_resolution = config.get('video.target_resolution', [1280, 720])
        self.frame_extraction = config.get('video.frame_extraction', True)
        
    def extract_frames(self, video_path: str) -> List[np.ndarray]:
        """
        Extract frames from video file
        
        Args:
            video_path: Path to video file
            
        Returns:
            List of frames as numpy arrays
        """
        try:
            cap = cv2.VideoCapture(video_path)
            
            if not cap.isOpened():
                logger.error(f"Could not open video file: {video_path}")
                return []
            
            # Get video properties
            original_fps = cap.get(cv2.CAP_PROP_FPS)
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            
            logger.info(f"Video properties - FPS: {original_fps}, Total frames: {total_frames}")
            
            frames = []
            frame_count = 0
            
            # Calculate frame skip rate if needed
            frame_skip = max(1, int(original_fps / self.target_fps)) if original_fps > self.target_fps else 1
            
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                
                # Skip frames if needed to match target FPS
                if frame_count % frame_skip == 0:
                    # Resize frame if needed
                    if self.target_resolution:
                        frame = self._resize_frame(frame, self.target_resolution)
                    
                    frames.append(frame)
                
                frame_count += 1
            
            cap.release()
            logger.info(f"Extracted {len(frames)} frames from {video_path}")
            return frames
            
        except Exception as e:
            logger.error(f"Error extracting frames from {video_path}: {str(e)}")
            return []
    
    def _resize_frame(self, frame: np.ndarray, target_resolution: List[int]) -> np.ndarray:
        """
        Resize frame to target resolution
        
        Args:
            frame: Input frame
            target_resolution: Target [width, height]
            
        Returns:
            Resized frame
        """
        height, width = frame.shape[:2]
        target_width, target_height = target_resolution
        
        # Calculate scaling factors
        scale_x = target_width / width
        scale_y = target_height / height
        
        # Use the smaller scale to maintain aspect ratio
        scale = min(scale_x, scale_y)
        
        new_width = int(width * scale)
        new_height = int(height * scale)
        
        # Resize frame
        resized = cv2.resize(frame, (new_width, new_height), interpolation=cv2.INTER_LINEAR)
        
        # Pad if necessary to match exact target resolution
        if new_width != target_width or new_height != target_height:
            # Create black canvas
            canvas = np.zeros((target_height, target_width, 3), dtype=np.uint8)
            
            # Calculate position to center the resized frame
            y_offset = (target_height - new_height) // 2
            x_offset = (target_width - new_width) // 2
            
            # Place resized frame on canvas
            canvas[y_offset:y_offset+new_height, x_offset:x_offset+new_width] = resized
            return canvas
        
        return resized
    
    def preprocess_frame(self, frame: np.ndarray) -> np.ndarray:
        """
        Preprocess frame for object detection
        
        Args:
            frame: Input frame
            
        Returns:
            Preprocessed frame
        """
        # Convert to RGB if needed
        if len(frame.shape) == 3 and frame.shape[2] == 3:
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # Normalize pixel values
        frame = frame.astype(np.float32) / 255.0
        
        return frame
    
    def extract_play_segment(self, frames: List[np.ndarray], start_frame: int, end_frame: int) -> List[np.ndarray]:
        """
        Extract a specific segment of frames (e.g., a single play)
        
        Args:
            frames: List of all frames
            start_frame: Starting frame index
            end_frame: Ending frame index
            
        Returns:
            List of frames in the segment
        """
        if start_frame < 0 or end_frame >= len(frames) or start_frame >= end_frame:
            logger.warning(f"Invalid frame range: {start_frame}-{end_frame}")
            return []
        
        return frames[start_frame:end_frame+1]
    
    def get_video_metadata(self, video_path: str) -> dict:
        """
        Get metadata about video file
        
        Args:
            video_path: Path to video file
            
        Returns:
            Dictionary with video metadata
        """
        try:
            cap = cv2.VideoCapture(video_path)
            
            if not cap.isOpened():
                return {}
            
            metadata = {
                'fps': cap.get(cv2.CAP_PROP_FPS),
                'frame_count': int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
                'width': int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
                'height': int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
                'duration': cap.get(cv2.CAP_PROP_FRAME_COUNT) / cap.get(cv2.CAP_PROP_FPS)
            }
            
            cap.release()
            return metadata
            
        except Exception as e:
            logger.error(f"Error getting video metadata: {str(e)}")
            return {}
