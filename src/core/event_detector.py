"""
Event detection module for QB evaluation
"""

import numpy as np
from typing import List, Dict, Optional, Tuple
import logging
from ..models.tracker import Track

logger = logging.getLogger(__name__)


class Event:
    """
    Represents a detected event
    """
    
    def __init__(self, event_type: str, frame_id: int, confidence: float, 
                 position: Optional[Tuple[float, float]] = None, metadata: Optional[Dict] = None):
        """
        Initialize event
        
        Args:
            event_type: Type of event (snap, throw, catch, pressure)
            frame_id: Frame where event occurred
            confidence: Confidence score for event detection
            position: Position where event occurred (x, y)
            metadata: Additional event metadata
        """
        self.event_type = event_type
        self.frame_id = frame_id
        self.confidence = confidence
        self.position = position
        self.metadata = metadata or {}
    
    def to_dict(self) -> Dict:
        """
        Convert event to dictionary
        
        Returns:
            Dictionary representation
        """
        return {
            'event_type': self.event_type,
            'frame_id': self.frame_id,
            'confidence': self.confidence,
            'position': self.position,
            'metadata': self.metadata
        }


class EventDetector:
    """
    Detects key events in QB plays
    """
    
    def __init__(self, config):
        """
        Initialize event detector
        
        Args:
            config: Configuration object
        """
        self.config = config
        self.pressure_radius = config.get('metrics.pressure_analysis.pressure_radius', 5.0)
        self.pocket_collapse_threshold = config.get('metrics.pressure_analysis.pocket_collapse_threshold', 0.7)
        
    def detect_key_events(self, tracks: List[List[Track]], qb_id: int, frames: List[np.ndarray]) -> Dict[str, Event]:
        """
        Detect key events in the play
        
        Args:
            tracks: List of track lists for each frame
            qb_id: Track ID of the quarterback
            frames: List of frames
            
        Returns:
            Dictionary of detected events
        """
        events = {}
        
        try:
            # Find QB track
            qb_track = self._find_track_by_id(tracks, qb_id)
            if qb_track is None:
                logger.warning(f"QB track {qb_id} not found")
                return events
            
            # Detect snap moment
            snap_event = self._detect_snap_moment(tracks, qb_track)
            if snap_event:
                events['snap'] = snap_event
            
            # Detect throw release
            throw_event = self._detect_throw_release(tracks, qb_track, frames)
            if throw_event:
                events['throw'] = throw_event
            
            # Detect ball catch/reception
            catch_event = self._detect_ball_catch(tracks, qb_track)
            if catch_event:
                events['catch'] = catch_event
            
            # Detect pressure events
            pressure_events = self._detect_pressure_events(tracks, qb_track)
            if pressure_events:
                events['pressure'] = pressure_events
            
            logger.info(f"Detected {len(events)} events: {list(events.keys())}")
            return events
            
        except Exception as e:
            logger.error(f"Error detecting events: {str(e)}")
            return events
    
    def _find_track_by_id(self, tracks: List[List[Track]], track_id: int) -> Optional[Track]:
        """
        Find track by ID across all frames
        
        Args:
            tracks: List of track lists for each frame
            track_id: Track ID to find
            
        Returns:
            Track with matching ID or None
        """
        for frame_tracks in tracks:
            for track in frame_tracks:
                if track.track_id == track_id:
                    return track
        return None
    
    def _detect_snap_moment(self, tracks: List[List[Track]], qb_track: Track) -> Optional[Event]:
        """
        Detect the snap moment
        
        Args:
            tracks: List of track lists for each frame
            qb_track: QB track
            
        Returns:
            Snap event or None
        """
        try:
            # Look for sudden movement in ball or QB
            for frame_idx, frame_tracks in enumerate(tracks):
                ball_tracks = [track for track in frame_tracks if track.class_name == 'football']
                
                if ball_tracks and len(ball_tracks[0].positions) > 1:
                    # Check for significant ball movement
                    positions = ball_tracks[0].positions
                    if len(positions) >= 2:
                        movement = np.sqrt((positions[-1][0] - positions[-2][0])**2 + 
                                         (positions[-1][1] - positions[-2][1])**2)
                        
                        if movement > 15:  # Significant movement threshold
                            return Event(
                                event_type='snap',
                                frame_id=frame_idx,
                                confidence=0.8,
                                position=positions[-1],
                                metadata={'movement_magnitude': movement}
                            )
            
            return None
            
        except Exception as e:
            logger.error(f"Error detecting snap moment: {str(e)}")
            return None
    
    def _detect_throw_release(self, tracks: List[List[Track]], qb_track: Track, frames: List[np.ndarray]) -> Optional[Event]:
        """
        Detect throw release point
        
        Args:
            tracks: List of track lists for each frame
            qb_track: QB track
            frames: List of frames
            
        Returns:
            Throw event or None
        """
        try:
            # Find ball track
            ball_track = None
            for frame_tracks in tracks:
                ball_candidates = [track for track in frame_tracks if track.class_name == 'football']
                if ball_candidates:
                    ball_track = ball_candidates[0]
                    break
            
            if ball_track is None:
                return None
            
            # Look for ball separation from QB
            for frame_idx in range(len(tracks)):
                if frame_idx >= len(ball_track.positions) or frame_idx >= len(qb_track.positions):
                    continue
                
                ball_pos = ball_track.positions[frame_idx]
                qb_pos = qb_track.positions[frame_idx]
                
                # Calculate distance between QB and ball
                distance = np.sqrt((ball_pos[0] - qb_pos[0])**2 + (ball_pos[1] - qb_pos[1])**2)
                
                # Check if ball is moving away from QB
                if frame_idx > 0 and frame_idx < len(ball_track.positions) - 1:
                    prev_ball_pos = ball_track.positions[frame_idx - 1]
                    next_ball_pos = ball_track.positions[frame_idx + 1]
                    
                    # Calculate movement vectors
                    qb_to_ball_prev = np.array(ball_pos) - np.array(qb_pos)
                    qb_to_ball_next = np.array(next_ball_pos) - np.array(qb_pos)
                    
                    # Check if ball is moving away from QB
                    if np.dot(qb_to_ball_next, qb_to_ball_prev) > 0:  # Moving in same direction
                        # Check for significant separation
                        if distance > 50:  # Ball is far from QB
                            return Event(
                                event_type='throw',
                                frame_id=frame_idx,
                                confidence=0.7,
                                position=ball_pos,
                                metadata={'separation_distance': distance}
                            )
            
            return None
            
        except Exception as e:
            logger.error(f"Error detecting throw release: {str(e)}")
            return None
    
    def _detect_ball_catch(self, tracks: List[List[Track]], qb_track: Track) -> Optional[Event]:
        """
        Detect ball catch/reception
        
        Args:
            tracks: List of track lists for each frame
            qb_track: QB track
            
        Returns:
            Catch event or None
        """
        try:
            # Find ball track
            ball_track = None
            for frame_tracks in tracks:
                ball_candidates = [track for track in frame_tracks if track.class_name == 'football']
                if ball_candidates:
                    ball_track = ball_candidates[0]
                    break
            
            if ball_track is None:
                return None
            
            # Look for ball near offensive players (potential receivers)
            for frame_idx, frame_tracks in enumerate(tracks):
                offensive_players = [track for track in frame_tracks 
                                   if track.class_name == 'player_offense' and track.track_id != qb_track.track_id]
                
                if not offensive_players or frame_idx >= len(ball_track.positions):
                    continue
                
                ball_pos = ball_track.positions[frame_idx]
                
                # Check if ball is close to any offensive player
                for player in offensive_players:
                    if not player.positions:
                        continue
                    
                    player_pos = player.positions[-1]
                    distance = np.sqrt((ball_pos[0] - player_pos[0])**2 + (ball_pos[1] - player_pos[1])**2)
                    
                    if distance < 30:  # Ball is close to player
                        return Event(
                            event_type='catch',
                            frame_id=frame_idx,
                            confidence=0.6,
                            position=ball_pos,
                            metadata={'receiver_id': player.track_id, 'catch_distance': distance}
                        )
            
            return None
            
        except Exception as e:
            logger.error(f"Error detecting ball catch: {str(e)}")
            return None
    
    def _detect_pressure_events(self, tracks: List[List[Track]], qb_track: Track) -> Optional[Event]:
        """
        Detect pressure events on QB
        
        Args:
            tracks: List of track lists for each frame
            qb_track: QB track
            
        Returns:
            Pressure event or None
        """
        try:
            # Look for defensive players near QB
            for frame_idx, frame_tracks in enumerate(tracks):
                if frame_idx >= len(qb_track.positions):
                    continue
                
                qb_pos = qb_track.positions[frame_idx]
                defensive_players = [track for track in frame_tracks 
                                   if track.class_name == 'player_defense']
                
                pressure_players = []
                for player in defensive_players:
                    if not player.positions:
                        continue
                    
                    player_pos = player.positions[-1]
                    distance = np.sqrt((qb_pos[0] - player_pos[0])**2 + (qb_pos[1] - player_pos[1])**2)
                    
                    # Convert distance to yards (rough estimate: 1 yard = 10 pixels)
                    distance_yards = distance / 10
                    
                    if distance_yards < self.pressure_radius:
                        pressure_players.append({
                            'player_id': player.track_id,
                            'distance': distance_yards
                        })
                
                if pressure_players:
                    return Event(
                        event_type='pressure',
                        frame_id=frame_idx,
                        confidence=0.8,
                        position=qb_pos,
                        metadata={
                            'pressure_players': pressure_players,
                            'pressure_count': len(pressure_players),
                            'max_pressure_distance': max(p['distance'] for p in pressure_players)
                        }
                    )
            
            return None
            
        except Exception as e:
            logger.error(f"Error detecting pressure events: {str(e)}")
            return None
