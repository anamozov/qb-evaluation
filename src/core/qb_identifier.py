"""
QB identification module for QB evaluation
"""

import numpy as np
from typing import List, Dict, Optional, Tuple
import logging
from ..models.tracker import Track

logger = logging.getLogger(__name__)


class QBIdentifier:
    """
    Identifies the quarterback in tracked objects
    """
    
    def __init__(self, config):
        """
        Initialize QB identifier
        
        Args:
            config: Configuration object
        """
        self.config = config
        self.formation_analysis = config.get('qb_detection.formation_analysis', True)
        self.ball_interaction = config.get('qb_detection.ball_interaction', True)
        self.jersey_number_ocr = config.get('qb_detection.jersey_number_ocr', False)
        self.snap_position_threshold = config.get('qb_detection.snap_position_threshold', 2.0)
        
    def identify_quarterback(self, tracks: List[List[Track]], play_metadata: Optional[Dict] = None) -> Optional[int]:
        """
        Identify the quarterback from tracked objects
        
        Args:
            tracks: List of track lists for each frame
            play_metadata: Optional metadata about the play
            
        Returns:
            Track ID of the quarterback, or None if not found
        """
        try:
            if not tracks or not tracks[0]:
                logger.warning("No tracks available for QB identification")
                return None
            
            # Method 1: Formation Analysis (Primary)
            if self.formation_analysis:
                qb_id = self._identify_by_formation(tracks, play_metadata)
                if qb_id is not None:
                    logger.info(f"QB identified by formation analysis: Track ID {qb_id}")
                    return qb_id
            
            # Method 2: Ball Interaction Analysis (Secondary)
            if self.ball_interaction:
                qb_id = self._identify_by_ball_interaction(tracks)
                if qb_id is not None:
                    logger.info(f"QB identified by ball interaction: Track ID {qb_id}")
                    return qb_id
            
            # Method 3: Jersey Number Recognition (Fallback)
            if self.jersey_number_ocr:
                qb_id = self._identify_by_jersey_number(tracks, play_metadata)
                if qb_id is not None:
                    logger.info(f"QB identified by jersey number: Track ID {qb_id}")
                    return qb_id
            
            logger.warning("Could not identify QB using any method")
            return None
            
        except Exception as e:
            logger.error(f"Error in QB identification: {str(e)}")
            return None
    
    def _identify_by_formation(self, tracks: List[List[Track]], play_metadata: Optional[Dict] = None) -> Optional[int]:
        """
        Identify QB based on formation positioning
        
        Args:
            tracks: List of track lists for each frame
            play_metadata: Optional metadata about the play
            
        Returns:
            Track ID of the quarterback, or None if not found
        """
        try:
            # Get first frame tracks (snap formation)
            first_frame_tracks = tracks[0] if tracks else []
            
            if not first_frame_tracks:
                return None
            
            # Find offensive players
            offensive_players = [track for track in first_frame_tracks 
                               if track.class_name == 'player_offense']
            
            if not offensive_players:
                return None
            
            # Find snap position (center of field, behind center)
            snap_position = self._detect_snap_position(first_frame_tracks)
            
            if snap_position is None:
                return None
            
            # Find player closest to snap position
            qb_candidate = self._find_closest_player(offensive_players, snap_position)
            
            if qb_candidate is None:
                return None
            
            # Validate QB position (should be behind center)
            if self._validate_qb_position(qb_candidate, snap_position):
                return qb_candidate.track_id
            
            return None
            
        except Exception as e:
            logger.error(f"Error in formation-based QB identification: {str(e)}")
            return None
    
    def _identify_by_ball_interaction(self, tracks: List[List[Track]]) -> Optional[int]:
        """
        Identify QB based on ball interaction patterns
        
        Args:
            tracks: List of track lists for each frame
            
        Returns:
            Track ID of the quarterback, or None if not found
        """
        try:
            # Find football track
            football_tracks = []
            for frame_tracks in tracks:
                football_tracks.extend([track for track in frame_tracks 
                                      if track.class_name == 'football'])
            
            if not football_tracks:
                return None
            
            # Find player who receives the snap (first ball interaction)
            snap_frame = self._find_snap_frame(tracks)
            if snap_frame is None:
                return None
            
            # Find offensive players near ball at snap
            snap_tracks = tracks[snap_frame] if snap_frame < len(tracks) else []
            offensive_players = [track for track in snap_tracks 
                               if track.class_name == 'player_offense']
            
            if not offensive_players:
                return None
            
            # Find player closest to ball at snap
            ball_track = next((track for track in snap_tracks 
                             if track.class_name == 'football'), None)
            
            if ball_track is None:
                return None
            
            qb_candidate = self._find_closest_player(offensive_players, ball_track.positions[-1])
            
            if qb_candidate is None:
                return None
            
            # Validate through ball possession sequence
            if self._validate_ball_possession(qb_candidate, tracks, snap_frame):
                return qb_candidate.track_id
            
            return None
            
        except Exception as e:
            logger.error(f"Error in ball interaction QB identification: {str(e)}")
            return None
    
    def _identify_by_jersey_number(self, tracks: List[List[Track]], play_metadata: Optional[Dict] = None) -> Optional[int]:
        """
        Identify QB based on jersey number recognition
        
        Args:
            tracks: List of track lists for each frame
            play_metadata: Optional metadata about the play
            
        Returns:
            Track ID of the quarterback, or None if not found
        """
        try:
            # This would typically use OCR to read jersey numbers
            # For now, return None as this is a fallback method
            logger.info("Jersey number recognition not implemented")
            return None
            
        except Exception as e:
            logger.error(f"Error in jersey number QB identification: {str(e)}")
            return None
    
    def _detect_snap_position(self, tracks: List[Track]) -> Optional[Tuple[float, float]]:
        """
        Detect the snap position (center of field)
        
        Args:
            tracks: List of tracks from first frame
            
        Returns:
            Snap position (x, y) or None if not found
        """
        try:
            # Find yard lines to determine field center
            yard_lines = [track for track in tracks if track.class_name == 'yard_line']
            
            if not yard_lines:
                # Fallback: use center of frame
                if tracks:
                    positions = [track.positions[-1] for track in tracks if track.positions]
                    if positions:
                        x_coords = [pos[0] for pos in positions]
                        y_coords = [pos[1] for pos in positions]
                        return (np.mean(x_coords), np.mean(y_coords))
                return None
            
            # Use yard line positions to find center
            yard_positions = [track.positions[-1] for track in yard_lines if track.positions]
            if yard_positions:
                x_coords = [pos[0] for pos in yard_positions]
                y_coords = [pos[1] for pos in yard_positions]
                return (np.mean(x_coords), np.mean(y_coords))
            
            return None
            
        except Exception as e:
            logger.error(f"Error detecting snap position: {str(e)}")
            return None
    
    def _find_closest_player(self, players: List[Track], position: Tuple[float, float]) -> Optional[Track]:
        """
        Find player closest to given position
        
        Args:
            players: List of player tracks
            position: Target position (x, y)
            
        Returns:
            Closest player track or None
        """
        if not players:
            return None
        
        min_distance = float('inf')
        closest_player = None
        
        for player in players:
            if not player.positions:
                continue
            
            player_pos = player.positions[-1]
            distance = np.sqrt((player_pos[0] - position[0])**2 + (player_pos[1] - position[1])**2)
            
            if distance < min_distance:
                min_distance = distance
                closest_player = player
        
        return closest_player
    
    def _validate_qb_position(self, player: Track, snap_position: Tuple[float, float]) -> bool:
        """
        Validate that player is in QB position (behind center)
        
        Args:
            player: Player track to validate
            snap_position: Snap position
            
        Returns:
            True if player is in valid QB position
        """
        if not player.positions:
            return False
        
        player_pos = player.positions[-1]
        
        # QB should be behind the snap position (higher y coordinate in image coordinates)
        # and within reasonable distance
        distance = np.sqrt((player_pos[0] - snap_position[0])**2 + (player_pos[1] - snap_position[1])**2)
        
        # Check if behind snap position (assuming top-down view)
        is_behind = player_pos[1] > snap_position[1]  # Higher y = further back
        
        # Check if within reasonable distance
        is_close_enough = distance < self.snap_position_threshold * 50  # Convert yards to pixels (rough estimate)
        
        return is_behind and is_close_enough
    
    def _find_snap_frame(self, tracks: List[List[Track]]) -> Optional[int]:
        """
        Find the frame where the snap occurs
        
        Args:
            tracks: List of track lists for each frame
            
        Returns:
            Frame index of snap, or None if not found
        """
        try:
            # Look for sudden movement in ball or players
            for frame_idx, frame_tracks in enumerate(tracks):
                # Check for ball movement
                ball_tracks = [track for track in frame_tracks if track.class_name == 'football']
                if ball_tracks and len(ball_tracks[0].positions) > 1:
                    # Check if ball moved significantly
                    positions = ball_tracks[0].positions
                    if len(positions) >= 2:
                        movement = np.sqrt((positions[-1][0] - positions[-2][0])**2 + 
                                         (positions[-1][1] - positions[-2][1])**2)
                        if movement > 10:  # Significant movement threshold
                            return frame_idx
            
            return 0  # Default to first frame
            
        except Exception as e:
            logger.error(f"Error finding snap frame: {str(e)}")
            return None
    
    def _validate_ball_possession(self, player: Track, tracks: List[List[Track]], snap_frame: int) -> bool:
        """
        Validate that player has ball possession after snap
        
        Args:
            player: Player track to validate
            tracks: List of track lists for each frame
            snap_frame: Frame where snap occurs
            
        Returns:
            True if player has ball possession
        """
        try:
            # Check frames after snap for ball proximity
            check_frames = min(5, len(tracks) - snap_frame)  # Check next 5 frames
            
            for i in range(check_frames):
                frame_idx = snap_frame + i
                if frame_idx >= len(tracks):
                    break
                
                frame_tracks = tracks[frame_idx]
                ball_tracks = [track for track in frame_tracks if track.class_name == 'football']
                
                if ball_tracks and player.positions:
                    ball_pos = ball_tracks[0].positions[-1]
                    player_pos = player.positions[-1]
                    
                    distance = np.sqrt((ball_pos[0] - player_pos[0])**2 + (ball_pos[1] - player_pos[1])**2)
                    
                    if distance < 30:  # Ball is close to player
                        return True
            
            return False
            
        except Exception as e:
            logger.error(f"Error validating ball possession: {str(e)}")
            return False
