"""
Metrics calculation engine for QB evaluation
"""

import numpy as np
from typing import List, Dict, Optional, Tuple, Any
import logging
from ..models.tracker import Track
from ..core.event_detector import Event

logger = logging.getLogger(__name__)


class MetricsCalculator:
    """
    Calculates QB performance metrics
    """
    
    def __init__(self, config):
        """
        Initialize metrics calculator
        
        Args:
            config: Configuration object
        """
        self.config = config
        self.accuracy_threshold = config.get('metrics.ball_placement.accuracy_threshold', 2.0)
        self.catchable_zone_radius = config.get('metrics.ball_placement.catchable_zone_radius', 3.0)
        self.min_throw_distance = config.get('metrics.arm_strength.min_throw_distance', 5.0)
        self.max_ball_speed = config.get('metrics.arm_strength.max_ball_speed', 60.0)
        self.pressure_radius = config.get('metrics.pressure_analysis.pressure_radius', 5.0)
        
    def calculate_all_metrics(self, tracks: List[List[Track]], qb_id: int, 
                            events: Dict[str, Event], frames: List[np.ndarray], 
                            play_metadata: Optional[Dict] = None) -> Dict[str, Any]:
        """
        Calculate all QB metrics
        
        Args:
            tracks: List of track lists for each frame
            qb_id: Track ID of the quarterback
            events: Dictionary of detected events
            frames: List of frames
            play_metadata: Optional play metadata
            
        Returns:
            Dictionary of calculated metrics
        """
        metrics = {}
        
        try:
            # Find QB track
            qb_track = self._find_track_by_id(tracks, qb_id)
            if qb_track is None:
                logger.warning(f"QB track {qb_id} not found for metrics calculation")
                return metrics
            
            # Ball Placement & Accuracy
            if 'throw' in events and 'catch' in events:
                ball_placement = self._calculate_ball_placement(tracks, events, qb_track)
                metrics['ball_placement'] = ball_placement
            
            # Arm Strength & Ball Speed
            if 'throw' in events and 'catch' in events:
                arm_strength = self._calculate_arm_strength(tracks, events, frames)
                metrics['arm_strength'] = arm_strength
            
            # Platform Analysis
            platform = self._calculate_platform_metrics(tracks, qb_track, events)
            metrics['platform'] = platform
            
            # Pressure Handling
            if 'pressure' in events:
                pressure_handling = self._calculate_pressure_handling(tracks, qb_track, events)
                metrics['pressure_handling'] = pressure_handling
            
            # Spiral Quality
            if 'throw' in events and 'catch' in events:
                spiral_quality = self._calculate_spiral_quality(tracks, events)
                metrics['spiral_quality'] = spiral_quality
            
            # YAC Potential
            if 'catch' in events:
                yac_potential = self._calculate_yac_potential(tracks, events)
                metrics['yac_potential'] = yac_potential
            
            # Overall Performance Score
            metrics['overall_score'] = self._calculate_overall_score(metrics)
            
            logger.info(f"Calculated {len(metrics)} metrics for QB {qb_id}")
            return metrics
            
        except Exception as e:
            logger.error(f"Error calculating metrics: {str(e)}")
            return metrics
    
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
    
    def _calculate_ball_placement(self, tracks: List[List[Track]], events: Dict[str, Event], 
                                qb_track: Track) -> Dict[str, Any]:
        """
        Calculate ball placement and accuracy metrics
        
        Args:
            tracks: List of track lists for each frame
            events: Dictionary of detected events
            qb_track: QB track
            
        Returns:
            Ball placement metrics
        """
        try:
            throw_event = events['throw']
            catch_event = events['catch']
            
            throw_pos = throw_event.position
            catch_pos = catch_event.position
            
            # Calculate distance from throw to catch
            throw_distance = self._calculate_distance(throw_pos, catch_pos)
            
            # Calculate accuracy (distance from intended target)
            # For now, assume intended target is the catch position
            intended_target = catch_pos
            accuracy_distance = self._calculate_distance(catch_pos, intended_target)
            
            # Determine if ball was in catchable zone
            is_catchable = accuracy_distance <= self.catchable_zone_radius
            
            # Calculate placement grade
            if accuracy_distance <= 1.0:
                placement_grade = 'A'
            elif accuracy_distance <= 2.0:
                placement_grade = 'B'
            elif accuracy_distance <= 3.0:
                placement_grade = 'C'
            else:
                placement_grade = 'D'
            
            return {
                'throw_distance': throw_distance,
                'accuracy_distance': accuracy_distance,
                'placement_grade': placement_grade,
                'is_catchable': is_catchable,
                'catchable_zone_radius': self.catchable_zone_radius,
                'confidence': 0.8
            }
            
        except Exception as e:
            logger.error(f"Error calculating ball placement: {str(e)}")
            return {'error': str(e)}
    
    def _calculate_arm_strength(self, tracks: List[List[Track]], events: Dict[str, Event], 
                              frames: List[np.ndarray]) -> Dict[str, Any]:
        """
        Calculate arm strength and ball speed metrics
        
        Args:
            tracks: List of track lists for each frame
            events: Dictionary of detected events
            frames: List of frames
            
        Returns:
            Arm strength metrics
        """
        try:
            throw_event = events['throw']
            catch_event = events['catch']
            
            throw_frame = throw_event.frame_id
            catch_frame = catch_event.frame_id
            
            # Calculate travel time
            fps = 30  # Assume 30 FPS
            travel_time = (catch_frame - throw_frame) / fps
            
            if travel_time <= 0:
                return {'error': 'Invalid travel time'}
            
            # Calculate distance
            throw_pos = throw_event.position
            catch_pos = catch_event.position
            distance = self._calculate_distance(throw_pos, catch_pos)
            
            # Convert distance from pixels to yards (rough estimate: 1 yard = 10 pixels)
            distance_yards = distance / 10
            
            # Calculate ball speed
            ball_speed_mps = distance_yards * 0.9144 / travel_time  # Convert yards to meters
            ball_speed_mph = ball_speed_mps * 2.237  # Convert m/s to mph
            
            # Calculate trajectory arc
            trajectory_arc = self._calculate_trajectory_arc(throw_pos, catch_pos)
            
            # Rate arm strength
            if ball_speed_mph >= 50:
                arm_strength_rating = 'Excellent'
            elif ball_speed_mph >= 40:
                arm_strength_rating = 'Good'
            elif ball_speed_mph >= 30:
                arm_strength_rating = 'Average'
            else:
                arm_strength_rating = 'Below Average'
            
            return {
                'ball_speed_mph': ball_speed_mph,
                'throw_distance_yards': distance_yards,
                'travel_time': travel_time,
                'trajectory_arc': trajectory_arc,
                'arm_strength_rating': arm_strength_rating,
                'confidence': 0.7
            }
            
        except Exception as e:
            logger.error(f"Error calculating arm strength: {str(e)}")
            return {'error': str(e)}
    
    def _calculate_platform_metrics(self, tracks: List[List[Track]], qb_track: Track, 
                                  events: Dict[str, Event]) -> Dict[str, Any]:
        """
        Calculate QB platform and footwork metrics
        
        Args:
            tracks: List of track lists for each frame
            qb_track: QB track
            events: Dictionary of detected events
            
        Returns:
            Platform metrics
        """
        try:
            # Analyze QB movement and stability
            if not qb_track.positions:
                return {'error': 'No QB position data'}
            
            positions = qb_track.positions
            
            # Calculate movement variance (stability indicator)
            x_coords = [pos[0] for pos in positions]
            y_coords = [pos[1] for pos in positions]
            
            x_variance = np.var(x_coords)
            y_variance = np.var(y_coords)
            total_variance = x_variance + y_variance
            
            # Calculate total movement distance
            total_movement = 0
            for i in range(1, len(positions)):
                distance = self._calculate_distance(positions[i-1], positions[i])
                total_movement += distance
            
            # Rate platform stability
            if total_variance < 100:
                platform_rating = 'Excellent'
            elif total_variance < 500:
                platform_rating = 'Good'
            elif total_variance < 1000:
                platform_rating = 'Average'
            else:
                platform_rating = 'Poor'
            
            # Calculate pocket time if snap and throw events exist
            pocket_time = None
            if 'snap' in events and 'throw' in events:
                snap_frame = events['snap'].frame_id
                throw_frame = events['throw'].frame_id
                fps = 30
                pocket_time = (throw_frame - snap_frame) / fps
            
            return {
                'platform_rating': platform_rating,
                'movement_variance': total_variance,
                'total_movement': total_movement,
                'pocket_time': pocket_time,
                'stability_score': max(0, 100 - total_variance / 10),
                'confidence': 0.6
            }
            
        except Exception as e:
            logger.error(f"Error calculating platform metrics: {str(e)}")
            return {'error': str(e)}
    
    def _calculate_pressure_handling(self, tracks: List[List[Track]], qb_track: Track, 
                                   events: Dict[str, Event]) -> Dict[str, Any]:
        """
        Calculate pressure handling metrics
        
        Args:
            tracks: List of track lists for each frame
            qb_track: QB track
            events: Dictionary of detected events
            
        Returns:
            Pressure handling metrics
        """
        try:
            pressure_event = events['pressure']
            
            pressure_count = pressure_event.metadata.get('pressure_count', 0)
            max_pressure_distance = pressure_event.metadata.get('max_pressure_distance', 0)
            
            # Rate pressure handling
            if pressure_count == 0:
                pressure_rating = 'No Pressure'
            elif pressure_count == 1:
                pressure_rating = 'Light Pressure'
            elif pressure_count == 2:
                pressure_rating = 'Moderate Pressure'
            else:
                pressure_rating = 'Heavy Pressure'
            
            # Calculate pressure score (lower is better)
            pressure_score = max(0, 100 - (pressure_count * 20) - (max_pressure_distance * 5))
            
            return {
                'pressure_rating': pressure_rating,
                'pressure_count': pressure_count,
                'max_pressure_distance': max_pressure_distance,
                'pressure_score': pressure_score,
                'under_pressure': pressure_count > 0,
                'confidence': 0.8
            }
            
        except Exception as e:
            logger.error(f"Error calculating pressure handling: {str(e)}")
            return {'error': str(e)}
    
    def _calculate_spiral_quality(self, tracks: List[List[Track]], events: Dict[str, Event]) -> Dict[str, Any]:
        """
        Calculate spiral quality metrics
        
        Args:
            tracks: List of track lists for each frame
            events: Dictionary of detected events
            
        Returns:
            Spiral quality metrics
        """
        try:
            # This is a simplified implementation
            # In practice, this would analyze the ball's rotation and trajectory
            
            throw_event = events['throw']
            catch_event = events['catch']
            
            throw_pos = throw_event.position
            catch_pos = catch_event.position
            
            # Calculate trajectory smoothness (simplified)
            distance = self._calculate_distance(throw_pos, catch_pos)
            height_diff = abs(catch_pos[1] - throw_pos[1])
            
            # Simple spiral quality based on trajectory
            trajectory_ratio = height_diff / distance if distance > 0 else 0
            
            if trajectory_ratio < 0.1:
                spiral_rating = 'Excellent'
            elif trajectory_ratio < 0.2:
                spiral_rating = 'Good'
            elif trajectory_ratio < 0.3:
                spiral_rating = 'Average'
            else:
                spiral_rating = 'Poor'
            
            return {
                'spiral_rating': spiral_rating,
                'trajectory_ratio': trajectory_ratio,
                'spiral_score': max(0, 100 - trajectory_ratio * 200),
                'confidence': 0.5  # Low confidence for simplified implementation
            }
            
        except Exception as e:
            logger.error(f"Error calculating spiral quality: {str(e)}")
            return {'error': str(e)}
    
    def _calculate_yac_potential(self, tracks: List[List[Track]], events: Dict[str, Event]) -> Dict[str, Any]:
        """
        Calculate YAC (Yards After Catch) potential
        
        Args:
            tracks: List of track lists for each frame
            events: Dictionary of detected events
            
        Returns:
            YAC potential metrics
        """
        try:
            catch_event = events['catch']
            catch_pos = catch_event.position
            
            # Find defensive players at catch time
            catch_frame = catch_event.frame_id
            if catch_frame >= len(tracks):
                return {'error': 'Invalid catch frame'}
            
            frame_tracks = tracks[catch_frame]
            defensive_players = [track for track in frame_tracks 
                               if track.class_name == 'player_defense']
            
            # Calculate open field space
            min_defender_distance = float('inf')
            for defender in defensive_players:
                if not defender.positions:
                    continue
                
                defender_pos = defender.positions[-1]
                distance = self._calculate_distance(catch_pos, defender_pos)
                min_defender_distance = min(min_defender_distance, distance)
            
            # Estimate YAC potential based on defender proximity
            if min_defender_distance > 20:  # 20 yards
                yac_potential = 'High'
                yac_score = 90
            elif min_defender_distance > 10:  # 10 yards
                yac_potential = 'Medium'
                yac_score = 60
            else:
                yac_potential = 'Low'
                yac_score = 30
            
            return {
                'yac_potential': yac_potential,
                'yac_score': yac_score,
                'min_defender_distance': min_defender_distance,
                'open_field_space': min_defender_distance,
                'confidence': 0.6
            }
            
        except Exception as e:
            logger.error(f"Error calculating YAC potential: {str(e)}")
            return {'error': str(e)}
    
    def _calculate_overall_score(self, metrics: Dict[str, Any]) -> Dict[str, Any]:
        """
        Calculate overall performance score
        
        Args:
            metrics: Dictionary of all calculated metrics
            
        Returns:
            Overall score metrics
        """
        try:
            scores = []
            weights = []
            
            # Extract scores from each metric category
            if 'ball_placement' in metrics and 'placement_grade' in metrics['ball_placement']:
                grade = metrics['ball_placement']['placement_grade']
                grade_scores = {'A': 90, 'B': 75, 'C': 60, 'D': 40}
                scores.append(grade_scores.get(grade, 50))
                weights.append(0.25)
            
            if 'arm_strength' in metrics and 'arm_strength_rating' in metrics['arm_strength']:
                rating = metrics['arm_strength']['arm_strength_rating']
                rating_scores = {'Excellent': 90, 'Good': 75, 'Average': 60, 'Below Average': 40}
                scores.append(rating_scores.get(rating, 50))
                weights.append(0.20)
            
            if 'platform' in metrics and 'stability_score' in metrics['platform']:
                scores.append(metrics['platform']['stability_score'])
                weights.append(0.20)
            
            if 'pressure_handling' in metrics and 'pressure_score' in metrics['pressure_handling']:
                scores.append(metrics['pressure_handling']['pressure_score'])
                weights.append(0.20)
            
            if 'spiral_quality' in metrics and 'spiral_score' in metrics['spiral_quality']:
                scores.append(metrics['spiral_quality']['spiral_score'])
                weights.append(0.15)
            
            if not scores:
                return {'overall_score': 0, 'grade': 'F', 'confidence': 0}
            
            # Calculate weighted average
            total_weight = sum(weights)
            if total_weight > 0:
                overall_score = sum(s * w for s, w in zip(scores, weights)) / total_weight
            else:
                overall_score = np.mean(scores)
            
            # Convert to letter grade
            if overall_score >= 90:
                grade = 'A'
            elif overall_score >= 80:
                grade = 'B'
            elif overall_score >= 70:
                grade = 'C'
            elif overall_score >= 60:
                grade = 'D'
            else:
                grade = 'F'
            
            return {
                'overall_score': round(overall_score, 1),
                'grade': grade,
                'confidence': 0.7,
                'component_scores': dict(zip(['ball_placement', 'arm_strength', 'platform', 'pressure_handling', 'spiral_quality'], scores))
            }
            
        except Exception as e:
            logger.error(f"Error calculating overall score: {str(e)}")
            return {'overall_score': 0, 'grade': 'F', 'confidence': 0}
    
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
    
    def _calculate_trajectory_arc(self, throw_pos: Tuple[float, float], catch_pos: Tuple[float, float]) -> float:
        """
        Calculate trajectory arc (simplified)
        
        Args:
            throw_pos: Throw position (x, y)
            catch_pos: Catch position (x, y)
            
        Returns:
            Trajectory arc value
        """
        # Simple calculation based on height difference
        height_diff = abs(catch_pos[1] - throw_pos[1])
        horizontal_distance = abs(catch_pos[0] - throw_pos[0])
        
        if horizontal_distance > 0:
            return height_diff / horizontal_distance
        return 0
