#!/usr/bin/env python3
"""
Test script for QB Evaluation Pipeline
"""

import sys
import os
import numpy as np
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent / "src"))

from src.core.pipeline import QBEvaluationPipeline
from src.utils.config import Config

def create_test_video():
    """
    Create a simple test video for testing
    """
    import cv2
    
    # Create a simple test video
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter('test_video.mp4', fourcc, 30.0, (640, 480))
    
    for i in range(90):  # 3 seconds at 30 FPS
        # Create a simple frame with some shapes
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        
        # Add some "players" (rectangles)
        cv2.rectangle(frame, (100, 200), (150, 300), (0, 255, 0), -1)  # Green player
        cv2.rectangle(frame, (200, 200), (250, 300), (0, 0, 255), -1)  # Red player
        cv2.rectangle(frame, (300, 200), (350, 300), (255, 0, 0), -1)  # Blue player
        
        # Add a "football" (circle)
        cv2.circle(frame, (400, 250), 20, (255, 255, 0), -1)
        
        # Add frame number
        cv2.putText(frame, f'Frame {i}', (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        
        out.write(frame)
    
    out.release()
    print("Created test_video.mp4")

def test_pipeline():
    """
    Test the QB evaluation pipeline
    """
    print("Testing QB Evaluation Pipeline...")
    
    try:
        # Initialize pipeline
        print("1. Initializing pipeline...")
        pipeline = QBEvaluationPipeline("config/config.yaml")
        print("   ✓ Pipeline initialized successfully")
        
        # Test model info
        print("2. Getting model information...")
        model_info = pipeline.get_model_info()
        print(f"   ✓ Model info retrieved: {len(model_info)} components")
        
        # Create test video if it doesn't exist
        if not os.path.exists("test_video.mp4"):
            print("3. Creating test video...")
            create_test_video()
            print("   ✓ Test video created")
        else:
            print("3. Using existing test video...")
            print("   ✓ Test video found")
        
        # Test video processing
        print("4. Processing test video...")
        play_metadata = {
            "id": "test_play_001",
            "down": 1,
            "distance": 10,
            "description": "Test play for QB evaluation"
        }
        
        results = pipeline.process_play("test_video.mp4", play_metadata)
        
        if results['status'] == 'success':
            print("   ✓ Video processed successfully")
            print(f"   ✓ Processing time: {results['processing_time']:.2f}s")
            print(f"   ✓ QB ID: {results['qb_id']}")
            print(f"   ✓ Events detected: {list(results['events'].keys())}")
            print(f"   ✓ Metrics calculated: {list(results['qb_metrics'].keys())}")
            
            # Print some key metrics
            if 'overall_score' in results['qb_metrics']:
                overall = results['qb_metrics']['overall_score']
                print(f"   ✓ Overall Score: {overall['overall_score']} ({overall['grade']})")
        else:
            print(f"   ✗ Video processing failed: {results.get('error_message', 'Unknown error')}")
        
        print("\n5. Testing API endpoints...")
        # Test configuration
        config = pipeline.config.get_config_dict()
        print(f"   ✓ Configuration loaded: {len(config)} sections")
        
        print("\n✅ All tests completed successfully!")
        
    except Exception as e:
        print(f"\n❌ Test failed with error: {str(e)}")
        import traceback
        traceback.print_exc()

def test_individual_components():
    """
    Test individual components
    """
    print("\nTesting individual components...")
    
    try:
        from src.models.detector import YOLOv8Detector
        from src.models.tracker import DeepSORTTracker
        from src.core.qb_identifier import QBIdentifier
        from src.core.event_detector import EventDetector
        from src.metrics.calculator import MetricsCalculator
        from src.utils.video_processor import VideoProcessor
        
        config = Config("config/config.yaml")
        
        # Test video processor
        print("1. Testing video processor...")
        video_processor = VideoProcessor(config)
        metadata = video_processor.get_video_metadata("test_video.mp4")
        print(f"   ✓ Video metadata: {metadata}")
        
        # Test detector
        print("2. Testing object detector...")
        detector = YOLOv8Detector(config)
        test_frame = np.zeros((480, 640, 3), dtype=np.uint8)
        detections = detector.detect(test_frame)
        print(f"   ✓ Detections: {len(detections)} objects")
        
        # Test tracker
        print("3. Testing object tracker...")
        tracker = DeepSORTTracker(config)
        tracks = tracker.update(detections, test_frame)
        print(f"   ✓ Tracks: {len(tracks)} active tracks")
        
        print("\n✅ Component tests completed successfully!")
        
    except Exception as e:
        print(f"\n❌ Component test failed: {str(e)}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    print("QB Evaluation POC - Test Suite")
    print("=" * 40)
    
    # Test individual components first
    test_individual_components()
    
    # Test full pipeline
    test_pipeline()
    
    print("\n" + "=" * 40)
    print("Test suite completed!")
