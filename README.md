# QB Evaluation POC - Code Structure

## Overview
This repository contains a proof-of-concept AI system for evaluating quarterback performance from video footage. The system processes labeled video data to generate insights on quarterback decision-making, throwing mechanics, and situational awareness.

## Project Structure

```
qb-evaluation/
├── src/                          # Source code
│   ├── __init__.py
│   ├── core/                     # Core processing modules
│   │   ├── __init__.py
│   │   ├── pipeline.py          # Main QB evaluation pipeline
│   │   ├── qb_identifier.py     # QB identification logic
│   │   └── event_detector.py    # Key event detection
│   ├── models/                   # ML models and detection
│   │   ├── __init__.py
│   │   ├── detector.py          # Object detection (YOLOv8)
│   │   └── tracker.py           # Multi-object tracking (DeepSORT)
│   ├── metrics/                  # Metrics calculation
│   │   ├── __init__.py
│   │   └── calculator.py        # QB performance metrics
│   ├── api/                      # API interface
│   │   ├── __init__.py
│   │   └── main.py              # FastAPI application
│   └── utils/                    # Utilities and helpers
│       ├── __init__.py
│       ├── config.py            # Configuration management
│       └── video_processor.py   # Video processing utilities
├── config/                       # Configuration files
│   └── config.yaml              # Main configuration
├── data/                         # Data directory
│   ├── README.md
│   ├── videos/                   # Raw video footage
│   ├── labels/                   # Labeled data
│   ├── processed/                # Preprocessed data
│   └── models/                   # Trained model artifacts
├── requirements.txt              # Python dependencies
├── Dockerfile                    # Docker configuration
├── docker-compose.yml           # Docker Compose setup
├── qb_eval_architecture.md      # Architecture documentation
└── README.md                    # This file
```

## Key Components

### 1. Core Pipeline (`src/core/pipeline.py`)
- **QBEvaluationPipeline**: Main processing pipeline
- Orchestrates the entire evaluation process
- Handles video processing, object detection, tracking, and metrics calculation

### 2. Object Detection (`src/models/detector.py`)
- **ObjectDetector**: Abstract base class for object detection
- **YOLOv8Detector**: YOLOv8-based implementation
- Detects players, football, yard lines, and goal posts

### 3. Multi-Object Tracking (`src/models/tracker.py`)
- **MultiObjectTracker**: Abstract base class for tracking
- **DeepSORTTracker**: DeepSORT-based implementation
- Maintains consistent object IDs across frames

### 4. QB Identification (`src/core/qb_identifier.py`)
- **QBIdentifier**: Identifies the quarterback using multiple methods:
  - Formation analysis (primary)
  - Ball interaction analysis (secondary)
  - Jersey number recognition (fallback)

### 5. Event Detection (`src/core/event_detector.py`)
- **EventDetector**: Detects key events:
  - Snap moment
  - Throw release
  - Ball catch/reception
  - Pressure events

### 6. Metrics Calculation (`src/metrics/calculator.py`)
- **MetricsCalculator**: Calculates QB performance metrics:
  - Ball placement & accuracy
  - Arm strength & ball speed
  - Platform & footwork
  - Pressure handling
  - Spiral quality
  - YAC potential
  - Overall performance score

### 7. API Interface (`src/api/main.py`)
- **FastAPI Application**: RESTful API endpoints
- Video upload and processing
- Batch processing capabilities
- Metrics definitions and model info

## Installation

### Using Docker (Recommended)

1. **Clone the repository:**
   ```bash
   git clone <repository-url>
   cd qb-evaluation
   ```

2. **Build and run with Docker Compose:**
   ```bash
   docker-compose up --build
   ```

3. **Access the API:**
   - API: http://localhost:8000
   - Documentation: http://localhost:8000/docs

### Manual Installation

1. **Create virtual environment:**
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Run the application:**
   ```bash
   uvicorn src.api.main:app --host 0.0.0.0 --port 8000
   ```

## Usage

### API Endpoints

#### 1. Evaluate Single Video
```bash
curl -X POST "http://localhost:8000/evaluate-qb" \
  -H "Content-Type: multipart/form-data" \
  -F "video_file=@path/to/video.mp4" \
  -F 'play_metadata={"id": "play_001", "down": 1, "distance": 10}'
```

#### 2. Evaluate Batch of Videos
```bash
curl -X POST "http://localhost:8000/evaluate-batch" \
  -H "Content-Type: multipart/form-data" \
  -F "video_files=@video1.mp4" \
  -F "video_files=@video2.mp4"
```

#### 3. Get Metrics Definitions
```bash
curl -X GET "http://localhost:8000/metrics-definitions"
```

#### 4. Health Check
```bash
curl -X GET "http://localhost:8000/health"
```

### Python Usage

```python
from src.core.pipeline import QBEvaluationPipeline

# Initialize pipeline
pipeline = QBEvaluationPipeline("config/config.yaml")

# Process a single play
results = pipeline.process_play("path/to/video.mp4", {
    "id": "play_001",
    "down": 1,
    "distance": 10
})

# Process multiple plays
video_files = ["video1.mp4", "video2.mp4"]
results = pipeline.process_batch(video_files)
```

## Configuration

The system is configured via `config/config.yaml`. Key configuration options:

- **Model Settings**: Detector and tracker parameters
- **Video Processing**: FPS, resolution, frame extraction
- **QB Detection**: Formation analysis, ball interaction, OCR
- **Metrics**: Thresholds and calculation parameters
- **API**: Host, port, file size limits

## Metrics

The system calculates the following QB performance metrics:

1. **Ball Placement**: Accuracy relative to intended target
2. **Arm Strength**: Ball velocity and throwing power
3. **Platform**: Footwork and stance stability
4. **Pressure Handling**: Performance under defensive pressure
5. **Spiral Quality**: Ball spiral and trajectory quality
6. **YAC Potential**: Yards After Catch potential
7. **Overall Score**: Weighted combination of all metrics

## Development

### Code Style
- Follow PEP 8 guidelines
- Use type hints
- Document functions and classes
- Write unit tests for new features

### Testing
```bash
pytest tests/
```

### Linting
```bash
flake8 src/
black src/
```

## Data Requirements

- **Video Format**: MP4, AVI, or other OpenCV-supported formats
- **Resolution**: Recommended 1280x720 or higher
- **Frame Rate**: 30 FPS recommended
- **Duration**: Individual plays (typically 5-15 seconds)

## Performance

- **Processing Time**: ~2-5 seconds per play (depending on video length)
- **Memory Usage**: ~2-4 GB RAM
- **GPU**: Optional but recommended for faster processing
- **Scalability**: Supports batch processing and concurrent requests

## Troubleshooting

### Common Issues

1. **Model Loading Errors**: Ensure model weights are available
2. **Video Processing Errors**: Check video format and file size
3. **Memory Issues**: Reduce batch size or video resolution
4. **API Errors**: Check configuration and dependencies

### Logs

Check application logs for detailed error information:
```bash
docker-compose logs qb-evaluation
```

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests
5. Submit a pull request

## License

[Add your license information here]

## Support

For questions or issues, please contact [your contact information] or create an issue in the repository.
