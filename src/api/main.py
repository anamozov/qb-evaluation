"""
FastAPI application for QB evaluation system
"""

from fastapi import FastAPI, UploadFile, File, HTTPException, Depends
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
import uvicorn
import logging
import os
import tempfile
from typing import Optional, Dict, Any
from pathlib import Path

from ..core.pipeline import QBEvaluationPipeline
from ..utils.config import Config

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize FastAPI app
app = FastAPI(
    title="QB Evaluation API",
    description="AI-powered quarterback evaluation system",
    version="1.0.0"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global pipeline instance
pipeline = None


def get_pipeline() -> QBEvaluationPipeline:
    """
    Get or create pipeline instance
    
    Returns:
        QBEvaluationPipeline instance
    """
    global pipeline
    if pipeline is None:
        config_path = os.getenv("CONFIG_PATH", "config/config.yaml")
        pipeline = QBEvaluationPipeline(config_path)
    return pipeline


@app.on_event("startup")
async def startup_event():
    """
    Initialize the application on startup
    """
    logger.info("Starting QB Evaluation API...")
    try:
        # Initialize pipeline
        get_pipeline()
        logger.info("Pipeline initialized successfully")
    except Exception as e:
        logger.error(f"Failed to initialize pipeline: {str(e)}")


@app.get("/")
async def root():
    """
    Root endpoint
    """
    return {
        "message": "QB Evaluation API",
        "version": "1.0.0",
        "status": "running"
    }


@app.get("/health")
async def health_check():
    """
    Health check endpoint
    """
    try:
        pipeline = get_pipeline()
        model_info = pipeline.get_model_info()
        return {
            "status": "healthy",
            "pipeline": "initialized",
            "models": model_info
        }
    except Exception as e:
        return JSONResponse(
            status_code=500,
            content={"status": "unhealthy", "error": str(e)}
        )


@app.post("/evaluate-qb")
async def evaluate_quarterback(
    video_file: UploadFile = File(...),
    play_metadata: Optional[Dict[str, Any]] = None
):
    """
    Evaluate quarterback performance from video
    
    Args:
        video_file: Video file to analyze
        play_metadata: Optional metadata about the play
        
    Returns:
        Evaluation results
    """
    try:
        # Validate file type
        if not video_file.content_type.startswith('video/'):
            raise HTTPException(
                status_code=400,
                detail="File must be a video"
            )
        
        # Check file size
        max_size = 100 * 1024 * 1024  # 100MB
        content = await video_file.read()
        if len(content) > max_size:
            raise HTTPException(
                status_code=400,
                detail="File too large. Maximum size is 100MB"
            )
        
        # Save video to temporary file
        with tempfile.NamedTemporaryFile(delete=False, suffix='.mp4') as temp_file:
            temp_file.write(content)
            temp_file_path = temp_file.name
        
        try:
            # Process video
            pipeline = get_pipeline()
            results = pipeline.process_play(temp_file_path, play_metadata)
            
            return {
                "status": "success",
                "results": results,
                "processing_time": pipeline.last_processing_time
            }
            
        finally:
            # Clean up temporary file
            os.unlink(temp_file_path)
            
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error processing video: {str(e)}")
        raise HTTPException(
            status_code=500,
            detail=f"Error processing video: {str(e)}"
        )


@app.post("/evaluate-batch")
async def evaluate_batch(
    video_files: list[UploadFile] = File(...),
    play_metadata_list: Optional[list[Dict[str, Any]]] = None
):
    """
    Evaluate multiple videos in batch
    
    Args:
        video_files: List of video files to analyze
        play_metadata_list: Optional list of metadata for each play
        
    Returns:
        List of evaluation results
    """
    try:
        # Validate files
        for video_file in video_files:
            if not video_file.content_type.startswith('video/'):
                raise HTTPException(
                    status_code=400,
                    detail=f"File {video_file.filename} must be a video"
                )
        
        # Save videos to temporary files
        temp_files = []
        try:
            for video_file in video_files:
                content = await video_file.read()
                with tempfile.NamedTemporaryFile(delete=False, suffix='.mp4') as temp_file:
                    temp_file.write(content)
                    temp_files.append(temp_file.name)
            
            # Process videos
            pipeline = get_pipeline()
            results = pipeline.process_batch(temp_files, play_metadata_list)
            
            return {
                "status": "success",
                "results": results,
                "total_videos": len(video_files),
                "processing_time": pipeline.last_processing_time
            }
            
        finally:
            # Clean up temporary files
            for temp_file in temp_files:
                if os.path.exists(temp_file):
                    os.unlink(temp_file)
                    
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error processing batch: {str(e)}")
        raise HTTPException(
            status_code=500,
            detail=f"Error processing batch: {str(e)}"
        )


@app.get("/metrics-definitions")
async def get_metrics_definitions():
    """
    Get definitions of all QB evaluation metrics
    
    Returns:
        Dictionary of metric definitions
    """
    return {
        "ball_placement": {
            "description": "Accuracy of throw relative to intended target",
            "metrics": ["throw_distance", "accuracy_distance", "placement_grade", "is_catchable"],
            "scale": "A-D grade system"
        },
        "arm_strength": {
            "description": "Ball velocity and throwing power",
            "metrics": ["ball_speed_mph", "throw_distance_yards", "travel_time", "arm_strength_rating"],
            "scale": "Excellent, Good, Average, Below Average"
        },
        "platform": {
            "description": "QB footwork and stance stability",
            "metrics": ["platform_rating", "movement_variance", "pocket_time", "stability_score"],
            "scale": "Excellent, Good, Average, Poor"
        },
        "pressure_handling": {
            "description": "Performance under defensive pressure",
            "metrics": ["pressure_rating", "pressure_count", "pressure_score", "under_pressure"],
            "scale": "0-100 score"
        },
        "spiral_quality": {
            "description": "Ball spiral and trajectory quality",
            "metrics": ["spiral_rating", "trajectory_ratio", "spiral_score"],
            "scale": "Excellent, Good, Average, Poor"
        },
        "yac_potential": {
            "description": "Yards After Catch potential",
            "metrics": ["yac_potential", "yac_score", "min_defender_distance", "open_field_space"],
            "scale": "High, Medium, Low"
        },
        "overall_score": {
            "description": "Overall QB performance score",
            "metrics": ["overall_score", "grade", "confidence"],
            "scale": "0-100 score with A-F grade"
        }
    }


@app.get("/model-info")
async def get_model_info():
    """
    Get information about the models and pipeline
    
    Returns:
        Model information
    """
    try:
        pipeline = get_pipeline()
        return pipeline.get_model_info()
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Error getting model info: {str(e)}"
        )


@app.get("/config")
async def get_config():
    """
    Get current configuration
    
    Returns:
        Configuration dictionary
    """
    try:
        pipeline = get_pipeline()
        return pipeline.config.get_config_dict()
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Error getting config: {str(e)}"
        )


if __name__ == "__main__":
    # Run the application
    uvicorn.run(
        "src.api.main:app",
        host="0.0.0.0",
        port=8000,
        reload=True
    )
