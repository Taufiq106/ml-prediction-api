"""Standalone model training script."""

import logging
import sys
from pathlib import Path

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from ml_prediction_api.config import settings
from ml_prediction_api.model import train_model

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


def main():
    """Train and save the model."""
    logger.info("=" * 50)
    logger.info("Starting model training")
    logger.info("=" * 50)

    try:
        train_model()
        logger.info("=" * 50)
        logger.info("Model training completed successfully!")
        logger.info(f"Model saved to: {settings.model_path}")
        logger.info("=" * 50)
    except Exception as e:
        logger.error(f"Training failed: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()