#!/usr/bin/env python3
"""
Entry point: run_preprocessing.py
Malayalam Lip-Reading Dataset Preprocessing Pipeline.

Usage:
    conda activate lipreading
    python run_preprocessing.py

Or with custom paths:
    python run_preprocessing.py \
        --videos-dir /path/to/videos \
        --transcripts-dir /path/to/transcripts \
        --whisperx-dir /path/to/whisperx \
        --output-dir /path/to/output

Resume:
    Simply re-run the same command. Completed videos are skipped automatically.
"""

import argparse
import logging
import sys
from pathlib import Path

# Add current directory to path for module imports
sys.path.insert(0, str(Path(__file__).parent))

from pipeline import PreprocessingPipeline


def setup_logging(log_file: Path):
    """
    Configure logging to both console and file.

    Args:
        log_file: Path to the log file.
    """
    log_file.parent.mkdir(parents=True, exist_ok=True)

    # Create formatters
    file_formatter = logging.Formatter(
        '%(asctime)s | %(levelname)-8s | %(name)s | %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    console_formatter = logging.Formatter(
        '%(asctime)s | %(levelname)-8s | %(message)s',
        datefmt='%H:%M:%S'
    )

    # File handler — captures everything (DEBUG level)
    file_handler = logging.FileHandler(log_file, encoding='utf-8')
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(file_formatter)

    # Console handler — INFO level
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(logging.INFO)
    console_handler.setFormatter(console_formatter)

    # Root logger configuration
    root_logger = logging.getLogger()
    root_logger.setLevel(logging.DEBUG)
    root_logger.addHandler(file_handler)
    root_logger.addHandler(console_handler)


def parse_args():
    """Parse command-line arguments."""
    # Default paths relative to the project root
    project_root = Path(__file__).parent.parent.parent  # src/dataset_processing -> project root

    parser = argparse.ArgumentParser(
        description='Malayalam Lip-Reading Dataset Preprocessing Pipeline',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        '--videos-dir',
        type=Path,
        default=project_root / 'Raw Dataset' / 'videos',
        help='Directory containing raw video files (default: Raw Dataset/videos/)',
    )
    parser.add_argument(
        '--transcripts-dir',
        type=Path,
        default=project_root / 'Raw Dataset' / 'transcripts',
        help='Directory containing JSON3 transcript files (default: Raw Dataset/transcripts/)',
    )
    parser.add_argument(
        '--whisperx-dir',
        type=Path,
        default=project_root / 'Raw Dataset' / 'whisper_transcript',
        help='Directory containing WhisperX JSON files (default: Raw Dataset/whisper_transcript/)',
    )
    parser.add_argument(
        '--output-dir',
        type=Path,
        default=project_root / 'Preprocessed Dataset',
        help='Output directory for preprocessed .pt files (default: Preprocessed Dataset/)',
    )
    parser.add_argument(
        '--log-dir',
        type=Path,
        default=None,
        help='Directory for log files (default: same as output-dir)',
    )
    return parser.parse_args()


def main():
    args = parse_args()

    # Determine log directory
    log_dir = args.log_dir or args.output_dir

    # Setup logging
    log_file = Path(log_dir) / 'preprocessing.log'
    setup_logging(log_file)

    logger = logging.getLogger(__name__)
    logger.info("=" * 60)
    logger.info("Malayalam Lip-Reading Preprocessing Pipeline")
    logger.info("=" * 60)
    logger.info(f"Videos dir     : {args.videos_dir}")
    logger.info(f"Transcripts dir: {args.transcripts_dir}")
    logger.info(f"WhisperX dir   : {args.whisperx_dir}")
    logger.info(f"Output dir     : {args.output_dir}")
    logger.info(f"Log file       : {log_file}")
    logger.info("=" * 60)

    # Validate input directories
    if not args.videos_dir.is_dir():
        logger.error(f"Videos directory not found: {args.videos_dir}")
        sys.exit(1)

    if not args.transcripts_dir.is_dir():
        logger.error(f"Transcripts directory not found: {args.transcripts_dir}")
        sys.exit(1)

    # WhisperX is optional — warn if not found but continue
    whisperx_dir = args.whisperx_dir
    if whisperx_dir and not whisperx_dir.is_dir():
        logger.warning(f"WhisperX directory not found: {whisperx_dir}. "
                        f"Will use YouTube transcripts only.")
        whisperx_dir = None

    # Create and run pipeline
    pipeline = PreprocessingPipeline(
        videos_dir=args.videos_dir,
        transcripts_dir=args.transcripts_dir,
        output_dir=args.output_dir,
        whisperx_dir=whisperx_dir,
        log_dir=log_dir,
    )

    try:
        pipeline.run()
    except KeyboardInterrupt:
        logger.info("\nInterrupted by user. Progress has been saved. "
                    "Re-run to resume from where you left off.")
        sys.exit(0)
    except Exception as e:
        logger.error(f"Pipeline failed: {e}", exc_info=True)
        sys.exit(1)


if __name__ == '__main__':
    main()
