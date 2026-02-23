"""
S3 utilities for downloading manuscript folders from AWS S3 bucket.
"""

import os
import tempfile
import shutil
import logging
from pathlib import Path
import boto3
from botocore.exceptions import ClientError, NoCredentialsError

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Cache S3 client to avoid recreating on every call
_s3_client = None


def get_s3_client():
    """
    Initialize and return boto3 S3 client with credentials from environment.

    Returns:
        boto3.client: Configured S3 client

    Raises:
        ValueError: If required AWS credentials are missing
    """
    global _s3_client

    if _s3_client is not None:
        return _s3_client

    # Get credentials from environment
    access_key = os.environ.get("AWS_ACCESS_KEY_ID")
    secret_key = os.environ.get("AWS_SECRET_ACCESS_KEY")
    region = os.environ.get("AWS_REGION")

    if not access_key or not secret_key:
        raise ValueError("AWS_ACCESS_KEY_ID and AWS_SECRET_ACCESS_KEY must be set in environment")

    if not region:
        raise ValueError("AWS_REGION must be set in environment")

    try:
        _s3_client = boto3.client(
            's3',
            aws_access_key_id=access_key,
            aws_secret_access_key=secret_key,
            region_name=region
        )
        logger.info(f"S3 client initialized for region {region}")
        return _s3_client
    except Exception as e:
        logger.error(f"Failed to create S3 client: {e}")
        raise


def list_s3_folders(bucket, prefix):
    """
    List all folder/prefixes under the given S3 path.

    Args:
        bucket (str): S3 bucket name
        prefix (str): S3 prefix/path to list folders from

    Returns:
        list[str]: List of folder names (without full path)

    Example:
        >>> list_s3_folders('cin-mic-dpaas-prod', 'hackathon/sfida1-team3/')
        ['manuscript1/', 'manuscript2/', 'manuscript3/']
    """
    try:
        client = get_s3_client()

        # Ensure prefix ends with /
        if prefix and not prefix.endswith('/'):
            prefix += '/'

        logger.info(f"Listing folders in s3://{bucket}/{prefix}")

        # List objects with delimiter to get "folders"
        response = client.list_objects_v2(
            Bucket=bucket,
            Prefix=prefix,
            Delimiter='/'
        )

        folders = []

        # CommonPrefixes contains the "folders"
        if 'CommonPrefixes' in response:
            for prefix_info in response['CommonPrefixes']:
                full_prefix = prefix_info['Prefix']
                # Extract just the folder name (last part of path)
                folder_name = full_prefix.rstrip('/').split('/')[-1] + '/'
                folders.append(folder_name)

        folders.sort()
        logger.info(f"Found {len(folders)} folders")
        return folders

    except NoCredentialsError:
        logger.error("AWS credentials not found")
        return []
    except ClientError as e:
        logger.error(f"S3 ClientError: {e}")
        return []
    except Exception as e:
        logger.error(f"Error listing S3 folders: {e}")
        return []


def download_s3_folder_to_temp(bucket, prefix, folder_name, progress_callback=None):
    """
    Download all files from an S3 folder to a local temporary directory.

    Args:
        bucket (str): S3 bucket name
        prefix (str): Base S3 prefix
        folder_name (str): Specific folder to download
        progress_callback (callable, optional): Function to call with (current, total) progress

    Returns:
        list[str]: List of local file paths that were downloaded

    Raises:
        Exception: If download fails
    """
    try:
        client = get_s3_client()

        # Build full S3 path
        if prefix and not prefix.endswith('/'):
            prefix += '/'
        if folder_name and not folder_name.endswith('/'):
            folder_name += '/'

        s3_folder_path = prefix + folder_name

        logger.info(f"Downloading s3://{bucket}/{s3_folder_path}")

        # List all objects in the folder
        paginator = client.get_paginator('list_objects_v2')
        pages = paginator.paginate(Bucket=bucket, Prefix=s3_folder_path)

        # Collect all object keys
        objects = []
        for page in pages:
            if 'Contents' in page:
                objects.extend(page['Contents'])

        if not objects:
            logger.warning(f"No files found in s3://{bucket}/{s3_folder_path}")
            return []

        logger.info(f"Found {len(objects)} files to download")

        # Create temporary directory
        temp_dir = tempfile.mkdtemp(prefix='s3_manuscript_')
        logger.info(f"Created temp directory: {temp_dir}")

        downloaded_files = []

        for i, obj in enumerate(objects):
            key = obj['Key']

            # Skip if it's a directory marker
            if key.endswith('/'):
                continue

            # Calculate relative path (remove the s3_folder_path prefix)
            relative_path = key[len(s3_folder_path):]

            # Build local file path
            local_path = Path(temp_dir) / relative_path

            # Create parent directories if needed
            local_path.parent.mkdir(parents=True, exist_ok=True)

            # Download file
            logger.info(f"Downloading {key} to {local_path}")
            client.download_file(bucket, key, str(local_path))

            downloaded_files.append(str(local_path))

            # Call progress callback if provided
            if progress_callback:
                progress_callback(i + 1, len(objects))

        logger.info(f"Downloaded {len(downloaded_files)} files to {temp_dir}")
        return downloaded_files

    except NoCredentialsError:
        logger.error("AWS credentials not found")
        raise
    except ClientError as e:
        logger.error(f"S3 ClientError: {e}")
        raise
    except Exception as e:
        logger.error(f"Error downloading S3 folder: {e}")
        raise


def cleanup_temp_directory(temp_dir):
    """
    Safely remove temporary directory and all contents.

    Args:
        temp_dir (str): Path to temporary directory to remove
    """
    try:
        if temp_dir and Path(temp_dir).exists():
            logger.info(f"Cleaning up temp directory: {temp_dir}")
            shutil.rmtree(temp_dir, ignore_errors=True)
            logger.info(f"Temp directory cleaned up: {temp_dir}")
    except Exception as e:
        logger.warning(f"Error cleaning up temp directory {temp_dir}: {e}")
