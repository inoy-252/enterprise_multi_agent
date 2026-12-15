"""
AWS S3 Storage Helper for Enterprise Multi-Agent System.
Provides graceful fallback when AWS credentials are not configured,
and clean JSON upload/download/listing helpers via boto3.
"""

import json
import logging
import os
from typing import Any

import boto3
from botocore.exceptions import BotoCoreError, ClientError
from dotenv import load_dotenv

load_dotenv()

logger = logging.getLogger(__name__)


def get_s3_client() -> Any | None:
    """Returns a boto3 s3 client if AWS credentials exist, else None."""
    access_key = os.getenv("AWS_ACCESS_KEY_ID")
    secret_key = os.getenv("AWS_SECRET_ACCESS_KEY")
    region = os.getenv("AWS_DEFAULT_REGION", "ap-south-1")

    if not access_key or not secret_key:
        logger.info("AWS credentials not detected. S3 cloud storage disabled.")
        return None
    return boto3.client("s3", region_name=region)


def upload_json_to_s3(bucket: str, key: str, data: Any) -> bool:
    """Serializes python data to JSON  and uploads it to an s3 bucket."""
    client = get_s3_client()
    if client is None:
        return False
    try:
        payload = json.dumps(data, indent=2)
        client.put_object(
            Bucket=bucket,
            Key=key,
            Body=payload.encode("utf-8"),
            ContentType="application/json",
        )
        return True
    except (BotoCoreError, ClientError) as e:
        logger.warning(f"Failed to upload s3://{bucket}/{key}: {e}")
        return False


def read_json_from_s3(bucket: str, key: str) -> Any | None:
    """Downloads a JSON file from S3 and parses it back into Python data."""
    client = get_s3_client()
    if client is None:
        return None

    try:
        response = client.get_object(Bucket=bucket, Key=key)
        raw_bytes = response["Body"].read()
        return json.loads(raw_bytes.decode("utf-8"))
    except (BotoCoreError, ClientError) as e:
        logger.warning(f"Failed to read s3://{bucket}/{key}: {e}")
        return None


def list_s3_keys(bucket: str, prefix: str = "") -> list[str]:
    """Lists all object keys (filenames) stored inside an S3 bucket."""
    client = get_s3_client()
    if client is None:
        return []
    try:
        response = client.list_objects_v2(Bucket=bucket, Prefix=prefix)
        contents = response.get("Contents", [])
        return [item["Key"] for item in contents]
    except (BotoCoreError, ClientError) as e:
        logger.warning(f"Failed to list s3://{bucket}/{prefix}: {e}")
        return []
