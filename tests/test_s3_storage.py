"""
Unit tests for AWS S3 storage helpers (s3_storage.py).
Hermetic and offline: mocks boto3 and environment variables so CI requires
no live AWS credentials.
"""

import os
import unittest
from unittest.mock import MagicMock, patch

from s3_storage import (
    get_s3_client,
    list_s3_keys,
    read_json_from_s3,
    upload_json_to_s3,
)

MOCK_AWS_ENV = {
    "AWS_ACCESS_KEY_ID": "test-access-key",
    "AWS_SECRET_ACCESS_KEY": "test-secret-key",
    "AWS_DEFAULT_REGION": "ap-southeast-2",
}


class TestS3Storage(unittest.TestCase):
    """Test suite for graceful S3 fallback and boto3 operations."""

    def test_fallback_when_credentials_missing(self):
        with patch.dict(os.environ, {}, clear=True):
            self.assertIsNone(get_s3_client())
            self.assertFalse(upload_json_to_s3("bucket", "key.json", {"a": 1}))
            self.assertIsNone(read_json_from_s3("bucket", "key.json"))
            self.assertEqual(list_s3_keys("bucket"), [])

    def test_upload_json_to_s3_success(self):
        mock_client = MagicMock()
        with (
            patch.dict(os.environ, MOCK_AWS_ENV, clear=True),
            patch("s3_storage.boto3.client", return_value=mock_client),
        ):
            ok = upload_json_to_s3("my-bucket", "policies.json", [{"id": 1}])

        self.assertTrue(ok)
        mock_client.put_object.assert_called_once()
        kwargs = mock_client.put_object.call_args.kwargs
        self.assertEqual(kwargs["Bucket"], "my-bucket")
        self.assertEqual(kwargs["Key"], "policies.json")
        self.assertEqual(kwargs["ContentType"], "application/json")

    def test_read_json_from_s3_success(self):
        mock_body = MagicMock()
        mock_body.read.return_value = b'[{"id": 1, "title": "SEC-401"}]'
        mock_client = MagicMock()
        mock_client.get_object.return_value = {"Body": mock_body}

        with (
            patch.dict(os.environ, MOCK_AWS_ENV, clear=True),
            patch("s3_storage.boto3.client", return_value=mock_client),
        ):
            data = read_json_from_s3("my-bucket", "policies.json")

        self.assertEqual(data, [{"id": 1, "title": "SEC-401"}])

    def test_list_s3_keys_empty_and_populated(self):
        mock_client = MagicMock()
        mock_client.list_objects_v2.side_effect = [
            {"Contents": [{"Key": "a.json"}, {"Key": "b.json"}]},
            {},
        ]

        with (
            patch.dict(os.environ, MOCK_AWS_ENV, clear=True),
            patch("s3_storage.boto3.client", return_value=mock_client),
        ):
            self.assertEqual(list_s3_keys("my-bucket"), ["a.json", "b.json"])
            self.assertEqual(list_s3_keys("my-bucket"), [])


if __name__ == "__main__":
    unittest.main()
