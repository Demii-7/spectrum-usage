"""Where runs, results, and weights are stored: a folder, or an S3 bucket.

By default, everything goes to ``work/storage/<bucket>/`` in the repository. Set ``SPECTRUM_STORAGE_DIR`` to use another folder. On a
cluster, it must be a folder that all nodes share.

To use an S3-compatible bucket instead, set ``SPECTRUM_S3_ENDPOINT_URL``, ``SPECTRUM_AWS_ACCESS_KEY_ID``, and
``SPECTRUM_AWS_SECRET_ACCESS_KEY`` on each node. ``SPECTRUM_S3_BUCKET`` is the bucket name (default ``spectrum``).
"""

from __future__ import annotations

from datetime import datetime, timezone
import io
import os
from pathlib import Path
import shutil
import tempfile
from types import SimpleNamespace
from typing import Any

from benchmark.paths import WORK_DIR


class ObjectNotFound(Exception):
    """The requested key does not exist in the storage folder."""


class FolderStorage:
    """The part of the S3 client interface that this code uses, on a folder: key ``a/b.json`` is the file ``<root>/<bucket>/a/b.json``."""

    exceptions = SimpleNamespace(ClientError=ObjectNotFound, NoSuchKey=ObjectNotFound)

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root).resolve()

    def _path(self, bucket: str, key: str) -> Path:
        base = self.root / bucket
        path = (base / key).resolve()
        if path == base or not path.is_relative_to(base):
            raise ValueError(f"invalid storage key {key!r}")
        return path

    def _existing(self, bucket: str, key: str) -> Path:
        path = self._path(bucket, key)
        if not path.is_file():
            raise ObjectNotFound(f"{path} does not exist")
        return path

    def _write(self, bucket: str, key: str, source: Any) -> None:
        """Write to a temporary file, then rename, so that other processes never see a partial file."""
        path = self._path(bucket, key)
        path.parent.mkdir(parents=True, exist_ok=True)
        handle, temporary = tempfile.mkstemp(dir=path.parent, prefix=".partial-")
        try:
            with os.fdopen(handle, "wb") as out:
                shutil.copyfileobj(source, out)
            os.chmod(temporary, 0o644)
            os.replace(temporary, path)
        except BaseException:
            Path(temporary).unlink(missing_ok=True)
            raise

    @staticmethod
    def _describe(path: Path) -> dict[str, Any]:
        info = path.stat()
        return {"size": info.st_size, "modified": datetime.fromtimestamp(info.st_mtime, timezone.utc)}

    def put_object(self, *, Bucket: str, Key: str, Body: Any = b"", **_: Any) -> dict[str, Any]:
        if isinstance(Body, str):
            Body = Body.encode()
        self._write(Bucket, Key, Body if hasattr(Body, "read") else io.BytesIO(Body))
        return {}

    def get_object(self, *, Bucket: str, Key: str) -> dict[str, Any]:
        data = self._existing(Bucket, Key).read_bytes()
        return {"Body": io.BytesIO(data), "ContentLength": len(data)}

    def head_object(self, *, Bucket: str, Key: str) -> dict[str, Any]:
        info = self._describe(self._existing(Bucket, Key))
        return {"ContentLength": info["size"], "LastModified": info["modified"]}

    def upload_file(self, Filename: str, Bucket: str, Key: str, **_: Any) -> None:
        with open(Filename, "rb") as source:
            self._write(Bucket, Key, source)

    def download_file(self, Bucket: str, Key: str, Filename: str, **_: Any) -> None:
        shutil.copyfile(self._existing(Bucket, Key), Filename)

    def list_objects_v2(self, *, Bucket: str, Prefix: str = "", **_: Any) -> dict[str, Any]:
        """Every key that starts with ``Prefix``, in S3 order, in one page."""
        base = self.root / Bucket
        folder = self._path(Bucket, Prefix.rpartition("/")[0]) if "/" in Prefix else base
        found = []
        for parent, _dirs, names in os.walk(folder):
            for name in names:
                path = Path(parent) / name
                key = path.relative_to(base).as_posix()
                if key.startswith(Prefix) and not name.startswith(".partial-"):
                    info = self._describe(path)
                    found.append({"Key": key, "Size": info["size"], "LastModified": info["modified"]})
        found.sort(key=lambda item: item["Key"].encode())
        return {"KeyCount": len(found), "IsTruncated": False, **({"Contents": found} if found else {})}

    def get_paginator(self, operation: str) -> SimpleNamespace:
        if operation != "list_objects_v2":
            raise NotImplementedError(operation)
        return SimpleNamespace(paginate=lambda **kwargs: iter([self.list_objects_v2(**kwargs)]))


def storage_settings() -> dict[str, str] | None:
    """Endpoint and keys for S3, or None when results go to a folder."""
    def credential(name: str) -> str | None:
        if os.environ.get(name):
            return os.environ[name]
        path = os.environ.get(f"{name}_FILE")
        return Path(path).read_text().strip() if path else None

    endpoint = os.environ.get("SPECTRUM_S3_ENDPOINT_URL")
    key, secret = credential("SPECTRUM_AWS_ACCESS_KEY_ID"), credential("SPECTRUM_AWS_SECRET_ACCESS_KEY")
    if not endpoint and not key and not secret:
        return None
    if not (endpoint and key and secret):
        raise ValueError("for S3, set SPECTRUM_S3_ENDPOINT_URL, SPECTRUM_AWS_ACCESS_KEY_ID, and SPECTRUM_AWS_SECRET_ACCESS_KEY; "
                         "for a folder, set none of them")
    return {"endpoint": endpoint, "key": key, "secret": secret, "region": os.environ.get("AWS_DEFAULT_REGION", "us-east-1")}


def storage_folder() -> Path:
    return Path(os.environ.get("SPECTRUM_STORAGE_DIR", os.path.join(WORK_DIR, "storage"))).resolve()


def default_bucket() -> str:
    return os.environ.get("SPECTRUM_S3_BUCKET", "spectrum")


def spectrum_s3_client():
    """The storage client: S3 if ``SPECTRUM_S3_ENDPOINT_URL`` is set, otherwise a folder with the same interface."""
    s3 = storage_settings()
    if s3 is None:
        return FolderStorage(storage_folder())
    import boto3

    return boto3.client("s3", endpoint_url=s3["endpoint"], aws_access_key_id=s3["key"], aws_secret_access_key=s3["secret"],
                        region_name=s3["region"])


def ray_storage(*parts: str):
    """(path, pyarrow filesystem) of ``<bucket>/<prefix>/...`` in the same storage, in the form that Ray Tune takes."""
    import pyarrow.fs as pafs

    path = "/".join(part.strip("/") for part in parts if part.strip("/"))
    s3 = storage_settings()
    if s3 is None:
        return str(storage_folder() / path), pafs.LocalFileSystem()
    scheme, _, host = s3["endpoint"].rpartition("://")
    return path, pafs.S3FileSystem(access_key=s3["key"], secret_key=s3["secret"], endpoint_override=host.rstrip("/"),
                                   scheme=scheme or "https", region=s3["region"])
