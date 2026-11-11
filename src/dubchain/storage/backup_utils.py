"""Bounded backup codecs and read-only SQLite integrity checks."""

from contextlib import contextmanager
import gzip
import hashlib
import os
from pathlib import Path
import shutil
import sqlite3
import tempfile
from cryptography.fernet import Fernet

# Imported after backup's exception declarations are initialized.
from .backup import BackupError


@contextmanager
def staged_output(path):
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(dir=target.parent)
    os.close(descriptor)
    staged = Path(temporary)
    try:
        yield staged
        with staged.open("rb") as stream:
            os.fsync(stream.fileno())
        os.replace(staged, target)
    finally:
        staged.unlink(missing_ok=True)


class BackupValidator:
    @staticmethod
    def calculate_checksum(path, algorithm="sha256"):
        digest = hashlib.new(algorithm)
        with open(path, "rb") as stream:
            for chunk in iter(lambda: stream.read(65536), b""):
                digest.update(chunk)
        return digest.hexdigest()

    @staticmethod
    def validate_backup_file(path, checksum=None):
        try:
            return (
                Path(path).is_file()
                and Path(path).stat().st_size > 0
                and (
                    checksum is None
                    or BackupValidator.calculate_checksum(path) == checksum
                )
            )
        except OSError:
            return False

    @staticmethod
    def validate_database_backup(path):
        database = None
        try:
            if not BackupValidator.validate_backup_file(path):
                return False
            database = sqlite3.connect(
                Path(path).resolve().as_uri() + "?mode=ro&immutable=1", uri=True
            )
            return (
                database.execute("PRAGMA integrity_check").fetchall() == [("ok",)]
                and not database.execute("PRAGMA foreign_key_check").fetchall()
            )
        except (OSError, sqlite3.Error):
            return False
        finally:
            if database is not None:
                database.close()


class BackupCompressor:
    @staticmethod
    def compress_file(source, target):
        try:
            size = Path(source).stat().st_size
            with (
                staged_output(target) as staged,
                open(source, "rb") as input_file,
                gzip.open(staged, "wb") as output,
            ):
                shutil.copyfileobj(input_file, output)
            return Path(target).stat().st_size / size if size else 0.0
        except Exception as error:
            raise BackupError(f"Compression failed: {error}") from error

    @staticmethod
    def decompress_file(source, target, max_bytes=1024 * 1024 * 1024):
        try:
            if type(max_bytes) is not int or max_bytes <= 0:
                raise ValueError("Decompression limit must be a positive integer")
            with (
                staged_output(target) as staged,
                gzip.open(source, "rb") as input_file,
                staged.open("wb") as output,
            ):
                written = 0
                while chunk := input_file.read(min(65536, max_bytes - written + 1)):
                    written += len(chunk)
                    if written > max_bytes:
                        raise BackupError(
                            "Decompressed backup exceeds configured size limit"
                        )
                    output.write(chunk)
        except Exception as error:
            raise BackupError(f"Decompression failed: {error}") from error


class BackupEncryptor:
    """Authenticated Fernet files with a strict in-memory input bound."""

    def __init__(self, key=None, max_bytes=256 * 1024 * 1024):
        if type(max_bytes) is not int or max_bytes <= 0:
            raise BackupError("Encryption size limit must be a positive integer")
        self.key = key or Fernet.generate_key().decode("ascii")
        if isinstance(self.key, bytes):
            self.key = self.key.decode("ascii")
        try:
            self.cipher = Fernet(self.key.encode("ascii"))
        except (ValueError, TypeError, UnicodeError):
            raise BackupError("Invalid Fernet encryption key") from None
        self.max_bytes = max_bytes

    def _read(self, path, limit):
        with open(path, "rb") as stream:
            data = stream.read(limit + 1)
        if len(data) > limit:
            raise BackupError("Encryption payload exceeds configured size limit")
        return data

    def encrypt_file(self, source, target):
        try:
            payload = self.cipher.encrypt(self._read(source, self.max_bytes))
            with staged_output(target) as staged:
                staged.write_bytes(payload)
        except Exception as error:
            raise BackupError(f"Encryption failed: {error}") from error

    def decrypt_file(self, source, target):
        try:
            payload = self.cipher.decrypt(
                self._read(source, 4 * ((self.max_bytes + 128) // 3 + 1))
            )
            if len(payload) > self.max_bytes:
                raise BackupError("Decrypted backup exceeds configured size limit")
            with staged_output(target) as staged:
                staged.write_bytes(payload)
        except Exception as error:
            raise BackupError(f"Decryption failed: {error}") from error
