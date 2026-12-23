import jwt
import pytest

from app.config import settings
from app.middleware.auth import create_access_token, hash_password, verify_password
from app.storage.local_storage import LocalStorage


def test_token_with_custom_ttl_does_not_crash(monkeypatch):
    monkeypatch.setattr(settings, "jwt_secret", "x" * 32)
    token = create_access_token("bob", expires_delta_seconds=30, is_admin=True)
    payload = jwt.decode(token, "x" * 32, algorithms=["HS256"])
    assert payload["sub"] == "bob" and payload["is_admin"] is True


def test_password_roundtrip_and_overlong_password():
    h = hash_password("correct horse")
    assert verify_password("correct horse", h)
    assert not verify_password("wrong", h)
    assert verify_password("p" * 100, h) is False  # >72 bytes must not raise


def test_local_storage_roundtrip_and_traversal(tmp_path):
    store = LocalStorage(str(tmp_path))
    store.save_bytes("abc/metadata.json", b"{}")
    assert store.exists("abc/metadata.json")
    assert store.read_bytes("abc/metadata.json") == b"{}"
    with pytest.raises(ValueError):
        store.exists("../escape")
