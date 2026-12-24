"""How SecureSecretsManager resolves, decrypts and hides values."""
import logging
import uuid

import pytest


class TestSecretsManagerContract:

    @pytest.fixture(autouse=True)
    def reset_secrets_singleton(self):
        from security.secrets_manager import SecureSecretsManager
        SecureSecretsManager._instance = None
        yield
        SecureSecretsManager._instance = None

    def test_bootstrap_mode_falls_through_to_env(self, monkeypatch):
        from security.secrets_manager import SecureSecretsManager
        key = f"TEST_BOOT_KEY_{uuid.uuid4().hex[:8]}"
        monkeypatch.setenv(key, "env-value")
        mgr = SecureSecretsManager.get_instance()
        mgr.initialize()
        assert mgr._bootstrap_mode is True
        assert mgr.get(key) == "env-value"

    def test_cache_hit_short_circuits_db_and_env(self, monkeypatch):
        from security.secrets_manager import SecureSecretsManager
        key = f"CACHED_KEY_{uuid.uuid4().hex[:8]}"
        monkeypatch.delenv(key, raising=False)
        mgr = SecureSecretsManager.get_instance()
        mgr.initialize()
        mgr._cache[key] = "cached-value"
        assert mgr.get(key) == "cached-value"

    def test_missing_key_returns_default(self):
        from security.secrets_manager import SecureSecretsManager
        mgr = SecureSecretsManager.get_instance()
        mgr.initialize()
        missing = f"DEFINITELY_NOT_SET_{uuid.uuid4().hex}"
        assert mgr.get(missing, default="fallback") == "fallback"

    def test_log_access_false_does_not_leak_value(self, caplog, monkeypatch):
        from security.secrets_manager import SecureSecretsManager
        key = f"PRIVATE_KEY_TEST_{uuid.uuid4().hex[:8]}"
        monkeypatch.delenv(key, raising=False)
        mgr = SecureSecretsManager.get_instance()
        mgr.initialize()
        secret_value = "leaked-value-xyz"
        mgr._cache[key] = secret_value
        with caplog.at_level(logging.DEBUG):
            result = mgr.get(key, log_access=False)
        assert result == secret_value
        assert secret_value not in caplog.text

    def test_cache_encrypted_value_triggers_refetch_with_warning(
        self, caplog, monkeypatch
    ):
        """If encrypted ciphertext ever leaks into _cache (bug, test
        pollution), get() must NOT return it — it must skip the cache,
        re-fetch, and emit a warning so the violation is noisy."""
        try:
            from cryptography.fernet import Fernet
        except ImportError:
            pytest.skip("cryptography package not installed")
        from security.secrets_manager import SecureSecretsManager
        fernet_key = Fernet.generate_key()
        fernet = Fernet(fernet_key)
        ciphertext = fernet.encrypt(b"the-real-secret").decode()
        key = f"POLLUTED_KEY_{uuid.uuid4().hex[:8]}"
        # Populate env with the SAME ciphertext so the re-fetch path
        # finds a valid encrypted value that fernet can decrypt.
        monkeypatch.setenv(key, ciphertext)
        mgr = SecureSecretsManager.get_instance()
        mgr.initialize()
        mgr._fernet = fernet
        # Pollute the cache directly with ciphertext — simulates the bug
        # the safety net is defending against.
        mgr._cache[key] = ciphertext
        with caplog.at_level(logging.WARNING):
            result = mgr.get(key)
        # Re-fetch path resolved from env, decrypted, and returned plaintext
        assert result == "the-real-secret", (
            f"get() returned ciphertext or wrong value: {result!r}"
        )
        # Warning surfaced so a real future regression would be noisy
        assert "Cache invariant violation" in caplog.text or \
               any("encrypted value found" in r.message for r in caplog.records), \
            f"Expected cache-invariant warning, got: {caplog.text}"

    def test_fernet_encrypted_value_decrypts_on_read(self, monkeypatch):
        try:
            from cryptography.fernet import Fernet
        except ImportError:
            pytest.skip("cryptography package not installed")
        from security.secrets_manager import SecureSecretsManager
        fernet_key = Fernet.generate_key()
        fernet = Fernet(fernet_key)
        token = fernet.encrypt(b"plain-secret").decode()
        env_key = f"ENC_KEY_TEST_{uuid.uuid4().hex[:8]}"
        monkeypatch.setenv(env_key, token)
        mgr = SecureSecretsManager.get_instance()
        mgr.initialize()
        mgr._fernet = fernet
        assert mgr.get(env_key) == "plain-secret"
