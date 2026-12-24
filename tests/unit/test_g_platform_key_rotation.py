"""Key rotation is all-or-nothing: a half-rotated store loses wallet keys."""
import pytest
from cryptography.fernet import Fernet

from scripts.rotate_encryption_key import decrypt, rotate


class Tx:
    def __init__(self, conn):
        self.conn = conn

    async def start(self):
        self._state = type("S", (), {"name": "STARTED"})
        self.saved = dict(self.conn.values)

    async def commit(self):
        self._state = type("S", (), {"name": "COMMITTED"})

    async def rollback(self):
        self._state = type("S", (), {"name": "ROLLEDBACK"})
        self.conn.values = self.saved


class Conn:
    def __init__(self, values, fail_on=None):
        self.values, self.fail_on = values, fail_on

    def transaction(self):
        return Tx(self)

    def is_closed(self):
        return False

    async def fetch(self, sql):
        if "secure_credentials" not in sql:
            return []
        return [{"id": k, "name": k, "encrypted_value": v} for k, v in self.values.items()]

    async def execute(self, sql, value, row_id):
        if row_id == self.fail_on:
            raise RuntimeError("disk full")
        self.values[row_id] = value


@pytest.fixture
def store(tmp_path):
    key = Fernet.generate_key()
    f = Fernet(key)
    key_file = tmp_path / "key"
    key_file.write_bytes(key + b"\n")
    once = f.encrypt(b"first").decode()
    values = {"a": once, "b": f.encrypt(f.encrypt(b"second")).decode(), "c": "PLACEHOLDER"}
    return key_file, key, values


async def test_rotates_every_value_and_unwraps_double_encryption(store):
    key_file, old_key, values = store
    conn = Conn(dict(values))
    assert await rotate(conn, key_file, apply=False) == 2
    assert conn.values == values and key_file.read_bytes().strip() == old_key

    assert await rotate(conn, key_file, apply=True) == 2
    new = Fernet(key_file.read_bytes().strip())
    assert decrypt(new, conn.values["a"]) == "first"
    assert decrypt(new, conn.values["b"]) == "second"
    assert conn.values["c"] == "PLACEHOLDER"
    assert key_file.stat().st_mode & 0o77 == 0


async def test_failure_keeps_old_key_and_old_values(store):
    key_file, old_key, values = store
    conn = Conn(dict(values), fail_on="b")
    with pytest.raises(RuntimeError):
        await rotate(conn, key_file, apply=True)
    assert conn.values == values
    assert key_file.read_bytes().strip() == old_key


async def test_one_unreadable_value_stops_the_rotation(store):
    key_file, old_key, values = store
    values = {**values, "d": Fernet(Fernet.generate_key()).encrypt(b"x").decode()}
    conn = Conn(dict(values))
    with pytest.raises(SystemExit, match="secure_credentials.d"):
        await rotate(conn, key_file, apply=True)
    assert conn.values == values and key_file.read_bytes().strip() == old_key
