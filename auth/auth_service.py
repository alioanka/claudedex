"""
Authentication Service
Handles user authentication, session management, and security features
"""
import asyncio
import hashlib
import hmac
import logging
import secrets
import time
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, Optional, Tuple

import bcrypt
import pyotp
from asyncpg import Pool, UniqueViolationError

from .models import User, UserRole
from .throttle import FailureThrottle, client_bucket

logger = logging.getLogger(__name__)

# bcrypt only reads the first 72 bytes (and newer versions raise beyond that).
MAX_PASSWORD_BYTES = 72
MIN_PASSWORD_LENGTH = 12

INVALID_CREDENTIALS = "Invalid username or password"
TOO_MANY_ATTEMPTS = "Too many failed attempts. Try again later."

_USER_COLUMNS = (
    "id, username, password_hash, role, email, is_active, require_2fa, totp_secret, "
    "failed_login_attempts, last_login, created_at, updated_at"
)


class AuthUnavailable(Exception):
    """The session store cannot be reached; the session is neither valid nor invalid."""


class LastAdminError(ValueError):
    """The change would leave no active admin account."""


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _session_key(session_id: str) -> str:
    """Only the digest is stored, so a database leak does not leak live sessions."""
    return hashlib.sha256(session_id.encode('utf-8', 'surrogatepass')).hexdigest()


def _hash_password(password: str) -> str:
    return bcrypt.hashpw(password.encode('utf-8'), bcrypt.gensalt()).decode('utf-8')


def _check_password(password: str, password_hash: str) -> bool:
    try:
        raw = password.encode('utf-8')
        if len(raw) > MAX_PASSWORD_BYTES:
            return False
        return bcrypt.checkpw(raw, password_hash.encode('utf-8'))
    except (ValueError, UnicodeError):
        return False


# Compared against when the username does not exist, so response time does not
# reveal which usernames are real.
_DUMMY_HASH = _hash_password(secrets.token_urlsafe(16))


def password_policy_error(password: Any, username: str = '') -> Optional[str]:
    """Reason a new password is unacceptable, or None."""
    if not isinstance(password, str):
        return "Password must be a string"
    if len(password) < MIN_PASSWORD_LENGTH:
        return f"Password must be at least {MIN_PASSWORD_LENGTH} characters"
    try:
        size = len(password.encode('utf-8'))
    except UnicodeError:
        return "Password contains invalid characters"
    if size > MAX_PASSWORD_BYTES:
        return f"Password must be at most {MAX_PASSWORD_BYTES} bytes"
    if '\x00' in password:
        return "Password contains invalid characters"
    if len(username) >= 4 and username.lower() in password.lower():
        return "Password must not contain the username"
    return None


def _user_from_row(row) -> User:
    return User(
        id=row['id'],
        username=row['username'],
        password_hash=row['password_hash'],
        role=UserRole(row['role']),
        email=row['email'],
        is_active=row['is_active'],
        require_2fa=row['require_2fa'],
        totp_secret=row['totp_secret'],
        failed_login_attempts=row['failed_login_attempts'] or 0,
        last_login=row['last_login'],
        created_at=row['created_at'],
        updated_at=row['updated_at'],
    )


class AuthService:
    """
    Password (bcrypt) + optional TOTP login, server-side sessions, audit log.

    Brute-force protection has two layers: a per-client throttle, and a
    temporary per-account lock against distributed guessing. The lock expires
    by itself and never applies to an address the user logged in from
    recently, so an attacker cannot lock the owner out of the kill switch.
    """

    SESSION_ABSOLUTE_LIFETIME = timedelta(days=7)
    SESSION_TOUCH_INTERVAL = timedelta(seconds=60)
    KNOWN_ADDRESS_WINDOW = timedelta(days=30)

    def __init__(self, db_pool: Optional[Pool], session_timeout: int = 3600,
                 max_failed_attempts: int = 5, lockout_seconds: int = 900):
        self.db_pool = db_pool
        self.session_timeout = session_timeout  # seconds
        self.max_failed_attempts = max_failed_attempts
        self.lockout_seconds = lockout_seconds
        self.throttle = FailureThrottle(limit=max_failed_attempts, window=lockout_seconds)
        self._last_totp_step: Dict[int, int] = {}

    # ==================== Login ====================

    async def authenticate(self,
                           username: str,
                           password: str,
                           totp_code: Optional[str] = None,
                           ip_address: str = "unknown",
                           user_agent: str = "unknown") -> Tuple[bool, Optional[User], Optional[str]]:
        """
        Authenticate user with password and optional 2FA
        Returns: (success, user, error_message)
        """
        client = client_bucket(ip_address)
        if self.throttle.retry_after(client):
            logger.warning(f"Login throttled for {ip_address}")
            return False, None, TOO_MANY_ATTEMPTS
        # Counted before the slow hash so parallel guesses cannot all slip in.
        self.throttle.record_failure(client)

        try:
            async with self.db_pool.acquire() as conn:
                row = await conn.fetchrow(
                    f"SELECT {_USER_COLUMNS} FROM users WHERE username = $1", username
                )
                known_address = bool(row) and await self._is_known_address(
                    conn, row['id'], ip_address
                )
            user = _user_from_row(row) if row else None

            password_ok = await asyncio.to_thread(
                _check_password, password, user.password_hash if user else _DUMMY_HASH
            )

            if user is None:
                return await self._reject(None, username, ip_address, user_agent,
                                          "User not found", INVALID_CREDENTIALS)
            if not user.is_active:
                return await self._reject(user, username, ip_address, user_agent,
                                          "User is inactive", INVALID_CREDENTIALS)
            if self._is_locked(user) and not known_address:
                return await self._reject(user, username, ip_address, user_agent,
                                          "Account temporarily locked", TOO_MANY_ATTEMPTS)
            if not password_ok:
                await self._count_failure(user)
                return await self._reject(user, username, ip_address, user_agent,
                                          "Invalid password", INVALID_CREDENTIALS)
            if user.require_2fa:
                if not totp_code:
                    # The password was right; asking for the code is not a failure.
                    self.throttle.forgive_last(client)
                    return False, None, "2FA code required"
                if not self._consume_totp(user, totp_code):
                    await self._count_failure(user)
                    return await self._reject(user, username, ip_address, user_agent,
                                              "Invalid 2FA code", "Invalid 2FA code")

            self.throttle.forgive_last(client)
            async with self.db_pool.acquire() as conn:
                await conn.execute("""
                    UPDATE users
                    SET failed_login_attempts = 0, last_login = NOW(), updated_at = NOW()
                    WHERE id = $1
                """, user.id)
            logger.info(f"User {username} authenticated successfully")
            await self.audit(user, "login_success", "user", str(user.id),
                             ip_address=ip_address, user_agent=user_agent)
            return True, user, None

        except Exception as e:
            logger.error(f"Authentication error: {e}", exc_info=True)
            return False, None, "Authentication error"

    async def _reject(self, user: Optional[User], username: str, ip_address: str,
                      user_agent: str, reason: str, message: str):
        logger.warning(f"Login failed for {username[:50]!r} from {ip_address}: {reason}")
        await self.audit(user, "login_failed", "user", str(user.id) if user else None,
                         ip_address=ip_address, user_agent=user_agent,
                         success=False, error_message=reason, username=username)
        return False, None, message

    async def _count_failure(self, user: User) -> None:
        async with self.db_pool.acquire() as conn:
            await conn.execute("""
                UPDATE users
                SET failed_login_attempts = COALESCE(failed_login_attempts, 0) + 1, updated_at = NOW()
                WHERE id = $1
            """, user.id)

    def _is_locked(self, user: User) -> bool:
        if user.failed_login_attempts < self.max_failed_attempts:
            return False
        since = user.updated_at
        if since is None:
            return False
        if since.tzinfo is None:
            since = since.replace(tzinfo=timezone.utc)
        return _utcnow() - since < timedelta(seconds=self.lockout_seconds)

    async def _is_known_address(self, conn, user_id: int, ip_address: str) -> bool:
        return bool(await conn.fetchval(
            "SELECT 1 FROM sessions WHERE user_id = $1 AND ip_address = $2 "
            "AND created_at > $3 LIMIT 1",
            user_id, ip_address[:45], _utcnow() - self.KNOWN_ADDRESS_WINDOW,
        ))

    async def verify_own_password(self, user: User, password: str) -> Tuple[bool, Optional[str]]:
        """Re-check a logged-in user's password without touching the login lock."""
        key = f"reauth:{user.id}"
        if self.throttle.retry_after(key):
            return False, TOO_MANY_ATTEMPTS
        self.throttle.record_failure(key)
        async with self.db_pool.acquire() as conn:
            stored = await conn.fetchval(
                "SELECT password_hash FROM users WHERE id = $1 AND is_active", user.id
            )
        if stored and await asyncio.to_thread(_check_password, password, stored):
            self.throttle.forgive_last(key)
            return True, None
        return False, "Invalid current password"

    # ==================== Session Management ====================

    async def create_session(self, user_id: int, ip_address: str, user_agent: str) -> Optional[str]:
        """Create a new session for authenticated user"""
        try:
            session_id = secrets.token_urlsafe(32)
            expires_at = _utcnow() + timedelta(seconds=self.session_timeout)

            async with self.db_pool.acquire() as conn:
                await conn.execute("""
                    INSERT INTO sessions (session_id, user_id, ip_address, user_agent,
                                          created_at, expires_at, last_activity, is_active)
                    VALUES ($1, $2, $3, $4, NOW(), $5, NOW(), TRUE)
                """, _session_key(session_id), user_id, ip_address[:45], user_agent[:500], expires_at)
                await conn.execute(
                    "DELETE FROM sessions WHERE expires_at < $1",
                    _utcnow() - self.KNOWN_ADDRESS_WINDOW,
                )
            logger.info(f"Created session for user_id {user_id}")
            return session_id

        except Exception as e:
            logger.error(f"Failed to create session: {e}")
            return None

    async def validate_session(self, session_id: str, touch: bool = True) -> Optional[User]:
        """User for a live session, None if it is not valid. ``touch`` counts
        the call as activity and extends the session.

        Raises AuthUnavailable when the database cannot answer: treating an
        outage as "logged out" would drop every operator's cookie.
        """
        key = _session_key(session_id)
        try:
            async with self.db_pool.acquire() as conn:
                row = await conn.fetchrow("""
                    SELECT s.expires_at, s.last_activity, s.created_at AS session_created,
                           u.id, u.username, u.password_hash, u.role, u.email, u.is_active,
                           u.require_2fa, u.totp_secret, u.failed_login_attempts, u.last_login,
                           u.created_at, u.updated_at
                    FROM sessions s
                    JOIN users u ON s.user_id = u.id
                    WHERE s.session_id = $1 AND s.is_active AND u.is_active
                """, key)
                if not row:
                    return None

                now = _utcnow()
                if (row['expires_at'] < now
                        or now - row['session_created'] > self.SESSION_ABSOLUTE_LIFETIME):
                    await conn.execute(
                        "UPDATE sessions SET is_active = FALSE WHERE session_id = $1", key
                    )
                    return None

                if touch and now - row['last_activity'] > self.SESSION_TOUCH_INTERVAL:
                    await conn.execute(
                        "UPDATE sessions SET last_activity = $2, expires_at = $3 WHERE session_id = $1",
                        key, now, now + timedelta(seconds=self.session_timeout),
                    )
                return _user_from_row(row)

        except Exception as e:
            logger.error(f"Session validation error: {e}")
            raise AuthUnavailable() from e

    async def invalidate_session(self, session_id: str) -> bool:
        """Invalidate (logout) a session"""
        try:
            async with self.db_pool.acquire() as conn:
                await conn.execute(
                    "UPDATE sessions SET is_active = FALSE WHERE session_id = $1",
                    _session_key(session_id),
                )
            return True
        except Exception as e:
            logger.error(f"Failed to invalidate session: {e}")
            return False

    async def invalidate_all_user_sessions(self, user_id: int) -> None:
        """Invalidate all sessions for a user (force logout everywhere)"""
        async with self.db_pool.acquire() as conn:
            await conn.execute(
                "UPDATE sessions SET is_active = FALSE WHERE user_id = $1 AND is_active", user_id
            )

    # ==================== 2FA ====================

    def _consume_totp(self, user: User, code: str) -> bool:
        """Accept a code once, within one 30s step of clock drift."""
        code = str(code).strip().replace(' ', '')
        if not user.totp_secret or not (code.isascii() and code.isdigit()):
            return False
        try:
            totp = pyotp.TOTP(user.totp_secret)
            current = int(time.time()) // totp.interval
            for step in (current - 1, current, current + 1):
                if (step > self._last_totp_step.get(user.id, 0)
                        and hmac.compare_digest(totp.generate_otp(step), code)):
                    self._last_totp_step[user.id] = step
                    return True
        except Exception as e:
            logger.error(f"TOTP check failed for user {user.id}: {type(e).__name__}")
        return False

    def get_totp_uri(self, user: User, issuer: str = "ClaudeDex Bot") -> str:
        """otpauth:// URI an authenticator app can import"""
        return pyotp.TOTP(user.totp_secret).provisioning_uri(user.username, issuer_name=issuer)

    # ==================== Audit Logging ====================

    async def audit(self, user: Optional[User], action: str, resource_type: str,
                    resource_id: Optional[str] = None, *,
                    old_value: Any = None, new_value: Any = None,
                    ip_address: str = 'unknown', user_agent: str = 'unknown',
                    success: bool = True, error_message: Optional[str] = None,
                    username: Optional[str] = None) -> None:
        """Write one audit row. Values are clipped to the column widths: an
        oversized username or address must not make the event disappear."""
        def text(value, limit):
            if value is None:
                return None
            return str(value).replace('\x00', '')[:limit]

        try:
            async with self.db_pool.acquire() as conn:
                await conn.execute("""
                    INSERT INTO audit_logs (user_id, username, action, resource_type, resource_id,
                                            old_value, new_value, ip_address, user_agent,
                                            timestamp, success, error_message)
                    VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, NOW(), $10, $11)
                """, user.id if user else None,
                    text(username or (user.username if user else 'unknown'), 50),
                    text(action, 50), text(resource_type, 50), text(resource_id, 255),
                    text(old_value, 2000), text(new_value, 2000),
                    text(ip_address, 45), text(user_agent, 500), success,
                    text(error_message, 500))
        except Exception as e:
            logger.error(f"Failed to write audit event {action}: {e}")

    # ==================== User Management ====================

    async def create_user(self, username: str,
                          password: str,
                          role: UserRole = UserRole.VIEWER,
                          email: Optional[str] = None,
                          require_2fa: bool = False,
                          created_by: Optional[int] = None) -> Optional[User]:
        """Create a new user. Returns None if the username is taken."""
        password_hash = await asyncio.to_thread(_hash_password, password)
        totp_secret = pyotp.random_base32() if require_2fa else None
        try:
            async with self.db_pool.acquire() as conn:
                row = await conn.fetchrow(f"""
                    INSERT INTO users (username, password_hash, role, email, require_2fa,
                                       totp_secret, is_active, created_at, updated_at)
                    VALUES ($1, $2, $3, $4, $5, $6, TRUE, NOW(), NOW())
                    RETURNING {_USER_COLUMNS}
                """, username, password_hash, role.value, email, require_2fa, totp_secret)
        except UniqueViolationError:
            return None
        logger.info(f"Created user: {username} with role {role.value} (by user_id {created_by})")
        return _user_from_row(row)

    async def get_all_users(self) -> list[User]:
        """Get all users (for admin panel)"""
        async with self.db_pool.acquire() as conn:
            rows = await conn.fetch(f"SELECT {_USER_COLUMNS} FROM users ORDER BY created_at DESC")
        return [_user_from_row(row) for row in rows]

    async def _ensure_other_admin(self, conn, user_id: int) -> None:
        # Row locks serialise two admins demoting each other at the same time.
        admins = await conn.fetch(
            "SELECT id FROM users WHERE role = 'admin' AND is_active ORDER BY id FOR UPDATE"
        )
        ids = {r['id'] for r in admins}
        if user_id in ids and len(ids) == 1:
            raise LastAdminError("This is the last active admin account")

    async def update_user_role(self, user_id: int, new_role: UserRole) -> bool:
        """Change a role. False if the user does not exist."""
        async with self.db_pool.acquire() as conn:
            async with conn.transaction():
                if new_role != UserRole.ADMIN:
                    await self._ensure_other_admin(conn, user_id)
                status = await conn.execute(
                    "UPDATE users SET role = $2, updated_at = NOW() WHERE id = $1",
                    user_id, new_role.value,
                )
        return status != 'UPDATE 0'

    async def deactivate_user(self, user_id: int) -> bool:
        """Deactivate an account and end its sessions. False if it does not exist."""
        async with self.db_pool.acquire() as conn:
            async with conn.transaction():
                await self._ensure_other_admin(conn, user_id)
                status = await conn.execute(
                    "UPDATE users SET is_active = FALSE, updated_at = NOW() WHERE id = $1", user_id
                )
                await conn.execute(
                    "UPDATE sessions SET is_active = FALSE WHERE user_id = $1", user_id
                )
        return status != 'UPDATE 0'

    async def change_password(self, user_id: int, new_password: str) -> bool:
        """Set a password, clear any lock and end every session of the user."""
        password_hash = await asyncio.to_thread(_hash_password, new_password)
        async with self.db_pool.acquire() as conn:
            async with conn.transaction():
                status = await conn.execute("""
                    UPDATE users
                    SET password_hash = $2, failed_login_attempts = 0, updated_at = NOW()
                    WHERE id = $1
                """, user_id, password_hash)
                await conn.execute(
                    "UPDATE sessions SET is_active = FALSE WHERE user_id = $1", user_id
                )
        logger.info(f"Changed password for user {user_id}")
        return status != 'UPDATE 0'

    async def set_2fa(self, user_id: int, enabled: bool) -> Optional[User]:
        """Turn 2FA on (with a fresh secret) or off. None if the user does not exist."""
        async with self.db_pool.acquire() as conn:
            row = await conn.fetchrow(f"""
                UPDATE users SET require_2fa = $2, totp_secret = $3, updated_at = NOW()
                WHERE id = $1 RETURNING {_USER_COLUMNS}
            """, user_id, enabled, pyotp.random_base32() if enabled else None)
        self._last_totp_step.pop(user_id, None)
        return _user_from_row(row) if row else None
