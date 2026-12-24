"""
Authentication Routes for Dashboard
Handles login, logout, user management, and session validation
"""
import logging
import re
from functools import wraps
from pathlib import Path

from aiohttp import web

from auth.auth_service import TOO_MANY_ATTEMPTS, LastAdminError, password_policy_error
from auth.middleware import (
    cookie_secure, get_client_ip, get_user_agent, require_admin, require_auth,
)
from auth.models import UserRole

logger = logging.getLogger(__name__)

# Matches AuthService.session_timeout; both slide while the session is used.
SESSION_COOKIE_MAX_AGE = 3600

_TEMPLATES = Path('dashboard/templates')
_USERNAME = re.compile(r'[A-Za-z0-9_.@-]{3,50}')


def _set_session_cookie(response, request, session_id: str) -> None:
    response.set_cookie(
        'session_id', session_id, httponly=True, secure=cookie_secure(request),
        samesite='Lax', max_age=SESSION_COOKIE_MAX_AGE, path='/',
    )


@web.middleware
async def session_cookie_refresh_middleware(request, handler):
    """Slide the cookie together with the database session. Handlers that set
    their own session cookie (password change) win."""
    response = await handler(request)
    session_id = request.cookies.get('session_id')
    if (session_id and 'user' in request and not response.prepared
            and 'session_id' not in response.cookies):
        _set_session_cookie(response, request, session_id)
    return response


def _fail(error: str, status: int, **headers) -> web.Response:
    return web.json_response({'success': False, 'error': error}, status=status, headers=headers)


async def _json_object(request) -> dict:
    try:
        data = await request.json()
    except ValueError:
        data = None
    if not isinstance(data, dict):
        raise web.HTTPBadRequest(
            text='{"success": false, "error": "Request body must be a JSON object"}',
            content_type='application/json',
        )
    return data


def _api(handler):
    """Log unexpected errors and answer with a generic 500."""
    @wraps(handler)
    async def wrapper(self, request):
        try:
            return await handler(self, request)
        except web.HTTPException:
            raise
        except LastAdminError as e:
            return _fail(str(e), 409)
        except Exception as e:
            logger.error(f"{handler.__name__} failed: {e}", exc_info=True)
            return _fail('Internal server error', 500)
    return wrapper


class AuthRoutes:
    """Authentication routes"""

    def __init__(self, app: web.Application, auth_service):
        self.app = app
        self.auth_service = auth_service

        router = app.router
        router.add_get('/login', self.login_page)
        router.add_post('/api/auth/login', self.api_login)
        router.add_post('/api/auth/logout', self.api_logout)
        router.add_get('/api/auth/session', require_auth(self.api_get_session))
        router.add_post('/api/auth/change-password', require_auth(self.api_change_password))

        router.add_get('/users', require_auth(require_admin(self.users_page)))
        router.add_get('/api/auth/users', require_auth(require_admin(self.api_get_users)))
        router.add_post('/api/auth/users', require_auth(require_admin(self.api_create_user)))
        router.add_put('/api/auth/users/{user_id:\\d{1,9}}', require_auth(require_admin(self.api_update_user)))
        router.add_delete('/api/auth/users/{user_id:\\d{1,9}}', require_auth(require_admin(self.api_delete_user)))

    async def _audit(self, request, action: str, user_id=None, **kwargs) -> None:
        await self.auth_service.audit(
            request.get('user'), action, 'user', str(user_id) if user_id else None,
            ip_address=get_client_ip(request), user_agent=get_user_agent(request), **kwargs,
        )

    # ==================== Pages ====================

    async def login_page(self, request):
        return web.FileResponse(_TEMPLATES / 'login.html')

    async def users_page(self, request):
        # The dashboard sets its template environment after these routes exist.
        template = request.app['jinja_env'].get_template('users.html')
        return web.Response(text=template.render(page='users'), content_type='text/html')

    # ==================== Session ====================

    @_api
    async def api_login(self, request):
        data = await _json_object(request)
        username, password = data.get('username'), data.get('password')
        if not (isinstance(username, str) and isinstance(password, str) and username and password):
            return _fail('Username and password required', 400)

        ip_address, user_agent = get_client_ip(request), get_user_agent(request)
        success, user, error = await self.auth_service.authenticate(
            username, password, data.get('totp_code'), ip_address, user_agent
        )
        if not success:
            if error == TOO_MANY_ATTEMPTS:
                return _fail(error, 429, **{'Retry-After': str(self.auth_service.lockout_seconds)})
            return _fail(error, 401)

        session_id = await self.auth_service.create_session(user.id, ip_address, user_agent)
        if not session_id:
            return _fail('Failed to create session', 500)

        response = web.json_response({'success': True, 'user': user.to_dict()})
        _set_session_cookie(response, request, session_id)
        return response

    @_api
    async def api_logout(self, request):
        session_id = request.cookies.get('session_id')
        if session_id:
            await self.auth_service.invalidate_session(session_id)
        response = web.json_response({'success': True})
        response.del_cookie('session_id', path='/')
        return response

    async def api_get_session(self, request):
        return web.json_response({'success': True, 'user': request['user'].to_dict()})

    @_api
    async def api_change_password(self, request):
        """Change own password; ends every other session of the user."""
        user = request['user']
        data = await _json_object(request)
        # The two settings pages use different names for the current password.
        current = data.get('old_password') or data.get('current_password')
        new_password = data.get('new_password')
        if not isinstance(current, str) or not current or not new_password:
            return _fail('Current and new password required', 400)

        ok, error = await self.auth_service.verify_own_password(user, current)
        if not ok:
            await self._audit(request, 'password_change', user.id, success=False, error_message=error)
            return _fail(error, 429 if error == TOO_MANY_ATTEMPTS else 401)

        problem = password_policy_error(new_password, user.username)
        if problem:
            return _fail(problem, 400)

        await self.auth_service.change_password(user.id, new_password)
        await self._audit(request, 'password_change', user.id)

        response = web.json_response({'success': True})
        session_id = await self.auth_service.create_session(
            user.id, get_client_ip(request), get_user_agent(request)
        )
        if session_id:
            _set_session_cookie(response, request, session_id)
        return response

    # ==================== User management (admin) ====================

    @_api
    async def api_get_users(self, request):
        users = await self.auth_service.get_all_users()
        return web.json_response({'success': True, 'users': [u.to_dict() for u in users]})

    @_api
    async def api_create_user(self, request):
        """Create a user. With require_2fa the authenticator URI is returned
        here once; it cannot be read back later."""
        data = await _json_object(request)
        username, password = data.get('username'), data.get('password')
        if not isinstance(username, str) or not _USERNAME.fullmatch(username):
            return _fail('Username must be 3-50 characters: letters, digits, _ . @ -', 400)
        problem = password_policy_error(password, username)
        if problem:
            return _fail(problem, 400)
        try:
            role = UserRole(data.get('role', 'viewer'))
        except ValueError:
            return _fail('Invalid role', 400)
        email = data.get('email') or None
        if email is not None and (not isinstance(email, str) or len(email) > 255):
            return _fail('Invalid email', 400)

        user = await self.auth_service.create_user(
            username, password, role, email, data.get('require_2fa') is True,
            created_by=request['user'].id,
        )
        if not user:
            return _fail('Username already exists', 409)

        await self._audit(request, 'user_create', user.id, new_value=f'{username} ({role.value})')
        body = {'success': True, 'user': user.to_dict()}
        if user.require_2fa:
            body['totp_uri'] = self.auth_service.get_totp_uri(user)
        return web.json_response(body)

    @_api
    async def api_update_user(self, request):
        """Update role, password and/or require_2fa of a user."""
        user_id = int(request.match_info['user_id'])
        data = await _json_object(request)
        body = {'success': True}

        role = None
        if 'role' in data:
            try:
                role = UserRole(data['role'])
            except ValueError:
                return _fail('Invalid role', 400)
        if 'password' in data:
            problem = password_policy_error(data['password'])
            if problem:
                return _fail(problem, 400)
        if 'require_2fa' in data and not isinstance(data['require_2fa'], bool):
            return _fail('require_2fa must be true or false', 400)

        if role is not None:
            if not await self.auth_service.update_user_role(user_id, role):
                return _fail('User not found', 404)
            await self._audit(request, 'user_role_change', user_id, new_value=role.value)
        if 'password' in data:
            if not await self.auth_service.change_password(user_id, data['password']):
                return _fail('User not found', 404)
            await self._audit(request, 'password_reset', user_id)
        if 'require_2fa' in data:
            user = await self.auth_service.set_2fa(user_id, data['require_2fa'])
            if user is None:
                return _fail('User not found', 404)
            await self._audit(request, 'user_2fa_change', user_id, new_value=data['require_2fa'])
            if user.require_2fa:
                body['totp_uri'] = self.auth_service.get_totp_uri(user)
        return web.json_response(body)

    @_api
    async def api_delete_user(self, request):
        """Deactivate a user and end their sessions."""
        user_id = int(request.match_info['user_id'])
        if user_id == request['user'].id:
            return _fail('Cannot delete your own account', 400)
        if not await self.auth_service.deactivate_user(user_id):
            return _fail('User not found', 404)
        await self._audit(request, 'user_deactivate', user_id)
        return web.json_response({'success': True})
