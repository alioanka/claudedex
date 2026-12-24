"""
Credentials Management Routes for ClaudeDex Dashboard

Provides API endpoints and page routes for managing secure credentials.
This module integrates with the SecureSecretsManager for encrypted credential storage.

Routes:
    GET  /credentials              - Credentials management page
    GET  /api/credentials          - List all credentials (masked values)
    POST /api/credentials          - Add new credential
    GET  /api/credentials/{key}    - Get credential details (not value)
    PUT  /api/credentials/{key}    - Update credential
    DELETE /api/credentials/{key}  - Remove credential value
    GET  /api/credentials/stats    - Get credential statistics
    GET  /api/credentials/categories - Get credential categories
    POST /api/credentials/import-env - Import from .env
    POST /api/credentials/validate   - Validate all credentials

Trade Records Management:
    GET  /api/trades/stats         - Get trade record counts by module
    POST /api/trades/clear/{module} - Clear trade records for a module
    POST /api/trades/clear-all     - Clear ALL trade records
"""

import logging
import os
import re
from typing import Optional

from aiohttp import web

from auth.middleware import require_auth, require_admin
from monitoring.control_plane import open_live_positions

logger = logging.getLogger(__name__)

# Trade tables configuration per module (matches clear_trade_records.py)
TRADE_TABLES = {
    'dex': {
        'trades': 'trades',
        'positions': 'positions',
        'performance': 'performance_metrics',
        'market_data': 'market_data',
    },
    'futures': {
        'trades': 'futures_trades',
        'positions': 'futures_positions',
    },
    'solana': {
        'trades': 'solana_trades',
        'positions': 'solana_positions',
    },
    'arbitrage': {
        'trades': 'arbitrage_trades',
        'positions': 'arbitrage_positions',
        'opportunities': 'arbitrage_opportunities',
    },
    'copytrading': {
        'trades': 'copytrading_trades',
        'positions': 'copytrading_positions',
    },
    'sniper': {
        'trades': 'sniper_trades',
        'positions': 'sniper_positions',
    },
    'ai': {
        'trades': 'ai_trades',
        'positions': 'ai_positions',
        'signals': 'ai_signals',
    },
}


_KEY_NAME = re.compile(r'[A-Z0-9_]{2,100}')
_EDITABLE_COLUMNS = ('display_name', 'description', 'category', 'module', 'is_required')


class CredentialsRoutes:
    """Handles credential management API routes"""

    # Mapping of env vars to categories and metadata
    CREDENTIAL_MAPPINGS = {
        # Security
        'ENCRYPTION_KEY': {'category': 'security', 'subcategory': 'encryption', 'is_sensitive': True, 'is_required': True},
        'JWT_SECRET': {'category': 'security', 'subcategory': 'auth', 'is_sensitive': True},
        'SESSION_SECRET': {'category': 'security', 'subcategory': 'auth', 'is_sensitive': True},

        # Wallet
        'PRIVATE_KEY': {'category': 'wallet', 'subcategory': 'evm', 'is_sensitive': True, 'is_required': True},
        'WALLET_ADDRESS': {'category': 'wallet', 'subcategory': 'evm', 'is_sensitive': False, 'is_required': True},
        'SOLANA_PRIVATE_KEY': {'category': 'wallet', 'subcategory': 'solana', 'is_sensitive': True},
        'SOLANA_WALLET': {'category': 'wallet', 'subcategory': 'solana', 'is_sensitive': False},
        'SOLANA_MODULE_PRIVATE_KEY': {'category': 'wallet', 'subcategory': 'solana', 'is_sensitive': True},
        'SOLANA_MODULE_WALLET': {'category': 'wallet', 'subcategory': 'solana', 'is_sensitive': False},
        'FLASHBOTS_SIGNING_KEY': {'category': 'wallet', 'subcategory': 'flashbots', 'is_sensitive': True},

        # Exchange
        'BINANCE_API_KEY': {'category': 'exchange', 'subcategory': 'binance', 'is_sensitive': True},
        'BINANCE_API_SECRET': {'category': 'exchange', 'subcategory': 'binance', 'is_sensitive': True},
        'BINANCE_TESTNET_API_KEY': {'category': 'exchange', 'subcategory': 'binance', 'is_sensitive': True},
        'BINANCE_TESTNET_API_SECRET': {'category': 'exchange', 'subcategory': 'binance', 'is_sensitive': True},
        'BYBIT_API_KEY': {'category': 'exchange', 'subcategory': 'bybit', 'is_sensitive': True},
        'BYBIT_API_SECRET': {'category': 'exchange', 'subcategory': 'bybit', 'is_sensitive': True},
        'BYBIT_TESTNET_API_KEY': {'category': 'exchange', 'subcategory': 'bybit', 'is_sensitive': True},
        'BYBIT_TESTNET_API_SECRET': {'category': 'exchange', 'subcategory': 'bybit', 'is_sensitive': True},

        # Database
        'DB_PASSWORD': {'category': 'database', 'subcategory': 'postgres', 'is_sensitive': True, 'is_required': True},
        'DATABASE_URL': {'category': 'database', 'subcategory': 'postgres', 'is_sensitive': True, 'is_required': True},
        'DB_URL': {'category': 'database', 'subcategory': 'postgres', 'is_sensitive': True},
        'REDIS_PASSWORD': {'category': 'database', 'subcategory': 'redis', 'is_sensitive': True},
        'REDIS_URL': {'category': 'database', 'subcategory': 'redis', 'is_sensitive': True},

        # API
        'GOPLUS_API_KEY': {'category': 'api', 'subcategory': 'goplus', 'is_sensitive': True},
        '1INCH_API_KEY': {'category': 'api', 'subcategory': '1inch', 'is_sensitive': True},
        'HELIUS_API_KEY': {'category': 'api', 'subcategory': 'helius', 'is_sensitive': True},
        # Wave-F5 multi-key rotation slots: pool_engine probes the numbered
        # names at startup and registers each as its own rotating endpoint.
        **{f'HELIUS_API_KEY_{n}': {'category': 'api', 'subcategory': 'helius', 'is_sensitive': True}
           for n in range(2, 10)},
        'JUPITER_API_KEY': {'category': 'api', 'subcategory': 'jupiter', 'is_sensitive': True},
        'ETHERSCAN_API_KEY': {'category': 'api', 'subcategory': 'etherscan', 'is_sensitive': True},
        'ETHERSCAN_API_KEY_2': {'category': 'api', 'subcategory': 'etherscan', 'is_sensitive': True},
        'BIRDEYE_API_KEY': {'category': 'api', 'subcategory': 'birdeye', 'is_sensitive': True},
        'BIRDEYE_API_KEY_2': {'category': 'api', 'subcategory': 'birdeye', 'is_sensitive': True},
        'OPENAI_API_KEY': {'category': 'api', 'subcategory': 'openai', 'is_sensitive': True},
        'ANTHROPIC_API_KEY': {'category': 'api', 'subcategory': 'anthropic', 'is_sensitive': True},

        # Notification
        'TELEGRAM_BOT_TOKEN': {'category': 'notification', 'subcategory': 'telegram', 'is_sensitive': True},
        'TELEGRAM_CHAT_ID': {'category': 'notification', 'subcategory': 'telegram', 'is_sensitive': False},
        'TELEGRAM_ADMIN_IDS': {'category': 'notification', 'subcategory': 'telegram', 'is_sensitive': False},
        'DISCORD_WEBHOOK_URL': {'category': 'notification', 'subcategory': 'discord', 'is_sensitive': True},
        'TWITTER_API_KEY': {'category': 'notification', 'subcategory': 'twitter', 'is_sensitive': True},
        'TWITTER_API_SECRET': {'category': 'notification', 'subcategory': 'twitter', 'is_sensitive': True},
        'TWITTER_BEARER_TOKEN': {'category': 'notification', 'subcategory': 'twitter', 'is_sensitive': True},
        'EMAIL_PASSWORD': {'category': 'notification', 'subcategory': 'email', 'is_sensitive': True},
        'EMAIL_FROM': {'category': 'notification', 'subcategory': 'email', 'is_sensitive': False},
        'EMAIL_TO': {'category': 'notification', 'subcategory': 'email', 'is_sensitive': False},

        # Financial Advisor module (advice-only; separate from trading keys)
        'ADVISOR_ANTHROPIC_API_KEY': {'category': 'api', 'subcategory': 'anthropic', 'is_sensitive': True},
        'ADVISOR_OPENAI_API_KEY': {'category': 'api', 'subcategory': 'openai', 'is_sensitive': True},
        'ADVISOR_FX_ALPHAVANTAGE_KEY': {'category': 'api', 'subcategory': 'alphavantage', 'is_sensitive': True},
        'ADVISOR_BIST_API_KEY': {'category': 'api', 'subcategory': 'matriks', 'is_sensitive': True},
        'ADVISOR_FONOLOJI_API_KEY': {'category': 'api', 'subcategory': 'fonoloji', 'is_sensitive': True},
        'ADVISOR_TELEGRAM_BOT_TOKEN': {'category': 'notification', 'subcategory': 'telegram', 'is_sensitive': True},
        'ADVISOR_TELEGRAM_CHAT_ID': {'category': 'notification', 'subcategory': 'telegram', 'is_sensitive': False},
    }

    def __init__(self, app: web.Application, db_pool, jinja_env, secrets_manager=None):
        """
        Initialize credentials routes.

        Args:
            app: aiohttp web application
            db_pool: Database connection pool
            jinja_env: Jinja2 template environment
            secrets_manager: Optional SecureSecretsManager instance
        """
        self.app = app
        self.db_pool = db_pool
        self.jinja_env = jinja_env
        self.secrets_manager = secrets_manager

        # Try to import secrets manager if not provided
        if not self.secrets_manager:
            try:
                from security.secrets_manager import secrets
                self.secrets_manager = secrets
            except ImportError:
                logger.warning("SecureSecretsManager not available")

    def _has_encryption(self) -> bool:
        return bool(self.secrets_manager and self.secrets_manager.encryption_available())

    def setup_routes(self):
        """Register all credential management routes"""
        logger.info("Setting up Credentials Management routes...")

        # Page route
        self.app.router.add_get('/credentials', require_auth(require_admin(self.credentials_page)))

        # API routes (MB-28: admin-gate all credential management endpoints)
        self.app.router.add_get('/api/credentials', require_auth(require_admin(self.api_list_credentials)))
        self.app.router.add_post('/api/credentials', require_auth(require_admin(self.api_add_credential)))
        self.app.router.add_get('/api/credentials/stats', require_auth(require_admin(self.api_get_stats)))
        self.app.router.add_get('/api/credentials/categories', require_auth(require_admin(self.api_get_categories)))
        self.app.router.add_post('/api/credentials/import-env', require_auth(require_admin(self.api_import_from_env)))
        self.app.router.add_post('/api/credentials/validate', require_auth(require_admin(self.api_validate_credentials)))
        self.app.router.add_get('/api/credentials/{key}', require_auth(require_admin(self.api_get_credential)))
        self.app.router.add_put('/api/credentials/{key}', require_auth(require_admin(self.api_update_credential)))
        self.app.router.add_delete('/api/credentials/{key}', require_auth(require_admin(self.api_delete_credential)))

        # Trade Records Management routes (MB-28: admin-gate destructive ops)
        self.app.router.add_get('/api/trades/stats', require_auth(require_admin(self.api_get_trade_stats)))
        self.app.router.add_post('/api/trades/clear/{module}', require_auth(require_admin(self.api_clear_trades_module)))
        self.app.router.add_post('/api/trades/clear-all', require_auth(require_admin(self.api_clear_all_trades)))

        logger.info("Credentials Management routes configured")

    async def credentials_page(self, request: web.Request) -> web.Response:
        """Render credentials management page"""
        template = self.jinja_env.get_template('settings_credentials.html')
        html = template.render(page_title='Secure Credentials', page='credentials')
        return web.Response(text=html, content_type='text/html')

    async def api_list_credentials(self, request: web.Request) -> web.Response:
        """List all credentials: metadata only, never a value"""
        if not self.db_pool:
            return web.json_response({'error': 'Database not available'}, status=503)
        try:
            async with self.db_pool.acquire() as conn:
                rows = await conn.fetch("""
                    SELECT id, key_name, display_name, description, category,
                           subcategory, module, is_sensitive, is_required,
                           is_active, last_accessed_at, access_count,
                           created_at, updated_at, last_rotated_at,
                           encrypted_value <> 'PLACEHOLDER' AS has_value
                    FROM secure_credentials
                    WHERE is_active = TRUE
                    ORDER BY category, key_name
                """)
        except Exception as e:
            logger.error(f"Error listing credentials: {e}")
            return web.json_response({'error': 'Could not read credentials'}, status=500)

        result = []
        for row in rows:
            cred = dict(row)
            for field in ('last_accessed_at', 'created_at', 'updated_at', 'last_rotated_at'):
                if cred.get(field):
                    cred[field] = cred[field].isoformat()
            result.append(cred)
        return web.json_response(result)

    async def api_get_credential(self, request: web.Request) -> web.Response:
        """Get credential details (not the actual value)"""
        key = request.match_info['key']

        if not self.db_pool:
            return web.json_response({'error': 'Database not available'}, status=503)

        try:
            async with self.db_pool.acquire() as conn:
                row = await conn.fetchrow("""
                    SELECT id, key_name, display_name, description, category,
                           subcategory, module, is_sensitive, is_required,
                           is_active, access_count, created_at, updated_at
                    FROM secure_credentials
                    WHERE key_name = $1
                """, key)

                if not row:
                    return web.json_response({'error': 'Credential not found'}, status=404)

                cred = dict(row)
                for key in ['created_at', 'updated_at']:
                    if cred.get(key):
                        cred[key] = cred[key].isoformat()

                return web.json_response(cred)

        except Exception as e:
            logger.error(f"Error getting credential {key}: {e}")
            return web.json_response({'error': 'Database error'}, status=500)

    def _can_store(self) -> Optional[web.Response]:
        """Response explaining why nothing can be stored right now, or None."""
        if not self.db_pool or not self.secrets_manager:
            return web.json_response({'error': 'Database not available'}, status=503)
        self.secrets_manager.initialize(self.db_pool)
        if not self.secrets_manager.encryption_available():
            return web.json_response({
                'error': 'No valid encryption key is configured, so the credential was NOT stored. '
                         'Provide .encryption_key or the encryption_key Docker secret first.'
            }, status=503)
        return None

    async def api_add_credential(self, request: web.Request) -> web.Response:
        """Add a new credential"""
        try:
            data = await request.json()
            key_name = str(data.get('key_name') or '').strip().upper()
            value = data.get('value')
        except (ValueError, AttributeError):
            return web.json_response({'error': 'Invalid request body'}, status=400)
        if not _KEY_NAME.fullmatch(key_name) or not isinstance(value, str) or not value:
            return web.json_response(
                {'error': 'key_name (letters, digits, _) and value required'}, status=400)

        refused = self._can_store()
        if refused is not None:
            return refused
        category = data.get('category') or self.CREDENTIAL_MAPPINGS.get(key_name, {}).get('category', 'general')
        if not await self.secrets_manager.set(
                key_name, value, category=str(category)[:50],
                is_sensitive=self._is_sensitive(key_name, data.get('is_sensitive', True))):
            return web.json_response({'error': 'Failed to store credential'}, status=500)
        logger.info(f"Credential {key_name} stored by {request['user'].username}")
        return web.json_response({'success': True, 'key': key_name})

    def _is_sensitive(self, key_name: str, requested) -> bool:
        """Known secrets stay encrypted even if the client says otherwise."""
        return bool(requested) or self.CREDENTIAL_MAPPINGS.get(key_name, {}).get('is_sensitive', False)

    async def api_update_credential(self, request: web.Request) -> web.Response:
        """Update an existing credential"""
        key = request.match_info['key']
        if not self.db_pool:
            return web.json_response({'error': 'Database not available'}, status=503)
        try:
            data = await request.json()
            fields = {c: data[c] for c in _EDITABLE_COLUMNS if c in data}
            value = data.get('value')
        except (ValueError, TypeError):
            return web.json_response({'error': 'Invalid request body'}, status=400)
        if value and not isinstance(value, str):
            return web.json_response({'error': 'value must be a string'}, status=400)
        if not fields and not value:
            return web.json_response({'error': 'No updates provided'}, status=400)

        try:
            async with self.db_pool.acquire() as conn:
                row = await conn.fetchrow(
                    "SELECT category, is_sensitive FROM secure_credentials WHERE key_name = $1", key)
                if not row:
                    return web.json_response({'error': 'Credential not found'}, status=404)
            if value:
                refused = self._can_store()
                if refused is not None:
                    return refused
                if not await self.secrets_manager.set(
                        key, value, category=row['category'],
                        is_sensitive=self._is_sensitive(key, row['is_sensitive'])):
                    return web.json_response({'error': 'Failed to store credential'}, status=500)
            if fields:
                assignments = ', '.join(f'{c} = ${i}' for i, c in enumerate(fields, 2))
                async with self.db_pool.acquire() as conn:
                    await conn.execute(
                        f"UPDATE secure_credentials SET {assignments}, updated_at = NOW() "
                        "WHERE key_name = $1", key, *fields.values())
        except Exception as e:
            logger.error(f"Error updating credential {key}: {e}")
            return web.json_response({'error': 'Failed to update credential'}, status=500)

        logger.info(f"Credential {key} updated by {request['user'].username}")
        return web.json_response({'success': True})

    async def api_delete_credential(self, request: web.Request) -> web.Response:
        """Remove credential value (soft delete - sets to PLACEHOLDER)"""
        key = request.match_info['key']

        if not self.db_pool:
            return web.json_response({'error': 'Database not available'}, status=503)

        try:
            async with self.db_pool.acquire() as conn:
                await conn.execute("""
                    UPDATE secure_credentials
                    SET encrypted_value = 'PLACEHOLDER',
                        value_hash = NULL,
                        updated_at = NOW()
                    WHERE key_name = $1
                """, key)

            # Clear cache
            if self.secrets_manager:
                self.secrets_manager.clear_cache()

            return web.json_response({'success': True})

        except Exception as e:
            logger.error(f"Error deleting credential {key}: {e}")
            return web.json_response({'error': 'Database error'}, status=500)

    async def api_get_stats(self, request: web.Request) -> web.Response:
        """Get credential statistics"""
        logger.info(f"Getting stats - db_pool: {self.db_pool is not None}")

        if not self.db_pool:
            return web.json_response({
                'total': 0,
                'configured': 0,
                'required': 0,
                'required_configured': 0,
                'is_bootstrap_mode': True,
                'has_encryption': self._has_encryption()
            })

        try:
            async with self.db_pool.acquire() as conn:
                row = await conn.fetchrow("""
                    SELECT
                        COUNT(*) as total,
                        COUNT(*) FILTER (WHERE encrypted_value != 'PLACEHOLDER') as configured,
                        COUNT(*) FILTER (WHERE is_required = TRUE) as required,
                        COUNT(*) FILTER (WHERE is_required = TRUE AND encrypted_value != 'PLACEHOLDER') as required_configured
                    FROM secure_credentials
                    WHERE is_active = TRUE
                """)

                return web.json_response({
                    'total': row['total'],
                    'configured': row['configured'],
                    'required': row['required'],
                    'required_configured': row['required_configured'],
                    'is_bootstrap_mode': self.secrets_manager is None or getattr(self.secrets_manager, '_bootstrap_mode', True),
                    'has_encryption': self._has_encryption()
                })

        except Exception as e:
            logger.error(f"Error getting stats: {e}", exc_info=True)
            return web.json_response({'error': 'Database error'}, status=500)

    async def api_get_categories(self, request: web.Request) -> web.Response:
        """Get credential categories"""
        if not self.db_pool:
            # Return default categories
            return web.json_response([
                {'category': 'security', 'display_name': 'Security', 'icon': 'fa-shield-alt', 'color': '#dc3545'},
                {'category': 'wallet', 'display_name': 'Wallet', 'icon': 'fa-wallet', 'color': '#6f42c1'},
                {'category': 'exchange', 'display_name': 'Exchange', 'icon': 'fa-exchange-alt', 'color': '#fd7e14'},
                {'category': 'database', 'display_name': 'Database', 'icon': 'fa-database', 'color': '#20c997'},
                {'category': 'api', 'display_name': 'API', 'icon': 'fa-plug', 'color': '#0d6efd'},
                {'category': 'notification', 'display_name': 'Notification', 'icon': 'fa-bell', 'color': '#ffc107'},
            ])

        try:
            async with self.db_pool.acquire() as conn:
                rows = await conn.fetch("""
                    SELECT category, display_name, description, icon, color
                    FROM credential_categories
                    ORDER BY sort_order
                """)
                return web.json_response([dict(row) for row in rows])

        except Exception as e:
            logger.error(f"Error getting categories: {e}")
            return web.json_response([], status=200)

    async def api_import_from_env(self, request: web.Request) -> web.Response:
        """Import credentials from the environment into the encrypted store"""
        refused = self._can_store()
        if refused is not None:
            return refused

        imported, errors = 0, []
        for key_name, meta in self.CREDENTIAL_MAPPINGS.items():
            value = os.getenv(key_name)
            # The encryption key must not live next to the data it encrypts.
            if key_name == 'ENCRYPTION_KEY' or not value or value.startswith('your_'):
                continue
            if value.startswith('gAAAAAB'):
                value = await self.secrets_manager.get_async(key_name, log_access=False)
                if not value:
                    errors.append(f'{key_name}: encrypted with a different key')
                    continue
            if await self.secrets_manager.set(key_name, value, category=meta['category'],
                                              is_sensitive=meta.get('is_sensitive', True)):
                imported += 1
            else:
                errors.append(f'{key_name}: could not be stored')
        logger.info(f"{request['user'].username} imported {imported} credential(s) from the environment")
        return web.json_response({'success': not errors, 'imported': imported, 'errors': errors})

    async def api_validate_credentials(self, request: web.Request) -> web.Response:
        """Validate all credentials"""
        if not self.db_pool:
            return web.json_response({'error': 'Database not available'}, status=503)

        try:
            async with self.db_pool.acquire() as conn:
                rows = await conn.fetch("""
                    SELECT key_name, encrypted_value, is_required
                    FROM secure_credentials
                    WHERE is_active = TRUE
                """)

                invalid = []
                for row in rows:
                    if row['is_required'] and row['encrypted_value'] == 'PLACEHOLDER':
                        invalid.append(row['key_name'])

                return web.json_response({
                    'all_valid': len(invalid) == 0,
                    'invalid_count': len(invalid),
                    'missing_required': invalid
                })

        except Exception as e:
            logger.error(f"Validation failed: {e}")
            return web.json_response({'error': 'Database error'}, status=500)

    # ==================== Trade Records Management ====================

    async def _get_table_count(self, conn, table_name: str) -> int:
        """Get record count for a table, returns -1 if table doesn't exist"""
        try:
            exists = await conn.fetchval("""
                SELECT EXISTS (
                    SELECT FROM information_schema.tables
                    WHERE table_name = $1
                )
            """, table_name)

            if not exists:
                return -1

            count = await conn.fetchval(f"SELECT COUNT(*) FROM {table_name}")
            return count
        except Exception as e:
            logger.debug(f"Error getting count for {table_name}: {e}")
            return -1

    async def api_get_trade_stats(self, request: web.Request) -> web.Response:
        """Get trade record counts for all modules"""
        if not self.db_pool:
            return web.json_response({'error': 'Database not available'}, status=503)

        try:
            results = {
                'modules': {},
                'total_records': 0
            }

            async with self.db_pool.acquire() as conn:
                for module, tables in TRADE_TABLES.items():
                    module_data = {
                        'tables': {},
                        'total': 0
                    }

                    for table_type, table_name in tables.items():
                        count = await self._get_table_count(conn, table_name)
                        module_data['tables'][table_name] = {
                            'type': table_type,
                            'count': count,
                            'exists': count >= 0
                        }
                        if count > 0:
                            module_data['total'] += count
                            results['total_records'] += count

                    results['modules'][module] = module_data

            return web.json_response(results)

        except Exception as e:
            logger.error(f"Error getting trade stats: {e}")
            return web.json_response({'error': 'Database error'}, status=500)

    async def _clear_tables(self, request: web.Request, modules: list, require_phrase: bool) -> web.Response:
        if not self.db_pool:
            return web.json_response({'error': 'Database not available'}, status=503)
        try:
            data = await request.json() if request.body_exists else {}
            dry_run = bool(data.get('dry_run', False))
            confirmation = data.get('confirmation', '')
        except (ValueError, AttributeError):
            return web.json_response({'error': 'Invalid request body'}, status=400)
        if require_phrase and not dry_run and confirmation != 'DELETE ALL TRADES':
            return web.json_response({
                'error': 'Confirmation required',
                'message': 'Send {"confirmation": "DELETE ALL TRADES"} to confirm'
            }, status=400)

        try:
            # Deleting the row of a real holding would leave a position no
            # engine knows about, and therefore no way to exit it.
            live = await open_live_positions(self.db_pool)
            blocked = {m: n for m, n in live.items()
                       if n != 0 and {'copy_trading': 'copytrading'}.get(m, m) in modules}
            cleared = {}
            async with self.db_pool.acquire() as conn:
                async with conn.transaction():
                    for module in modules:
                        for table_type, table in TRADE_TABLES[module].items():
                            count = await self._get_table_count(conn, table)
                            if count < 0:
                                continue
                            cleared.setdefault(module, []).append(
                                {'table': table, 'type': table_type, 'records': count})
                    if blocked and not dry_run:
                        return web.json_response({
                            'error': 'Open live positions exist; close them before clearing records',
                            'open_live_positions': blocked,
                        }, status=409)
                    if not dry_run:
                        names = [t['table'] for tables in cleared.values() for t in tables]
                        for name in names:
                            await conn.execute(f"TRUNCATE TABLE {name} CASCADE")
        except Exception as e:
            logger.error(f"Error clearing trades: {e}")
            return web.json_response({'error': 'Nothing was cleared: database error'}, status=500)

        if not dry_run:
            logger.warning(f"{request['user'].username} cleared trade records of: {', '.join(cleared)}")
        total = sum(t['records'] for tables in cleared.values() for t in tables)
        body = {'dry_run': dry_run, 'total_records': total, 'open_live_positions': blocked}
        if require_phrase:
            body['modules_cleared'] = [
                {'module': m, 'tables_cleared': tables, 'records': sum(t['records'] for t in tables)}
                for m, tables in cleared.items()]
        else:
            body.update(module=modules[0], tables_failed=[],
                        tables_cleared=cleared.get(modules[0], []))
        return web.json_response(body)

    async def api_clear_trades_module(self, request: web.Request) -> web.Response:
        """Clear trade records for a specific module"""
        module = request.match_info['module']
        if module not in TRADE_TABLES:
            return web.json_response({
                'error': 'Unknown module',
                'available_modules': list(TRADE_TABLES.keys())
            }, status=400)
        return await self._clear_tables(request, [module], require_phrase=False)

    async def api_clear_all_trades(self, request: web.Request) -> web.Response:
        """Clear ALL trade records from all modules"""
        return await self._clear_tables(request, list(TRADE_TABLES), require_phrase=True)


def setup_credentials_routes(app: web.Application, db_pool, jinja_env, secrets_manager=None):
    """Setup credentials routes on the application"""
    routes = CredentialsRoutes(app, db_pool, jinja_env, secrets_manager)
    routes.setup_routes()
    return routes
