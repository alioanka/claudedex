"""What the settings, the logs and the documents say must match the code."""
import json
import logging
import os
import re
import subprocess
import sys
from pathlib import Path

import asyncpg
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]


def test_console_colours_stay_out_of_the_json_log():
    from monitoring.logger import ColoredFormatter, JsonFormatter
    record = logging.LogRecord('x', logging.INFO, __file__, 1, 'hello', None, None)
    assert '\033[' in ColoredFormatter('%(levelname)s %(message)s').format(record)
    assert json.loads(JsonFormatter().format(record))['level'] == 'INFO'


def test_no_secret_has_a_default_in_the_config_models():
    from config.config_manager import APIConfig
    assert not [name for name in APIConfig.model_fields if 'secret' in name]


def test_scripts_named_in_code_and_guides_exist():
    files = [p for d in ('auth', 'config', 'core', 'data', 'modules', 'monitoring', 'security', 'scripts')
             for p in (ROOT / d).rglob('*') if p.suffix in ('.py', '.md', '.sh')]
    files += [*(ROOT / 'docs').glob('*.md'), *(ROOT / 'docs/security').glob('*.md'), ROOT / 'CLAUDE.md']
    missing = {(str(p.relative_to(ROOT)), name) for p in files
               for name in re.findall(r'(?<![\w/])scripts/[a-z_0-9]+\.(?:py|sh)', p.read_text())
               if not (ROOT / name).exists()}
    assert not missing


def test_key_import_self_test_passes():
    done = subprocess.run([sys.executable, 'scripts/verify_and_import_rpcs.py', '--mock'],
                          cwd=ROOT, capture_output=True, text=True, timeout=60)
    assert done.returncode == 0, done.stdout[-500:]


async def test_update_credential_uses_the_configured_database(monkeypatch, capsys):
    from scripts import update_credential
    seen = {}

    async def create_pool(**kwargs):
        seen.update(kwargs)
        raise ConnectionRefusedError

    monkeypatch.setattr(asyncpg, 'create_pool', create_pool)
    for key, value in {'DB_HOST': 'db', 'DB_PORT': '6000', 'DB_NAME': 'other',
                       'DB_USER': 'u', 'DB_PASSWORD': 'p'}.items():
        monkeypatch.setenv(key, value)
    with pytest.raises(ConnectionRefusedError):
        await update_credential.list_credentials()
    assert (seen['host'], seen['port'], seen['database']) == ('db', 6000, 'other')


def test_every_solana_setting_the_engine_reads_can_be_stored():
    from modules.solana_trading.config.solana_config_manager import CONFIG_KEY_MAPPING
    core = ROOT / 'modules/solana_trading/core'
    read = set(re.findall(r'cfg\("(\w+)"', (core / 'solana_engine.py').read_text()))
    read |= set(re.findall(r'\bget\("((?:jupiter|pumpfun)_\w+)"', (core / 'exits.py').read_text()))
    assert read and read <= set(CONFIG_KEY_MAPPING)


def test_ports_and_modules_agree_in_code_environment_and_guide():
    env = (ROOT / '.env.example').read_text()
    flags = set(re.findall(r'enabled_env_var="(\w+)_MODULE_ENABLED"', (ROOT / 'main.py').read_text()))
    assert flags == set(re.findall(r'^(\w+)_MODULE_ENABLED=', env, re.M))
    guide = (ROOT / 'CLAUDE.md').read_text()
    listed = {name.strip(): port for port, name in re.findall(r'\| (8\d{3}) \| ([a-z_]+)', guide)}
    assert {f.lower() for f in flags} == set(listed)
    ports = {name.lower(): port for name, port in re.findall(r'^(\w+)_HEALTH_PORT=(\d+)', env, re.M)}
    assert ports and all(listed[name] == port for name, port in ports.items() if name in listed)


def test_a_module_flag_changed_in_env_survives_a_container_restart():
    bot = yaml.safe_load((ROOT / 'docker-compose.yml').read_text())['services']['trading-bot']
    assert not [name for name in bot['environment'] if name.endswith('_MODULE_ENABLED')]


@pytest.mark.parametrize('env, expected', [
    ('', 'true'), ('DEX_MODULE_ENABLED=false\n', ''), ('DEX_MODULE_ENABLED=true\n', '')])
def test_docker_turns_dex_on_only_when_env_is_silent(tmp_path, env, expected):
    (tmp_path / '.env').write_text(env)
    stub = tmp_path / 'python'
    stub.write_text('#!/bin/sh\n[ "$1" = main.py ] && echo "[$DEX_MODULE_ENABLED]"\nexit 0\n')
    stub.chmod(0o755)
    # `id` as a non-root user skips the part that changes owners.
    (tmp_path / 'id').write_text('#!/bin/sh\necho 1000\n')
    (tmp_path / 'id').chmod(0o755)
    out = subprocess.run(['sh', str(ROOT / 'scripts/docker-entrypoint.sh'), 'main.py'], text=True, capture_output=True,
                         env={'PATH': f'{tmp_path}:/usr/bin:/bin', 'APP_DIR': str(tmp_path)})
    assert out.stdout == f'[{expected}]\n', out.stderr


@pytest.mark.requires_db
async def test_setting_descriptions_after_all_migrations():
    """Runs on a temporary copy of the migrated table."""
    try:
        conn = await asyncpg.connect(
            host=os.getenv('DB_HOST', '127.0.0.1'), port=int(os.getenv('DB_PORT', '5432')),
            user=os.getenv('DB_USER', 'bot_user'), password=os.getenv('DB_PASSWORD', ''),
            database=os.getenv('DB_NAME', 'tradingbot'), timeout=3)
    except (OSError, TimeoutError, asyncpg.PostgresError) as e:
        pytest.skip(f'no usable Postgres: {e}')
    try:
        if not await conn.fetchval("SELECT to_regclass('public.config_settings') IS NOT NULL"):
            pytest.skip('no migrated schema')
        await conn.execute(
            'CREATE TEMP TABLE config_settings (LIKE public.config_settings INCLUDING ALL);'
            'INSERT INTO pg_temp.config_settings SELECT * FROM public.config_settings')
        values = 'SELECT config_type, key, value FROM config_settings ORDER BY 1, 2'
        old = await conn.fetch(values)
        sql = (ROOT / 'migrations/169_settings_descriptions.sql').read_text()
        await conn.execute(sql)
        assert {tuple(r) for r in old} <= {tuple(r) for r in await conn.fetch(values)}
        rows = await conn.fetch('SELECT config_type, key, description FROM config_settings ORDER BY 1, 2')
        await conn.execute(sql)
        assert rows == await conn.fetch('SELECT config_type, key, description FROM config_settings ORDER BY 1, 2')
    finally:
        await conn.close()
    text = {(r['config_type'], r['key']): r['description'] or '' for r in rows}
    # core/allocation_guard.py: a budget of 0 is no limit.
    for module in ('sniper', 'arbitrage', 'futures'):
        assert '0 = no limit' in text['allocation_guard_config', f'budget_usd_{module}']
    internal = re.compile(r'\bwave-?f?\d|sibling agent|adjudicat|\b(FUT|AI)-[A-Z]{2}-\d|\bBUG-\d', re.I)
    assert not [key for key, value in text.items() if internal.search(value)]
