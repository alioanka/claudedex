"""Guards for the dashboard UI: rendering, escaping, helpers, risky controls."""
import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest
from jinja2 import Environment, FileSystemLoader, Undefined

from auth.models import UserRole

ROOT = Path(__file__).resolve().parents[2] / 'dashboard'
TEMPLATES = sorted((ROOT / 'templates').glob('*.html'))
SCRIPTS = sorted((ROOT / 'static/js').glob('*.js'))
UI_JS = ROOT / 'static/js/ui.js'
node = pytest.mark.skipif(not shutil.which('node'), reason='node not installed')


class Loose(Undefined):
    """Lets a page render without the values its route would pass."""
    def __getattr__(self, name):
        if name.startswith('__'):
            raise AttributeError(name)
        return self

    def __html__(self):
        return ''


def render(name, **ctx):
    env = Environment(loader=FileSystemLoader(str(ROOT / 'templates')), autoescape=True, undefined=Loose)
    env.policies['json.dumps_kwargs'] = {'default': lambda o: None}
    return env.get_template(name).render(asset_version='1', **ctx)


def run_js(body):
    """Evaluate ui.js with a stub DOM, then print the JSON value of `body`."""
    stub = '''
const window = globalThis; const noop = () => {};
globalThis.document = { cookie: 'csrf_token=tok', addEventListener: noop, getElementById: () => null };
globalThis.location = { origin: 'http://x', href: 'http://x/a', pathname: '/a' };
globalThis.sessionStorage = globalThis.localStorage = { getItem: () => null, setItem: noop, removeItem: noop };
globalThis.addEventListener = noop;
'''
    code = stub + (ROOT / 'static/js/timezone.js').read_text() + UI_JS.read_text() + f'\nconsole.log(JSON.stringify({body}));'
    out = subprocess.run(['node', '-e', code], capture_output=True, text=True, timeout=30)
    assert out.returncode == 0, out.stderr[-1500:]
    return json.loads(out.stdout.splitlines()[-1])


@pytest.mark.parametrize('page', TEMPLATES, ids=lambda p: p.name)
def test_page_renders_and_its_scripts_parse(page, tmp_path):
    html = render(page.name, page='control_center')
    if not shutil.which('node'):
        return
    for i, script in enumerate(re.findall(r'<script>(.*?)</script>', html, re.S)):
        f = tmp_path / f'{i}.js'
        f.write_text(script)
        out = subprocess.run(['node', '--check', str(f)], capture_output=True, text=True)
        assert out.returncode == 0, out.stderr[:600]


@pytest.mark.parametrize('page', TEMPLATES + SCRIPTS, ids=lambda p: p.name)
def test_no_third_party_scripts_and_no_blocking_dialogs(page):
    text = page.read_text()
    assert not re.search(r'<(?:script|link)[^>]+(?:src|href)=["\'](?:https?:)?//', text)
    assert not re.search(r'(?<![\w.$])(?:alert|confirm|prompt)\(', text)


@pytest.mark.parametrize('page', TEMPLATES, ids=lambda p: p.name)
def test_pages_do_not_shadow_the_shared_helpers(page):
    assert not re.search(r'function (?:escHtml|escJs|showToast|formatCurrency|getCsrfToken|copyTokenAddress)\(', page.read_text())


def test_referenced_static_files_exist():
    for page in TEMPLATES:
        for path in re.findall(r'(?:src|href)="/static/([^"?]+)', page.read_text()):
            assert (ROOT / 'static' / path).is_file(), f'{page.name}: {path}'
    css = (ROOT / 'static/vendor/fontawesome/css/all.min.css').read_text()
    for font in set(re.findall(r'url\(\.\./(webfonts/[\w.-]+\.woff2)', css)):
        assert (ROOT / 'static/vendor/fontawesome' / font).is_file(), font


def test_links_and_api_calls_have_a_route():
    from unittest.mock import MagicMock
    from monitoring.enhanced_dashboard import DashboardEndpoints
    dashboard = DashboardEndpoints(config={})
    dashboard._setup_credentials_routes(db_pool=MagicMock())
    routes = []
    for resource in dashboard.app.router.resources():
        info = resource.get_info()
        routes.append(info.get('pattern') or re.compile(re.escape(info.get('path') or info['prefix'])))
    fills = ('1', 'dex', '00000000-0000-0000-0000-000000000000')
    missing = set()
    for page in TEMPLATES + SCRIPTS:
        for url in re.findall(r'''(?<!\+ )(?<!\+)[`'"](/[a-zA-Z][^`'"\s<>]*)[`'"]''', page.read_text()):
            url = re.split(r'[?#]', url)[0]
            # An address ending in / is completed by the code around it.
            if url.startswith(('/static/', '/data/')) or url.endswith('/') or url == '/api/orchestrator/recommendations/${recId}/${action}':
                continue
            tries = [re.sub(r'\$\{[^}]*\}|\{\{.*?\}\}', fill, url) for fill in fills]
            if not any(r.fullmatch(t) for r in routes for t in tries):
                missing.add((page.name, url))
    assert not sorted(missing)


# Names and texts that come from a blockchain, a news feed or a log file.
UNTRUSTED = r'(?:symbol|token_symbol|token_name|token_address|title|headline|reason|exit_reason|close_reason|error|message|question|market_question|wallet_address|reasoning|description)'


@pytest.mark.parametrize('page', TEMPLATES + SCRIPTS, ids=lambda p: p.name)
def test_untrusted_fields_are_escaped_in_html(page):
    raw = []
    for literal in re.findall(r'innerHTML\s*\+?=\s*(.*?);\n', page.read_text(), re.S):
        raw += re.findall(r'\$\{\s*\w+\.' + UNTRUSTED + r"\s*(?:\|\|[^}]*)?\}", literal)
    assert not raw


@node
def test_escaping_helpers():
    out = run_js('''[escHtml('<img src=x onerror="a">\\'&'), escJs("');alert(1)//"), escHtml(null), escHtml(0),
        safeUrl('javascript:alert(1)'), safeUrl('https://a.b/c')]''')
    assert out[0] == '&lt;img src=x onerror=&quot;a&quot;&gt;&#39;&amp;'
    assert "'" not in out[1] and '&#39;)' not in out[1]
    assert out[2] == '' and out[3] == '0'
    assert 'javascript' not in out[4] and out[5] == 'https://a.b/c'


@node
def test_money_keeps_its_sign_and_small_prices_their_digits():
    out = run_js("[formatCurrency(-1.86), fmtUsd(2, 2, true), formatPrice(0.00000123), formatPrice(null)]")
    assert out == ['-$1.86', '+$2.00', '$0.00000123', '—']


@node
def test_csv_cells_cannot_start_a_formula():
    src = UI_JS.read_text()
    assert 'downloadCsv' in src
    out = run_js('''(() => { let text; globalThis.downloadBlob = (name, b) => { text = b; };
        globalThis.Blob = class { constructor(p) { this.p = p.join(''); } };
        globalThis.URL = { createObjectURL: b => { text = b.p; return ''; }, revokeObjectURL() {} };
        document.createElement = () => ({ click() {}, remove() {}, style: {} }); document.body = { appendChild() {} };
        downloadCsv('a.csv', [['=1+1', -5]]); return typeof text === 'string' ? text : text && text.p; })()''')
    assert "'=1+1" in out and "'-5" not in out


def test_risky_controls_need_a_typed_word():
    ui, main = UI_JS.read_text(), (ROOT / 'static/js/main.js').read_text()
    assert re.search(r"confirmGoLive.*?typed: 'LIVE'", ui, re.S)
    assert re.search(r"typed: 'STOP'.*?/api/bot/emergency-exit", main, re.S)
    for name in ('static/js/dry_run_widget.js', 'static/js/control_center.js', 'templates/modules.html'):
        assert 'confirmGoLive(' in (ROOT / name).read_text(), name


def test_layout_shows_mode_and_kill_switch_on_every_page():
    html = render('base.html', page='logs')
    assert 'id="modeBadge"' in html or 'mode-badge' in html
    assert "controlBot('emergency')" in html
    for section in ('Overview', 'Trading', 'Intelligence', 'Operations', 'Settings'):
        assert section in html
    for page in TEMPLATES:
        if page.name not in ('base.html', 'login.html'):
            assert '{% extends "base.html" %}' in page.read_text(), page.name


def test_mode_is_never_guessed_as_dry_run():
    assert 'MODE UNKNOWN' in (ROOT / 'static/js/main.js').read_text()


def test_user_page_offers_the_roles_that_exist():
    page = (ROOT / 'templates/users.html').read_text()
    offered = set(re.findall(r"'(admin|operator|viewer|trader)'|value=\"(admin|operator|viewer|trader)\"", page))
    assert {a or b for a, b in offered} == {r.value for r in UserRole}
    assert re.search(r'id="nuPass"[^>]*minlength="12"', page) and '12 characters' in page
    assert 'require_2fa' in page and 'totp_uri' in page


def test_no_invented_risk_figures():
    page = (ROOT / 'templates/dashboard.html').read_text()
    assert '* 0.05' not in page and 'startingBalance = 400' not in page
    assert 'Validation Score' not in (ROOT / 'templates/simulator.html').read_text()


@node
def test_paper_and_real_trades_are_never_mixed():
    out = run_js('''(() => { const t = [{pnl: 1, is_simulated: true}, {pnl: 2, is_simulated: false}, {pnl: 3, dry_run: true}, {pnl: 4}];
        document.querySelector = () => null;
        return [oneBook(t).map(x => x.pnl), oneBook([t[0], t[3]]).map(x => x.pnl), oneBook(null)]; })()''')
    assert out == [[2], [1, 4], []]


def test_pages_with_trade_totals_use_one_book():
    for module in ('futures', 'solana', 'sniper', 'arbitrage', 'copytrading'):
        for kind in ('performance', 'trades'):
            assert 'oneBook(' in (ROOT / f'templates/{kind}_{module}.html').read_text(), (kind, module)


def test_sniper_pages_never_show_futures_trades():
    for page in ('performance_sniper', 'trades_sniper', 'performance_futures', 'trades_futures'):
        assert '/api/simulator/data' not in (ROOT / f'templates/{page}.html').read_text(), page


# ---- module settings pages: exactly the keys the engine reads ----

BREAKER = 'daily_loss_breaker_pct'


def settings_fields(page):
    """{(config_type, key): field} of a page built with settings_form.js."""
    spec = json.loads(re.search(r'id="settingsSpec">(.*?)</script>', (ROOT / 'templates' / page).read_text(), re.S)[1])
    fields = [((f.get('type') or s.get('type') or spec['type'], f['k']), f) for s in spec['sections'] for f in s['fields']]
    assert len(fields) == len(dict(fields)), 'a field is shown twice'
    return dict(fields)


def assert_same(fields, expected):
    """Same keys, and the same value while no row exists."""
    assert set(fields) == set(expected)
    assert {k: f['d'] for k, f in fields.items()} == expected


def breaker(config_type):
    from modules.orchestrator_ai.core.circuit_breaker import DEFAULT_THRESHOLD_PCT, _CONFIG_TYPE
    assert config_type in _CONFIG_TYPE.values()
    return {(config_type, BREAKER): DEFAULT_THRESHOLD_PCT}


def test_sniper_settings_match_the_engine():
    from modules.sniper.core.sniper_engine import DEFAULTS
    assert_same(settings_fields('settings_sniper.html'),
                {('sniper_config', k): v for k, v in DEFAULTS.items()} | breaker('sniper_config'))


def test_solana_settings_match_the_engine():
    from modules.solana_trading.config.solana_config_manager import CONFIG_KEY_MAPPING, SolanaConfigManager
    fields = settings_fields('settings_solana.html')
    source = ''.join(p.read_text() for p in (ROOT.parent / 'modules/solana_trading').rglob('*.py'))
    unused = {'enabled', 'rpc_timeout', 'max_retries', 'commitment', 'jupiter_tier', 'jupiter_auto_route',
              'jupiter_direct_only', 'pumpfun_min_liquidity', 'pumpfun_max_age', 'pumpfun_jito', 'pumpfun_jito_tip'}
    assert {(t, k) for k, (t, _) in CONFIG_KEY_MAPPING.items() if k not in unused} <= set(fields)
    for (config_type, key), field in fields.items():
        if key == BREAKER:
            continue
        assert re.search(rf"""['"]{key}['"]""", source), key
        # These two fall back to the general stop and target, not to a number.
        assert field['d'] == (None if key in ('jupiter_stop_loss', 'jupiter_take_profit')
                              else SolanaConfigManager.DEFAULTS.get(key, field['d'])), key


def test_futures_settings_match_the_engine():
    from modules.futures_trading.config.futures_config_manager import FuturesConfigManager
    expected = {(t.value, k): v for t, model in FuturesConfigManager.MODELS.items() for k, v in dict(model()).items()}
    assert_same(settings_fields('settings_futures.html'),
                expected | {('futures_config', 'entries_suppressed'): True} | breaker('futures_config'))
    # Two switches share this name; the module endpoint tells them apart.
    fields = settings_fields('settings_futures.html')
    assert fields['futures_config', 'entries_suppressed']['as'] == 'live_entries_suppressed'
    assert 'as' not in fields['futures_strategy', 'entries_suppressed']


def test_ai_settings_match_the_engine():
    from modules.ai_analysis.core.sentiment_engine import PARSERS, Settings
    engine = Settings()
    expected = {('ai_config', k): getattr(engine, k) for k in PARSERS if k != 'dry_run'}
    expected['ai_config', 'ai_symbols'] = ','.join(engine.ai_symbols)
    assert_same(settings_fields('settings_ai.html'), expected)


def test_arbitrage_settings_match_the_engine():
    from modules.arbitrage.main_arbitrage import ENGINES
    from modules.arbitrage.settings import ArbSettings

    class Asked(dict):
        def get(self, key, default=None):
            asked.add(key)
            return default

    asked = set()
    for chain in set(ENGINES) - {'solana'}:    # solana only observes
        ArbSettings.load(Asked(), chain)
    asked -= {'dry_run', 'min_profit_threshold'}    # the mode switch, an old name
    fields = {k: f for (_, k), f in settings_fields('settings_arbitrage.html').items()}
    assert set(fields) == asked | {f'{c}_enabled' for c in ENGINES} | {BREAKER}
    assert ArbSettings.load({k: f['d'] for k, f in fields.items()}, 'base') == ArbSettings.load({}, 'base')
    assert {c: fields[f'{c}_enabled']['d'] for c in ENGINES} == {c: on for c, (_, on) in ENGINES.items()}


def test_copy_settings_match_the_engine():
    import inspect
    from dataclasses import fields as members
    from modules.copy_trading import discovery_v3
    from modules.copy_trading.copy_settings import ALIASES, CopySettings
    from modules.copy_trading.shadow_simulator import load_config
    fields = {k: f for (_, k), f in settings_fields('settings_copytrading.html').items()}
    # Of two names for one setting the prefixed one wins.
    names = {v: k for k, v in ALIASES.items()}
    for member in members(CopySettings):
        key = names.get(member.name, member.name)
        assert fields.pop(key)['d'] == member.default, key
    source = inspect.getsource(discovery_v3.load_config) + inspect.getsource(load_config)
    read = set(re.findall(r"""["'](copy_v3_\w*[a-z]|copy_sm_\w+|copy_shadow_\w+|helius_\w+|discovery_min_swaps)["']""", source))
    assert set(fields) == read | {'target_wallets', BREAKER}


def test_advisor_settings_are_read_by_the_engine():
    from modules.advisor.core.models import Horizon, Market
    source = ''.join(p.read_text() for p in [*(ROOT.parent / 'modules/advisor').rglob('*.py'), ROOT.parent / 'core/llm_budget.py',
                                             ROOT.parent / 'monitoring/enhanced_dashboard.py'])
    built = {p + e.value for e in Horizon for p in ('levels_entry_mult_', 'levels_target_mult_', 'levels_stop_mult_', 'sim_horizon_days_')}
    built |= {p + e.value for e in Market for p in ('watchlist_', 'sim_cost_bps_')}
    keys = {k for _, k in settings_fields('advisor_settings.html')}
    assert built <= keys
    for key in keys - built:
        assert re.search(rf"""['"]{key}['"]""", source), key
    assert not keys & {'advisor_ml_daily_learning', 'max_sim_positions', 'advisor_telegram_bot_token'}


def test_switches_to_real_money_are_marked_and_off():
    live = set()
    for name in ('solana', 'sniper', 'futures', 'ai', 'arbitrage', 'copytrading'):
        for (_, key), field in settings_fields(f'settings_{name}.html').items():
            if 'live' in field:
                live.add(key)
                assert field['d'] is not field['live'], key
    assert live == {'jupiter_live_enabled', 'pumpfun_live_enabled', 'sniper_live_enabled', 'entries_suppressed',
                    'direct_trading', 'shadow_mode', 'live_execution_enabled', 'copy_v3_auto_promote_enabled'}
    assert "typed: 'LIVE'" in (ROOT / 'static/js/settings_form.js').read_text()


def test_removed_features_are_gone():
    for page in TEMPLATES + SCRIPTS:
        assert not re.search(r'\bdrift\b|triangular|zyberswap|heuristic_fallback', page.read_text(), re.I), page.name


def test_solana_pages_do_not_invent_a_sol_price():
    for page in ROOT.glob('templates/*solana.html'):
        assert not re.search(r'\|\| 200\b|\* 200\b|solPrice = 200\b', page.read_text()), page.name


def test_every_pnl_page_names_its_book():
    for page in ('performance.html', 'dashboard.html'):
        text = (ROOT / 'templates' / page).read_text() + (ROOT / 'static/js/performance.js').read_text()
        assert "showModuleBook('dex')" in text and 'all-modules' in text and 'markAllModules(response.data.basis)' in text
    assert 'showBook(perf.metrics.basis)' in (ROOT / 'templates/performance_ai.html').read_text()
    assert 'oneBook(' in (ROOT / 'templates/trades.html').read_text()
    for name in ('', '_futures', '_solana', '_sniper', '_copytrading'):
        assert 'positionBadge(pos)' in (ROOT / f'templates/positions{name}.html').read_text(), name


@node
def test_a_position_without_a_known_book_gets_no_badge():
    out = run_js('[positionBadge({}), positionBadge({is_simulated: true}), positionBadge({is_simulated: false})]')
    assert out[0] == '' and 'paper' in out[1] and 'real' in out[2]


def test_pages_show_recorded_figures_only():
    logs = (ROOT / 'templates/logs_ai.html').read_text()
    assert 'cost_usd' in logs and '$0.00' not in logs
    assert 'max_drawdown_usd' in (ROOT / 'templates/backtest_replay.html').read_text()
    assert 'coming soon' not in (ROOT / 'templates/performance_ai.html').read_text()
    script = (ROOT / 'static/js/performance.js').read_text()
    for shown in re.findall(r'class="(?:stat|metric)-value[^"]*" id="(\w+)"', (ROOT / 'templates/performance.html').read_text()):
        assert f"'{shown}'" in script, shown


def test_futures_pages_accept_a_position_without_take_profit():
    for page in ('dashboard_futures.html', 'positions_futures.html'):
        assert 'if (pos.take_profit)' in (ROOT / 'templates' / page).read_text(), page


def test_circuit_breaker_and_masked_values_are_explained():
    main = (ROOT / 'static/js/main.js').read_text()
    assert main.count('new entries paused') == 2 and 'trading halted' not in main.lower()
    assert 'Saved, not shown' in (ROOT / 'templates/settings_generic.html').read_text()


def test_role_decides_which_controls_are_offered():
    assert "'role-' + d.user.role" in (ROOT / 'static/js/main.js').read_text()
    assert '.role-viewer' in (ROOT / 'static/css/ui.css').read_text()
