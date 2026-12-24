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
        if page.name not in ('base.html', 'login.html', 'users.html'):
            assert '{% extends "base.html" %}' in page.read_text(), page.name


def test_mode_is_never_guessed_as_dry_run():
    assert 'MODE UNKNOWN' in (ROOT / 'static/js/main.js').read_text()


def test_user_page_offers_the_roles_that_exist():
    page = (ROOT / 'templates/users.html').read_text()
    offered = set(re.findall(r"'(admin|operator|viewer|trader)'|value=\"(admin|operator|viewer|trader)\"", page))
    assert {a or b for a, b in offered} == {r.value for r in UserRole}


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
