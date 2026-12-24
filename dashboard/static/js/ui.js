/* ui.js: shared helpers, loaded in <head> before any page script.
 *
 * Token names, wallet labels and error strings come from chains and third
 * parties. Anything interpolated into innerHTML must go through:
 *   escHtml(v)  text or a quoted attribute
 *   escJs(v)    inside a quoted JS string in an on*="" attribute
 *   safeUrl(v)  the start of an href / src
 */
(function () {
    'use strict';

    const HTML_ESC = { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' };

    window.escHtml = function (v) {
        return v == null ? '' : String(v).replace(/[&<>"']/g, c => HTML_ESC[c]);
    };

    window.escJs = function (v) {
        return v == null ? '' : String(v).replace(/[^\w.\-:]/g,
            c => '\\u' + c.charCodeAt(0).toString(16).padStart(4, '0'));
    };

    window.safeUrl = function (v) {
        const s = String(v == null ? '' : v).trim();
        return /^(https?:\/\/|\/(?!\/)|#)/i.test(s) ? window.escHtml(s) : '#';
    };

    // ---- fetch: CSRF header, one CSRF retry, expired session -> /login ----

    const nativeFetch = window.fetch.bind(window);
    const MUTATING = ['POST', 'PUT', 'DELETE', 'PATCH'];
    let csrfToken = '';
    let leaving = false;

    window.getCsrfToken = function () {
        const m = document.cookie.match(/(?:^|;\s*)csrf_token=([^;]+)/);
        return m ? decodeURIComponent(m[1]) : csrfToken;
    };

    window.withCsrfHeaders = function (method, extra) {
        const h = Object.assign({ 'Content-Type': 'application/json' }, extra || {});
        if (method === undefined || MUTATING.includes(String(method).toUpperCase())) {
            h['X-CSRF-Token'] = window.getCsrfToken();
        }
        return h;
    };

    window.fetch = async function (input, init) {
        const raw = typeof input === 'string' ? input : (input && input.url) || String(input);
        const url = new URL(raw, location.origin);
        if (url.origin !== location.origin) return nativeFetch(input, init);

        const method = String((init && init.method) || (input && input.method) || 'GET').toUpperCase();
        const send = () => {
            if (!MUTATING.includes(method)) return nativeFetch(input, init);
            const headers = new Headers((init && init.headers) || (input && input.headers) || {});
            headers.set('X-CSRF-Token', window.getCsrfToken());
            return nativeFetch(input, Object.assign({}, init, { headers }));
        };

        let resp = await send();
        if (resp.status === 403 && MUTATING.includes(method)) {
            const body = await resp.clone().json().catch(() => null);
            if (body && (body.code === 'csrf' || /csrf/i.test(body.error || ''))) {
                const r = await nativeFetch('/api/auth/csrf');
                const d = r.ok ? await r.json().catch(() => null) : null;
                if (d && d.token) {
                    csrfToken = d.token;
                    resp = await send();
                }
            }
        }
        if (resp.status === 401 && url.pathname.startsWith('/api/')
                && !url.pathname.startsWith('/api/auth/') && location.pathname !== '/login' && !leaving) {
            leaving = true;
            location.href = '/login';
        }
        return resp;
    };

    window.csrfFetch = (url, options) => window.fetch(url, Object.assign({}, options,
        { headers: window.withCsrfHeaders((options || {}).method, (options || {}).headers) }));

    window.apiRequest = async function (url, options) {
        const resp = await window.csrfFetch(url, options);
        try {
            return await resp.json();
        } catch (e) {
            throw new Error('HTTP ' + resp.status + ' from ' + url);
        }
    };
    window.apiGet = url => window.apiRequest(url, { method: 'GET' });
    window.apiPost = (url, body) => window.apiRequest(url, { method: 'POST', body: JSON.stringify(body) });

    // Copy button next to an address; navigator.clipboard needs https or localhost.
    window.copyTokenAddress = async function (event, text) {
        event.preventDefault();
        event.stopPropagation();
        const btn = event.currentTarget;
        const icon = btn.innerHTML;
        try {
            await navigator.clipboard.writeText(text);
        } catch (e) {
            const area = document.createElement('textarea');
            area.value = text;
            document.body.appendChild(area);
            area.select();
            document.execCommand('copy');
            area.remove();
        }
        btn.innerHTML = '&#10003;';
        setTimeout(() => { btn.innerHTML = icon; }, 1500);
    };

    // ---- toasts ----

    const TYPES = { success: 'fa-circle-check', error: 'fa-circle-exclamation', warning: 'fa-triangle-exclamation', info: 'fa-circle-info' };

    // Accepts (type, message, ms) and (message, type, ms): both orders exist in pages.
    window.showToast = function (a, b, ms) {
        let type = 'info';
        let msg = a;
        if (a in TYPES && b !== undefined && !(b in TYPES)) { type = a; msg = b; }
        else if (b in TYPES) type = b;
        else if (b === true) type = 'error';
        ms = ms || (type === 'error' ? 9000 : 4500);

        const box = document.getElementById('toastContainer');
        if (!box) return;
        const el = document.createElement('div');
        el.className = 'ui-toast ' + type;
        el.setAttribute('role', type === 'error' ? 'alert' : 'status');
        el.innerHTML = '<i class="fas ' + TYPES[type] + '"></i><span></span>'
            + '<button type="button" aria-label="Dismiss"><i class="fas fa-xmark"></i></button>';
        el.querySelector('span').textContent = msg == null ? '' : String(msg);
        el.querySelector('button').onclick = () => el.remove();
        box.appendChild(el);
        while (box.children.length > 5) box.firstChild.remove();
        setTimeout(() => el.remove(), ms);
        // Many actions reload the page right after reporting; keep the message.
        sessionStorage.setItem('lastToast', JSON.stringify({ type, msg: String(msg), at: Date.now() }));
    };

    window.showNotification = window.showToast;

    window.addEventListener('DOMContentLoaded', () => {
        const last = JSON.parse(sessionStorage.getItem('lastToast') || 'null');
        sessionStorage.removeItem('lastToast');
        if (last && Date.now() - last.at < 2500) window.showToast(last.type, last.msg);
    });

    // Non-blocking stand-in for alert: colour follows the text.
    window.notify = msg => window.showToast(
        /fail|error|cannot|could not|invalid|unable|denied|required|not (found|available)/i.test(msg) ? 'error' : 'success', msg);

    // ---- dialogs ----

    /* confirmDialog({title, body, ok, danger, typed}) -> Promise<bool>
       typed: word the operator must type before the button unlocks.
       input: {label, value, type}: resolves to the string, or null when cancelled. */
    window.confirmDialog = function (opts) {
        return new Promise(resolve => {
            const d = document.createElement('dialog');
            d.className = 'ui-dialog';
            d.innerHTML = '<form method="dialog"><h2></h2><p class="ui-dialog-body"></p>'
                + '<label class="ui-dialog-field" hidden><span></span><input type="text" class="form-control" autocomplete="off"></label>'
                + '<div class="ui-dialog-actions"><button type="button" class="btn btn-secondary" value="cancel">Cancel</button>'
                + '<button type="submit" class="btn" value="ok"></button></div></form>';
            const input = d.querySelector('input');
            const ok = d.querySelector('button[value=ok]');
            d.querySelector('h2').textContent = opts.title || 'Confirm';
            d.querySelector('p').textContent = opts.body || '';
            ok.textContent = opts.ok || 'Confirm';
            ok.classList.add(opts.danger ? 'btn-danger' : 'btn-primary');
            if (opts.typed || opts.input) {
                const field = d.querySelector('label');
                field.hidden = false;
                field.querySelector('span').textContent = opts.typed ? 'Type ' + opts.typed + ' to continue' : opts.input.label;
                if (opts.input) { input.value = opts.input.value || ''; input.type = opts.input.type || 'text'; }
            }
            if (opts.typed) {
                ok.disabled = true;
                input.oninput = () => { ok.disabled = input.value.trim() !== opts.typed; };
            }
            let accepted = false;
            d.querySelector('form').onsubmit = () => { accepted = !ok.disabled; };
            d.querySelector('button[value=cancel]').onclick = () => d.close();
            d.addEventListener('close', () => {
                d.remove();
                resolve(opts.input ? (accepted ? input.value : null) : accepted);
            });
            document.body.appendChild(d);
            d.showModal();
            (opts.typed || opts.input ? input : d.querySelector('button[value=cancel]')).focus();
        });
    };

    // uiConfirm('Close this position?\n\nDetails') : first line is the question.
    window.uiConfirm = function (text) {
        const [title, ...rest] = String(text).split('\n');
        return window.confirmDialog({
            title, body: rest.join('\n').trim(), ok: 'Confirm',
            danger: /close|delete|remove|disable|reset|sell|live|clear|stop|pause|warning|deactivate/i.test(text),
        });
    };
    window.confirmGoLive = name => window.confirmDialog({
        title: 'Switch ' + name + ' to LIVE?', danger: true, ok: 'Go live', typed: 'LIVE',
        body: 'After its next restart this module sends real orders with real money. Losses are possible, up to everything it can access.',
    });
    window.showConfirmation = (title, body) => window.confirmDialog({ title, body, danger: true });

    // ---- formatting ----

    const num = v => (v === null || v === undefined || v === '' ? NaN : Number(v));

    const fmtUsd = window.fmtUsd = function (v, dp, signed) {
        const n = num(v);
        if (!isFinite(n)) return '—';
        const s = '$' + Math.abs(n).toLocaleString('en-US',
            { minimumFractionDigits: dp === undefined ? 2 : dp, maximumFractionDigits: dp === undefined ? 2 : dp });
        // Decide the sign from the rounded text so -0.001 is not shown as -$0.00.
        const zero = !/[1-9]/.test(s);
        return (n < 0 && !zero ? '-' : signed && n > 0 && !zero ? '+' : '') + s;
    };
    window.formatCurrency = (v, dp) => fmtUsd(v, dp);

    // Token prices span 1e-9 .. 1e5, so keep significant digits, not decimals.
    window.formatPrice = function (v) {
        const n = num(v);
        if (!isFinite(n)) return '—';
        if (n === 0) return '$0.00';
        const a = Math.abs(n);
        const dp = a >= 1000 ? 2 : a >= 1 ? 4 : Math.min(18, 3 - Math.floor(Math.log10(a)));
        return (n < 0 ? '-$' : '$') + a.toLocaleString('en-US', { minimumFractionDigits: 2, maximumFractionDigits: dp });
    };

    const formatNumber = window.formatNumber = function (v, dp) {
        const n = num(v);
        const d = dp === undefined ? 2 : dp;
        return isFinite(n) ? n.toLocaleString('en-US', { minimumFractionDigits: d, maximumFractionDigits: d }) : '—';
    };
    window.formatPercent = (v, dp) => (isFinite(num(v)) ? formatNumber(v, dp) + '%' : '—');

    const formatDuration = window.formatDuration = function (seconds) {
        const s = num(seconds);
        if (!isFinite(s) || s < 0) return '—';
        if (s < 60) return Math.round(s) + 's';
        if (s < 3600) return Math.floor(s / 60) + 'm ' + Math.round(s % 60) + 's';
        if (s < 86400) return Math.floor(s / 3600) + 'h ' + Math.floor(s % 3600 / 60) + 'm';
        return Math.floor(s / 86400) + 'd ' + Math.floor(s % 86400 / 3600) + 'h';
    };

    // Server timestamps are naive UTC; timezone.js parses them as such.
    const when = v => (typeof v === 'number' ? new Date(v) : window.parseUtcTimestamp(v));
    window.formatDate = function (v) {
        const d = when(v);
        return d ? d.toLocaleString('en-US', { month: 'short', day: 'numeric', hour: '2-digit', minute: '2-digit' }) : '—';
    };
    window.formatTime = function (v) {
        const d = when(v);
        return d ? d.toLocaleTimeString('en-US') : '—';
    };
    window.timeAgo = v => (when(v) ? formatDuration((Date.now() - when(v)) / 1000).replace(/^—$/, '0s') + ' ago' : '—');

    // ---- export ----

    /* rows: array of arrays, header first. Text cells that a spreadsheet would
       run as a formula are prefixed, because token names are untrusted. */
    window.downloadCsv = function (filename, rows) {
        const cell = v => {
            let s = v == null ? '' : String(v);
            if (typeof v !== 'number' && /^[=+\-@\t\r]/.test(s) && !/^[+-]?[\d.,]+%?$/.test(s)) s = "'" + s;
            return /[",\n\r]/.test(s) ? '"' + s.replace(/"/g, '""') + '"' : s;
        };
        window.downloadBlob(filename, new Blob(['\ufeff' + rows.map(r => r.map(cell).join(',')).join('\r\n')],
            { type: 'text/csv;charset=utf-8' }));
    };
    window.exportData = async function (format, endpoint) {
        const r = await fetch(endpoint + '?format=' + encodeURIComponent(format));
        if (!r.ok) {
            const d = await r.json().catch(() => ({}));
            window.showToast('error', 'Export failed: ' + (d.error || 'HTTP ' + r.status));
            return;
        }
        const ext = { excel: 'xlsx' }[format] || format;
        window.downloadBlob('report_' + new Date().toISOString().slice(0, 10) + '.' + ext, await r.blob());
    };
    window.downloadBlob = function (filename, blob) {
        const a = document.createElement('a');
        a.href = URL.createObjectURL(blob);
        a.download = filename;
        a.click();
        setTimeout(() => URL.revokeObjectURL(a.href), 1000);
    };

    // ---- charts ----

    const charts = {};
    window.createChart = function (canvasId, config) {
        const el = document.getElementById(canvasId);
        if (!el) return null;
        if (charts[canvasId]) charts[canvasId].destroy();
        charts[canvasId] = new Chart(el, config);
        return charts[canvasId];
    };

    if (window.Chart) {
        const css = getComputedStyle(document.documentElement);
        const tok = (name, fallback) => css.getPropertyValue(name).trim() || fallback;
        Chart.defaults.color = tok('--text-secondary', '#a3adbf');
        Chart.defaults.borderColor = 'rgba(255,255,255,0.06)';
        Chart.defaults.font.family = tok('--font-ui', 'system-ui, sans-serif');
        Chart.defaults.font.size = 11;
        Chart.defaults.animation = false;
        Chart.defaults.plugins.legend.labels.boxWidth = 10;
        Chart.defaults.plugins.tooltip.backgroundColor = '#0a0d13';
        Chart.defaults.plugins.tooltip.borderColor = 'rgba(255,255,255,0.14)';
        Chart.defaults.plugins.tooltip.borderWidth = 1;
    }
})();

// One fixed colour per category, so a series keeps its colour on every chart.
window.seriesColor = key => ({ risk_free_arb: '#35c48d', momentum: '#5b9bff', new_market: '#e8ac45' }[key] || '#8b96aa');

// ---- paper and real results ----

const isPaper = t => (t.is_simulated ?? t.dry_run) !== false;

// Says next to the page title whose numbers these are. basis: 'live' | 'paper'.
window.showBook = function (basis, onSwitch) {
    const title = document.querySelector('main .page-title, main h1');
    if (!title || !basis) return;
    let chip = document.getElementById('bookChip');
    if (!chip) {
        chip = document.createElement('span');
        chip.id = 'bookChip';
        title.append(' ', chip);
    }
    const live = basis === 'live';
    chip.innerHTML = '<span class="badge ' + (live ? 'badge-live">REAL RESULTS' : 'badge-dry">PAPER RESULTS') + '</span>'
        + (onSwitch ? ' <button type="button" class="btn btn-sm btn-secondary">Show ' + (live ? 'paper' : 'real') + '</button>' : '');
    if (onSwitch) chip.querySelector('button').onclick = onSwitch;
};

/* Keeps paper and real trades apart. Returns one of the two books: real trades
   once there are any, else paper, or what the user chose. reload re-reads the page. */
let chosenBook = null;
window.oneBook = function (trades, reload) {
    const books = { paper: [], live: [] };
    (trades || []).forEach(t => books[isPaper(t) ? 'paper' : 'live'].push(t));
    const both = books.paper.length && books.live.length;
    const basis = both ? chosenBook || 'live' : books.live.length ? 'live' : 'paper';
    showBook(basis, both && reload ? () => { chosenBook = basis === 'live' ? 'paper' : 'live'; reload(); } : null);
    return books[basis];
};
window.bookBadge = basis => basis ? ' <span class="badge ' + (basis === 'live' ? 'badge-live">real' : 'badge-dry">paper') + '</span>' : '';
// Badge of one open position; nothing when the module did not say.
window.positionBadge = p => typeof p.is_simulated === 'boolean' ? bookBadge(p.is_simulated ? 'paper' : 'live') : '';
// Chip for pages whose totals come from the server: the book the server used.
window.showModuleBook = async function (key) {
    const d = await apiGet('/api/control-center/overview').catch(() => ({}));
    showBook(((d.modules || []).find(m => m.key === key) || {}).basis);
};
// Charts that add up every module say so, with their own book.
window.markAllModules = basis => document.querySelectorAll('.all-modules').forEach(el => { el.innerHTML = '(all modules)' + bookBadge(basis); });
