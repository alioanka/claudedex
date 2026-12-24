/* main.js: the page shell. Mode badge, alerts drawer, sidebar, bot controls. */
(function () {
    'use strict';
    const $ = id => document.getElementById(id);

    // ---- polling that stops while the tab is hidden ----

    function poll(fn, ms) {
        const tick = () => { if (!document.hidden) fn(); };
        fn();
        setInterval(tick, ms);
        document.addEventListener('visibilitychange', tick);
    }

    async function getJson(url) {
        const r = await fetch(url, { headers: { Accept: 'application/json' } });
        if (!r.ok) throw new Error('HTTP ' + r.status);
        return r.json();
    }

    // ---- role: controls the server would refuse are not offered (ui.css) ----

    getJson('/api/auth/session').then(d => document.body.classList.add('role-' + d.user.role)).catch(() => {});

    // ---- trading mode ----

    // LIVE if any enabled module resolves to live. A failed read is UNKNOWN,
    // never DRY RUN: the operator must not be told it is safe by default.
    function renderMode(modules) {
        const el = $('bot-mode-badge');
        const txt = $('bot-mode-text');
        const on = modules ? modules.filter(m => m.enabled) : [];
        const live = on.filter(m => m.dry_run === false);
        el.classList.remove('is-live', 'is-dry', 'is-unknown');
        if (!modules || !modules.length) {
            el.classList.add('is-unknown');
            txt.textContent = 'MODE UNKNOWN';
            el.title = 'Module modes could not be read. Treat every module as live.';
        } else if (live.length) {
            el.classList.add('is-live');
            txt.textContent = 'LIVE: ' + (live.length > 2 ? live.length + ' modules' : live.map(m => m.name).join(', '));
            el.title = 'Real money at risk in: ' + live.map(m => m.name).join(', ');
        } else {
            el.classList.add('is-dry');
            txt.textContent = 'DRY RUN';
            el.title = 'No enabled module sends real orders. All P&L shown is simulated.';
        }
    }

    function renderRunning(modules) {
        const on = modules.filter(m => m.enabled);
        const up = on.filter(m => m.running);
        const el = $('botStatus');
        el.classList.remove('online', 'offline', 'partial');
        el.classList.add(!up.length ? 'offline' : up.length < on.length ? 'partial' : 'online');
        el.querySelector('.status-text').textContent = up.length + ' of ' + on.length + ' engines running';
    }

    async function refreshStatus() {
        try {
            const [core, aux] = await Promise.all([
                getJson('/api/control-center/overview'),
                getJson('/api/aux-modules/overview').catch(() => null),
            ]);
            const modules = core.modules || [];
            renderMode(modules.concat((aux && aux.data) || []));
            renderRunning(modules);
            const kill = !!core.killswitch;
            $('killswitch-banner').hidden = !kill;
            document.body.classList.toggle('killswitch-on', kill);
        } catch (e) {
            renderMode(null);
            const el = $('botStatus');
            el.classList.remove('online', 'partial');
            el.classList.add('offline');
            el.querySelector('.status-text').textContent = 'Dashboard unreachable';
        }
    }

    // ---- alerts drawer: breaker trips, open sentinel anomalies, approvals ----

    async function refreshAlerts() {
        const get = url => getJson(url).catch(() => null);
        const [breaker, sentinel, proposals] = await Promise.all([
            get('/api/circuit-breaker/active'), get('/api/module-data/sentinel'), get('/api/proposals/pending')]);
        const items = [];

        const trips = (breaker && breaker.active) || [];
        const banner = $('cb-alert-banner');
        banner.hidden = !trips.length;
        if (trips.length) {
            $('cb-alert-banner-text').textContent = 'Circuit breaker tripped, new entries paused: '
                + trips.map(t => t.module + ' (' + Number(t.pct_loss).toFixed(2) + '% loss)').join(', ');
        }
        const frozen = breaker && breaker.entries_frozen;
        $('freeze-banner').hidden = !frozen;
        $('freeze-banner-text').textContent = frozen || '';
        if (frozen) items.push({ level: 'error', title: 'New live entries are frozen', text: frozen, href: '/module/capital_guard' });
        trips.forEach(t => items.push({ level: 'error', title: 'Circuit breaker: ' + t.module,
            text: Number(t.pct_loss).toFixed(2) + '% loss, new entries paused', href: '/proposals#orchestrator', at: t.tripped_at }));

        const table = ((sentinel && sentinel.tables) || []).find(t => t.table === 'sentinel_anomalies');
        ((table && table.rows) || []).filter(r => !r.resolved_at && !r.acknowledged_at).slice(0, 20)
            .forEach(r => items.push({ level: r.severity === 'critical' ? 'error' : r.severity === 'info' ? 'info' : 'warning',
                title: r.detector + ': ' + r.subject, text: r.message, href: '/module/sentinel', at: r.last_seen_at }));

        const pending = proposals && proposals.data ? Object.values(proposals.data)
            .reduce((n, rows) => n + (Array.isArray(rows) ? rows.length : 0), 0) : 0;
        if (pending) items.push({ level: 'info', title: pending + ' proposal' + (pending > 1 ? 's' : '') + ' waiting for approval',
            text: 'Nothing changes until you approve.', href: '/proposals' });

        const failed = [breaker, sentinel, proposals].filter(x => !x).length;
        const badge = $('notificationBadge');
        badge.textContent = items.length > 99 ? '99+' : items.length;
        badge.hidden = !items.length;
        $('notificationContent').innerHTML =
            (failed ? '<div class="empty-state">' + failed + ' alert source(s) could not be read.</div>' : '')
            + (items.length ? items.map(i => '<a class="alert-item ' + i.level + '" href="' + i.href + '"><strong>'
                + escHtml(i.title) + '</strong><span>' + escHtml(i.text) + '</span>'
                + (i.at ? '<time>' + escHtml(formatTimeAgo(i.at)) + '</time>' : '') + '</a>').join('')
                : failed ? '' : '<div class="empty-state">Nothing needs attention.</div>');
    }

    // ---- bot controls ----

    const ACTIONS = {
        start: { url: '/api/bot/start', ask: 'Resume all trading modules?\nThe kill switch, if set, stays set.' },
        stop: { url: '/api/bot/stop', ask: 'Pause all trading modules?\nNo new live orders are sent until you resume. Watch open live positions: some modules cannot close them while paused.' },
        restart: { url: '/api/bot/restart', ask: 'Restart all modules?\nPositions are not managed while engines restart.' },
    };

    async function run(url) {
        try {
            const r = await apiPost(url, {});
            showToast(r.success ? 'success' : 'error', r.message || r.error || (r.success ? 'Done' : 'Request failed'));
        } catch (e) {
            showToast('error', 'Request failed: ' + e.message);
        }
        refreshStatus();
    }

    window.controlBot = async function (action) {
        if (action !== 'emergency') {
            if (await uiConfirm(ACTIONS[action].ask)) run(ACTIONS[action].url);
            return;
        }
        const ok = await confirmDialog({
            title: 'Activate the kill switch?', danger: true, ok: 'Stop all live trading', typed: 'STOP',
            body: 'Futures and Solana are asked to close their open positions first. Then every module stops sending live orders, including exits, '
                + 'so real positions of other modules stay open and have to be closed by hand.\n\n'
                + 'To resume, delete logs/.killswitch on the server and restart the bot.',
        });
        if (!ok) return;
        let r;
        try { r = await apiPost('/api/bot/emergency-exit', {}); } catch (e) { r = { message: 'The request failed: ' + e.message + '. Stop the bot process on the server.' }; }
        // Stays on screen until dismissed: it says which real positions are left.
        confirmDialog({ title: r.success ? 'Kill switch set' : 'Kill switch: check now', body: r.message || r.error, ok: 'Understood', danger: !r.success });
        refreshStatus();
    };

    // ---- shell wiring ----

    document.addEventListener('DOMContentLoaded', () => {
        const body = document.body;
        const mobile = () => window.innerWidth < 1024;
        const closeNav = () => body.classList.remove('nav-open');

        if (localStorage.getItem('sidebarCollapsed') === 'true') body.classList.add('nav-collapsed');
        $('menuToggle').onclick = () => {
            if (mobile()) body.classList.toggle('nav-open');
            else localStorage.setItem('sidebarCollapsed', body.classList.toggle('nav-collapsed'));
        };
        $('sidebarOverlay').onclick = closeNav;

        // Sections remember their state; the one holding the current page is always open.
        document.querySelectorAll('.nav-section').forEach(s => {
            const key = 'nav:' + s.dataset.section;
            if (!s.querySelector('.active') && localStorage.getItem(key) === 'closed') s.open = false;
            s.addEventListener('toggle', () => localStorage.setItem(key, s.open ? 'open' : 'closed'));
        });
        const active = document.querySelector('.sidebar a.active');
        if (active) active.scrollIntoView({ block: 'nearest' });
        const tab = document.querySelector('.page-tabs a.active');
        if (tab) tab.parentElement.scrollLeft = tab.offsetLeft - 40;

        const panels = [['notificationBell', 'notificationPanel'], ['userMenuBtn', 'userMenuDropdown']];
        panels.forEach(([btn, panel]) => {
            $(btn).onclick = e => {
                e.stopPropagation();
                panels.forEach(([, p]) => { if (p !== panel) $(p).hidden = true; });
                $(panel).hidden = !$(panel).hidden;
            };
        });
        document.addEventListener('click', e => panels.forEach(([, p]) => { if (!$(p).contains(e.target)) $(p).hidden = true; }));
        document.addEventListener('keydown', e => {
            if (e.key === 'Escape') { panels.forEach(([, p]) => { $(p).hidden = true; }); closeNav(); }
        });

        $('logoutBtn').onclick = async () => {
            await apiPost('/api/auth/logout', {}).catch(() => null);
            location.href = '/login';
        };

        poll(refreshStatus, 15000);
        poll(refreshAlerts, 60000);
    });
})();
