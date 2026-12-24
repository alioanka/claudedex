/* DRY RUN / LIVE switch at the top of each module settings page.
 * DryRunWidget.init('arbitrage')  module keys: arbitrage sniper copy_trading ai futures solana dex */
(function () {
    'use strict';

    function render(box, module, state) {
        const dry = !!state.effective_dry_run;
        box.innerHTML = `<div class="mode-switch ${dry ? '' : 'is-live'}">
            <div>
                <strong>Trading mode</strong> <span class="badge ${dry ? 'badge-dry' : 'badge-live'}">${dry ? 'DRY RUN' : 'LIVE'}</span>
                <p>${dry ? 'Orders are simulated. P&amp;L for this module is paper P&amp;L.' : 'This module sends real orders.'}
                ${state.db_value === null ? 'Set by the server environment.' : 'Set from the dashboard.'}
                A change applies after the module restarts.</p>
            </div>
            <button class="btn ${dry ? 'btn-danger' : 'btn-secondary'}">${dry ? 'Go live…' : 'Switch to dry run'}</button>
        </div>`;
        box.querySelector('button').onclick = async e => {
            if (dry && !(await confirmGoLive(module))) return;
            e.target.disabled = true;
            try {
                const r = await apiPost(`/api/modules/${module}/dry-run`, { dry_run: !dry });
                if (r.success === false || r.error) throw new Error(r.error || 'request refused');
                showToast('success', `${module} set to ${dry ? 'LIVE' : 'DRY RUN'}. Restart the module to apply it.`);
            } catch (err) {
                showToast('error', 'Mode not changed: ' + err.message);
            }
            refresh(box, module);
        };
    }

    async function refresh(box, module) {
        try {
            const r = await fetch(`/api/modules/${module}/dry-run`);
            if (!r.ok) throw new Error('HTTP ' + r.status);
            render(box, module, await r.json());
        } catch (err) {
            box.innerHTML = '<div class="alert alert-danger">Trading mode could not be read (' + escHtml(err.message)
                + '). Treat this module as live.</div>';
        }
    }

    window.DryRunWidget = {
        init(module) {
            const box = document.createElement('div');
            document.querySelector('.main-content > .container').prepend(box);
            refresh(box, module);
        },
    };
})();
