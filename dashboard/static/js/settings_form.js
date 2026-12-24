/* settings_form.js: the module settings pages.
 *
 * A page holds <div id="settingsForm"></div> and its fields as JSON in
 * <script type="application/json" id="settingsSpec">:
 *   { save, prefix, type, module, sections: [{ title, note, type, closed, fields: [
 *     { k, type, label, unit, help, d, min, max, int, opts, lines, json, wide, live, optional, module, abs, fraction }]}]}
 *
 * type      config_settings.config_type of the row (field, else section, else page)
 * d         what the engine uses while no row exists
 * live      the value that lets real orders through; switching to it needs a typed LIVE
 * optional  a number that may be blank
 * abs       stored with either sign, shown positive
 * fraction  shown in percent; older rows hold a fraction (0.003)
 * as        the name the module endpoint uses for the key, if different
 * module    always save through the module endpoint, which validates it
 */
(function () {
    'use strict';
    const spec = JSON.parse(document.getElementById('settingsSpec').textContent);
    const root = document.getElementById('settingsForm');
    const fields = spec.sections.flatMap(s => s.fields.map(f => Object.assign(f, { type: f.type || s.type || spec.type, id: 'f_' + (f.type || s.type || spec.type) + '_' + f.k })));
    const MASK = '********';
    const known = {};    // type/key -> { value, row }
    let canWrite = true;

    const kind = f => (typeof f.d === 'boolean' ? 'bool' : f.json ? 'json' : f.lines ? 'lines'
        : typeof f.d === 'number' || f.optional ? 'number' : 'text');
    const at = f => known[f.type + '/' + f.k];
    const el = f => document.getElementById(f.id);

    function parseLines(v) {
        if (Array.isArray(v)) return v;
        try { const list = JSON.parse(v); if (Array.isArray(list)) return list; } catch (e) { /* plain text */ }
        return String(v || '').replace(/[[\]'"]/g, '').split(/[\n,]/).map(x => x.trim()).filter(Boolean);
    }

    // Stored value -> the form the page compares and sends.
    function normal(f, v) {
        switch (kind(f)) {
            case 'bool': return v === true || /^(true|1|yes|on)$/i.test(String(v));
            case 'number': {
                if (v === '' || v === null || v === undefined) return null;
                const n = f.abs ? Math.abs(Number(v)) : Number(v);
                return f.fraction && n < 0.05 ? +(n * 100).toPrecision(12) : n;
            }
            case 'lines': return parseLines(v);
            case 'json': return typeof v === 'string' ? JSON.parse(v || '{}') : v || {};
            default: return v === null || v === undefined ? '' : String(v);
        }
    }

    function read(f) {
        const input = el(f);
        switch (kind(f)) {
            case 'bool': return input.checked;
            case 'number': return input.value.trim() === '' ? null : Number(input.value);
            case 'lines': return parseLines(input.value);
            case 'json': return JSON.parse(input.value.trim() || '{}');
            default: return input.value.trim();
        }
    }

    function show(f, v) {
        const input = el(f);
        const secret = v === MASK;
        if (kind(f) === 'bool') input.checked = v;
        else if (kind(f) === 'lines') input.value = v.join('\n');
        else if (kind(f) === 'json') input.value = JSON.stringify(v, null, 2);
        else {
            // A stored value outside the list must stay visible, not turn into the first option.
            if (f.opts && !f.opts.some(o => o[0] === v)) input.add(new Option(v + ' (not supported)', v));
            input.value = secret || v === null ? '' : v;
            if (secret) input.placeholder = 'Saved. Leave blank to keep it.';
        }
    }

    function control(f) {
        const attrs = `id="${f.id}" data-key="${f.k}" aria-describedby="${f.id}_h"`;
        if (kind(f) === 'bool') return `<input class="form-check-input" type="checkbox" role="switch" ${attrs}>`;
        if (kind(f) === 'lines' || kind(f) === 'json') return `<textarea class="form-control font-monospace" rows="4" spellcheck="false" ${attrs}></textarea>`;
        if (f.opts) return `<select class="form-select" ${attrs}>${f.opts.map(o => `<option value="${escHtml(o[0])}">${escHtml(o[1])}</option>`).join('')}</select>`;
        if (kind(f) === 'number') {
            const range = ['min', 'max'].map(a => (f[a] === undefined ? '' : ` ${a}="${f[a]}"`)).join('');
            return `<div class="sf-unit"><input class="form-control" type="number" step="${f.int ? 1 : 'any'}"${range}${f.optional ? '' : ' required'} ${attrs}>${f.unit ? `<span>${escHtml(f.unit)}</span>` : ''}</div>`;
        }
        return `<input class="form-control" type="text" ${attrs}>`;
    }

    function fieldHtml(f) {
        const live = f.live === undefined ? '' : ' <span class="badge badge-live">real money</span>';
        const text = `<label class="form-label" for="${f.id}">${escHtml(f.label)}</label>${live}`;
        const help = `<div class="form-text" id="${f.id}_h">${escHtml(f.help || '')} <span class="sf-key">${escHtml(f.k)}</span></div>`;
        return `<div class="sf-field${f.live === undefined ? '' : ' sf-live'}${f.lines || f.json || f.wide ? ' sf-wide' : ''}">`
            + (kind(f) === 'bool' ? `<div class="sf-switch form-switch">${control(f)}<div>${text}</div></div>` : text + control(f)) + help + '</div>';
    }

    function render() {
        root.innerHTML = '<form novalidate>' + spec.sections.map(s => `<details class="section-card sf-section"${s.closed ? '' : ' open'}>
            <summary class="section-title">${escHtml(s.title)}</summary>
            ${s.note ? `<p class="sf-note">${escHtml(s.note)}</p>` : ''}
            <div class="sf-grid">${s.fields.map(fieldHtml).join('')}</div></details>`).join('')
            + '<div class="sf-bar" hidden><span role="status"></span><button type="button" class="btn btn-secondary" data-act="undo">Discard</button>'
            + '<button class="btn btn-primary">Save changes</button></div></form>';
        const form = root.querySelector('form');
        form.addEventListener('input', updateBar);
        form.addEventListener('change', updateBar);
        form.onsubmit = e => { e.preventDefault(); save(); };
        root.querySelector('[data-act=undo]').onclick = () => { fields.forEach(f => show(f, at(f).value)); updateBar(); };
    }

    const same = (a, b) => JSON.stringify(a) === JSON.stringify(b);

    function changes() {
        return fields.filter(f => {
            let v;
            try { v = read(f); } catch (e) { return true; }
            if (at(f).value === MASK && v === '') return false;
            return !same(v, at(f).value);
        });
    }

    function updateBar() {
        const list = canWrite && fields.every(at) ? changes() : [];
        fields.forEach(f => el(f).closest('.sf-field').classList.toggle('sf-changed', list.includes(f)));
        const bar = root.querySelector('.sf-bar');
        bar.hidden = !list.length;
        bar.querySelector('span').textContent = list.length + ' unsaved change' + (list.length > 1 ? 's' : '');
    }

    async function load() {
        const types = [...new Set(fields.map(f => f.type))];
        const got = await Promise.all(types.map(t => apiGet('/api/config/' + encodeURIComponent(t))));
        got.forEach((d, i) => {
            if (!d.success) throw new Error(d.error || 'settings could not be read');
            const rows = Object.fromEntries(d.settings.map(r => [r.key, r]));
            fields.filter(f => f.type === types[i]).forEach(f => {
                const row = rows[f.k];
                let value = f.d;
                if (row) { try { value = normal(f, row.value); } catch (e) { /* unreadable: the engine uses its default too */ } }
                else value = normal(f, f.d);
                known[f.type + '/' + f.k] = { value, row };
            });
        });
        fields.forEach(f => show(f, at(f).value));
        updateBar();
    }

    // A new row takes its type from its first value, so 10 must arrive as 10.0 where decimals are allowed.
    const literal = (f, v) => (typeof v === 'number' && !at(f).row && !f.int && Number.isInteger(v) ? v + '.0' : JSON.stringify(v));
    const post = (url, body) => apiRequest(url, { method: 'POST', body });

    async function save() {
        const list = changes();
        for (const f of list) {
            try { read(f); el(f).setCustomValidity(''); } catch (e) { el(f).setCustomValidity('Not valid JSON'); }
            if (!el(f).checkValidity()) {
                el(f).closest('details').open = true;
                el(f).reportValidity();
                return;
            }
        }
        const risky = list.filter(f => f.live !== undefined && read(f) === f.live);
        if (risky.length && !(await confirmDialog({
            title: 'Allow real orders?', danger: true, ok: 'Allow', typed: 'LIVE',
            body: risky.map(f => f.label).join('\n') + '\n\nEvery other live switch and safety gate still has to agree before this module trades real money. Losses are possible.',
        }))) return;

        const wanted = list.map(f => [f, read(f)]);
        const errors = [];
        const groups = {};
        wanted.forEach(([f, v]) => {
            const direct = at(f).row && !f.module;
            const url = direct ? '/api/config/' + encodeURIComponent(f.type) : spec.save;
            (groups[url] = groups[url] || []).push(JSON.stringify(direct ? f.k : (spec.prefix || '') + (f.as || f.k)) + ':'
                + literal(f, v));
        });
        const button = root.querySelector('.sf-bar .btn-primary');
        button.disabled = true;
        for (const [url, pairs] of Object.entries(groups)) {
            const body = '{' + pairs.join(',') + '}';
            try {
                const r = await post(url, url === spec.save ? body : `{"updates":${body}}`);
                if (!r.success) errors.push(...(r.errors && Object.keys(r.errors).length
                    ? Object.entries(r.errors).map(([k, why]) => k + ': ' + why) : [r.error || 'request refused']));
            } catch (e) { errors.push(e.message); }
        }
        button.disabled = false;
        try {
            await load();
        } catch (e) { errors.push('The saved values could not be read back: ' + e.message); }
        // Trust what is stored, not what was answered.
        const lost = wanted.filter(([f, v]) => at(f).value !== MASK && !same(at(f).value, v));
        if (!errors.length && lost.length) errors.push('Not stored: ' + lost.map(([f]) => f.label).join(', '));
        lost.forEach(([f, v]) => show(f, v));
        updateBar();
        if (errors.length) showToast('error', errors.join('\n'));
        else showToast('success', spec.saved || 'Saved. A running module uses it from its next settings refresh.');
    }

    render();
    document.addEventListener('DOMContentLoaded', async () => {
        if (spec.module) DryRunWidget.init(spec.module);
        try {
            const [me] = await Promise.all([apiGet('/api/auth/session').catch(() => null), load()]);
            canWrite = !(me && me.user && me.user.role === 'viewer');
            root.querySelectorAll('input, select, textarea').forEach(i => { i.disabled = !canWrite; });
        } catch (e) {
            root.innerHTML = `<div class="alert alert-danger">Settings could not be loaded: ${escHtml(e.message)}</div>`;
        }
    });
    window.addEventListener('beforeunload', e => { if (root.querySelector('.sf-bar:not([hidden])')) e.preventDefault(); });
})();
