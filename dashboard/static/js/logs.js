// /logs: newest lines of the module log files. Module and level are filtered
// on the server, the search box filters what was loaded.
document.addEventListener('DOMContentLoaded', () => {
    const $ = id => document.getElementById(id);
    let logs = [];

    // Most loggers write one JSON object per line; others write plain text.
    // Access-log messages hold unescaped quotes, so the line is not always valid JSON.
    function parse(row) {
        const raw = row.message || '';
        if (!raw.startsWith('{"timestamp"')) return row;
        let entry;
        try {
            entry = JSON.parse(raw);
        } catch (e) {
            const m = raw.match(/^\{"timestamp": "([^"]*)", "level": "(\w+)".*?"message": "(.*?)"(?:, "module": |$)/);
            if (!m) return row;
            entry = { timestamp: m[1], level: m[2], message: m[3] };
        }
        return { ...row, timestamp: entry.timestamp, level: entry.level, message: entry.message + (entry.exception ? '\n' + entry.exception : '') };
    }

    function render() {
        const term = $('logSearch').value.toLowerCase();
        const rows = logs.filter(l => l.message.toLowerCase().includes(term));
        $('logTableBody').innerHTML = rows.map(l => {
            const level = (l.level || 'INFO').toUpperCase();
            const tone = level === 'WARNING' ? 'warning' : level === 'ERROR' || level === 'CRITICAL' ? 'danger' : 'neutral';
            return `<tr><td class="nowrap">${escHtml((l.timestamp || '').replace(/,\d+$/, ''))}</td>
                <td>${escHtml(l.module)}</td><td><span class="badge badge-${tone}">${escHtml(level)}</span></td>
                <td class="log-message">${escHtml(l.message)}</td></tr>`;
        }).join('') || '<tr><td colspan="4" class="empty-state">No log lines match the filters.</td></tr>';
    }

    async function load() {
        const q = new URLSearchParams({ limit: 500 });
        if ($('logModuleFilter').value !== 'all') q.set('module', $('logModuleFilter').value);
        if ($('logLevelFilter').value !== 'all') q.set('level', $('logLevelFilter').value);
        try {
            const res = await apiGet('/api/logs?' + q);
            logs = (res.data || []).map(parse).map(l => ({ ...l, message: String(l.message || '') }));
            render();
        } catch (e) {
            if (!logs.length) $('logTableBody').innerHTML = `<tr><td colspan="4" class="error-state">Logs could not be read: ${escHtml(e.message)}</td></tr>`;
        }
    }

    $('logSearch').oninput = render;
    $('logLevelFilter').onchange = $('logModuleFilter').onchange = load;
    load();
    setInterval(() => { if (!document.hidden) load(); }, 30000);
});
