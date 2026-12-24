"""Tail of the module logs for the dashboard's /logs page."""
import json
import os
import re
from pathlib import Path
from typing import Dict, List

from security.redaction import redact_secrets

_TAIL_BYTES = 256 * 1024
_TIMESTAMP = re.compile(r'^(\d{4}-\d\d-\d\d[ T]\d\d:\d\d:\d\d(?:[,.]\d+)?)')
_LEVEL = re.compile(r'\b(DEBUG|INFO|WARNING|ERROR|CRITICAL)\b')


def _tail(path: Path) -> List[str]:
    with open(path, 'rb') as f:
        size = f.seek(0, os.SEEK_END)
        f.seek(max(0, size - _TAIL_BYTES))
        lines = f.read().decode('utf-8', 'replace').splitlines()
    return lines[1:] if size > _TAIL_BYTES else lines


def tail_logs(root: Path, limit: int, module: str = '', level: str = '') -> List[Dict[str, str]]:
    """Newest `limit` lines of logs/<module>/*.log, secrets redacted.

    `module` only selects among directories that exist under `root`; it is
    never used to build a path.
    """
    entries = []
    for directory in sorted(p for p in root.iterdir() if p.is_dir()) if root.is_dir() else []:
        if module and module not in (directory.name, directory.name.replace('_trading', '').replace('_analysis', '')):
            continue
        for path in sorted(directory.glob('*.log')):
            if path.is_symlink():
                continue
            try:
                lines = _tail(path)
            except OSError:
                continue
            timestamp = ''
            for line in lines[-limit:] if not level else lines:
                if not line.strip():
                    continue
                message, line_level = line, ''
                if line.startswith('{'):
                    try:
                        record = json.loads(line)
                        line_level = str(record.get('level', ''))
                        timestamp = str(record.get('timestamp') or record.get('time') or timestamp)
                    except (ValueError, AttributeError):
                        pass
                match = _TIMESTAMP.match(line)
                if match:  # continuation lines (tracebacks) keep the previous one
                    timestamp = match[1]
                line_level = line_level or (m[1] if (m := _LEVEL.search(line[:160])) else 'INFO')
                if level and line_level != level:
                    continue
                entries.append({'module': directory.name, 'file': path.name, 'timestamp': timestamp,
                                'level': line_level, 'message': message})
    entries.sort(key=lambda e: e['timestamp'].replace('T', ' ').replace('.', ','), reverse=True)
    return [{**e, 'message': redact_secrets(e['message'][:4000])} for e in entries[:limit]]
