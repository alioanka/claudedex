"""Removes credentials from text that is about to be shown or logged."""
import re

_MASK = '[redacted]'
_RULES = (
    # user:password@ in any URL or DSN
    (re.compile(r'(?<=://)[^\s/@:]*:[^\s/@]+(?=@)'), _MASK),
    # Telegram bot token
    (re.compile(r'(?<!\d)\d{6,12}:[A-Za-z0-9_-]{30,}'), _MASK),
    # Query parameters that are only sometimes secret, so not matched in free text
    (re.compile(r'([?&](?:token|dkey|key|auth)=)[^\s"\'&]{6,}', re.I), r'\1' + _MASK),
    # key=value and "key": "value"
    (re.compile(r'((?:api[-_]?key|apikey|(?:access|auth|bot|csrf)[-_]?token|secret|password|passwd|'
                r'private[-_ ]?key|signature|jwt)["\']?\s*[=:]\s*["\']?)(?!\[redacted\])[^\s"\'&,;}\])]{6,}', re.I),
     r'\1' + _MASK),
    (re.compile(r'(Bearer\s+)[A-Za-z0-9._~+/=-]{8,}', re.I), r'\1' + _MASK),
    (re.compile(r'(Authorization["\']?\s*[=:]\s*["\']?Basic\s+)[A-Za-z0-9+/=]{6,}', re.I), r'\1' + _MASK),
    # A raw EVM key next to the word; without it 64 hex digits are a tx hash
    (re.compile(r'(private[-_ ]?key\W{1,3}(?:is\s+)?)(?:0x)?[0-9a-f]{64}\b', re.I), r'\1' + _MASK),
    # Providers that put the key in the path: .../v2/<key>, .../v3/<key>
    (re.compile(r'(https?://|wss?://)([\w.-]+(?::\d+)?)((?:/(?:v\d+|rpc|ws|api-token))*/)[A-Za-z0-9_-]{20,}'),
     r'\1\2\3' + _MASK),
    (re.compile(r'(rpc\.ankr\.com/(?:[\w-]+/)+)[A-Za-z0-9]{20,}'), r'\1' + _MASK),
    (re.compile(r'(/api/webhooks/\d+/)[A-Za-z0-9_-]{20,}'), r'\1' + _MASK),
    # Fernet ciphertext, and provider key prefixes
    (re.compile(r'\bgAAAAA[A-Za-z0-9_=-]{20,}'), _MASK),
    (re.compile(r'\bsk-[A-Za-z0-9_-]{16,}'), _MASK),
    (re.compile(r'\bAIza[A-Za-z0-9_-]{30,}'), _MASK),
)


def redact_secrets(text: str) -> str:
    for pattern, replacement in _RULES:
        text = pattern.sub(replacement, text)
    return text
