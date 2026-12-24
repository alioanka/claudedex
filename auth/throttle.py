"""In-memory failure throttle for login and password checks."""
import ipaddress
import time
from collections import OrderedDict, deque
from typing import Callable, Deque


def client_bucket(ip: str) -> str:
    """Throttle key for an address. IPv6 clients own a whole /64, so
    counting single addresses would give them unlimited attempts."""
    try:
        addr = ipaddress.ip_address(ip)
    except ValueError:
        return ip
    if addr.version == 6:
        if addr.ipv4_mapped:
            return str(addr.ipv4_mapped)
        return str(ipaddress.ip_network((addr, 64), strict=False).network_address)
    return str(addr)


class FailureThrottle:
    """Blocks a key after ``limit`` failures inside ``window`` seconds."""

    def __init__(self, limit: int = 5, window: float = 900,
                 max_keys: int = 10000,
                 clock: Callable[[], float] = time.monotonic):
        self.limit = limit
        self.window = window
        self.max_keys = max_keys
        self._clock = clock
        self._failures: "OrderedDict[str, Deque[float]]" = OrderedDict()

    def retry_after(self, key: str) -> int:
        """Seconds until ``key`` may try again; 0 when it may try now."""
        failures = self._failures.get(key)
        if not failures:
            return 0
        now = self._clock()
        while failures and now - failures[0] >= self.window:
            failures.popleft()
        if not failures:
            del self._failures[key]
            return 0
        if len(failures) < self.limit:
            return 0
        return max(1, int(self.window - (now - failures[0])))

    def record_failure(self, key: str) -> None:
        self._failures.setdefault(key, deque(maxlen=self.limit)).append(self._clock())
        self._failures.move_to_end(key)
        while len(self._failures) > self.max_keys:
            self._failures.popitem(last=False)

    def forgive_last(self, key: str) -> None:
        """Undo the newest failure. Earlier ones stay, so someone with one
        valid login cannot use it to keep clearing their guesses at another."""
        failures = self._failures.get(key)
        if failures:
            failures.pop()
