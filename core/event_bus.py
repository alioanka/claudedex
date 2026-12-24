"""In-process publish/subscribe used by the DEX engine."""

import asyncio
import inspect
import logging
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Callable, Dict, List, Optional

logger = logging.getLogger(__name__)

MAX_QUEUE = 10_000
HANDLER_TIMEOUT = 30.0


class EventType(Enum):
    """System event types"""
    # Market events
    NEW_PAIR_DETECTED = "new_pair_detected"
    PRICE_UPDATE = "price_update"
    VOLUME_SURGE = "volume_surge"
    LIQUIDITY_CHANGE = "liquidity_change"
    UNUSUAL_VOLUME = "unusual_volume"
    
    # Trading events
    OPPORTUNITY_FOUND = "opportunity_found"
    POSITION_OPENED = "position_opened"
    POSITION_CLOSED = "position_closed"
    POSITION_UPDATED = "position_updated"
    ORDER_PLACED = "order_placed"
    ORDER_FILLED = "order_filled"
    ORDER_CANCELLED = "order_cancelled"
    
    # Risk events
    HIGH_RISK_DETECTED = "high_risk_detected"
    RUG_PULL_DETECTED = "rug_pull_detected"
    RUG_PULL_WARNING = "rug_pull_warning"
    STOP_LOSS_TRIGGERED = "stop_loss_triggered"
    TAKE_PROFIT_HIT = "take_profit_hit"

    # Whale events
    WHALE_MOVEMENT = "whale_movement"
    WHALE_ACCUMULATION = "whale_accumulation"

    # MEV events
    SANDWICH_DETECTED = "sandwich_detected"
    
    # System events
    SYSTEM_STARTED = "system_started"
    SYSTEM_STOPPED = "system_stopped"
    ERROR_OCCURRED = "error_occurred"
    WARNING_RAISED = "warning_raised"
    
    # ML events
    MODEL_RETRAINED = "model_retrained"
    PREDICTION_MADE = "prediction_made"
    PATTERN_DETECTED = "pattern_detected"
    
    # Portfolio events
    REBALANCE_NEEDED = "rebalance_needed"
    PORTFOLIO_UPDATED = "portfolio_updated"
    DAILY_LIMIT_REACHED = "daily_limit_reached"
    
    # Alert events
    ALERT_TRIGGERED = "alert_triggered"
    NOTIFICATION_SENT = "notification_sent"


@dataclass
class Event:
    event_type: EventType
    data: Any = None
    source: Optional[str] = None
    timestamp: datetime = field(default_factory=lambda: datetime.now(timezone.utc))


class EventBus:
    """Handlers run one event at a time, in emit order. A slow or failing
    handler is logged and never stops the bus."""

    def __init__(self):
        self.subscribers: Dict[EventType, List[Callable]] = defaultdict(list)
        self.event_queue: "asyncio.Queue[Event]" = asyncio.Queue(maxsize=MAX_QUEUE)
        self.stats = {'events_emitted': 0, 'events_processed': 0, 'events_failed': 0, 'events_dropped': 0}
        self._worker: Optional[asyncio.Task] = None

    @property
    def is_running(self) -> bool:
        return self._worker is not None and not self._worker.done()

    def subscribe_sync(self, event_type: EventType, handler: Callable) -> None:
        self.subscribers[event_type].append(handler)

    async def start(self) -> None:
        if not self.is_running:
            self._worker = asyncio.create_task(self._run(), name="event_bus")

    async def stop(self, timeout: float = 5.0) -> None:
        """Deliver what is queued, for at most `timeout` seconds, then stop."""
        if self._worker is None:
            return
        if self.is_running:
            try:
                await asyncio.wait_for(self.event_queue.join(), timeout)
            except asyncio.TimeoutError:
                logger.warning("Event bus stopped with %d undelivered events", self.event_queue.qsize())
        self._worker.cancel()
        await asyncio.gather(self._worker, return_exceptions=True)
        self._worker = None

    async def emit(self, event: Event) -> None:
        """Never blocks the caller: with a full queue the event is dropped."""
        self.stats['events_emitted'] += 1
        if not self.subscribers.get(event.event_type):
            return
        try:
            self.event_queue.put_nowait(event)
        except asyncio.QueueFull:
            self.stats['events_dropped'] += 1
            if self.stats['events_dropped'] % 1000 == 1:
                logger.error("Event queue full, dropped %d events so far", self.stats['events_dropped'])

    async def _run(self) -> None:
        while True:
            event = await self.event_queue.get()
            try:
                for handler in tuple(self.subscribers.get(event.event_type, ())):
                    await self._deliver(handler, event)
                self.stats['events_processed'] += 1
            finally:
                self.event_queue.task_done()

    async def _deliver(self, handler: Callable, event: Event) -> None:
        try:
            result = handler(event)
            if inspect.isawaitable(result):
                await asyncio.wait_for(result, HANDLER_TIMEOUT)
        except Exception as e:
            self.stats['events_failed'] += 1
            logger.error("Handler %s failed on %s: %r",
                         getattr(handler, '__qualname__', handler), event.event_type.value, e)

    def get_statistics(self) -> Dict[str, int]:
        return {**self.stats, 'queue_size': self.event_queue.qsize(),
                'subscribers_count': sum(map(len, self.subscribers.values()))}
