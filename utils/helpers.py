"""
Utility Helper Functions for ClaudeDex Trading Bot
Core utilities for data manipulation, formatting, calculations, and common operations
"""

import asyncio
import logging
import time
from decimal import Decimal
from typing import List, Union
from functools import wraps
import numpy as np

logger = logging.getLogger(__name__)

# ============= Decorators =============

def retry_async(max_retries: int = 3, delay: float = 1.0, exponential_backoff: bool = True):
    """Async retry decorator with exponential backoff"""
    def decorator(func):
        @wraps(func)
        async def async_wrapper(*args, **kwargs):  # Renamed from 'wrapper'
            last_exception = None
            for attempt in range(max_retries):
                try:
                    return await func(*args, **kwargs)
                except Exception as e:
                    last_exception = e
                    wait_time = delay * (2 ** attempt) if exponential_backoff else delay
                    logger.warning(f"Attempt {attempt + 1} failed: {e}. Retrying in {wait_time}s...")
                    await asyncio.sleep(wait_time)
            raise last_exception
        return async_wrapper
    return decorator

def measure_time(func):
    """Measure execution time decorator"""
    @wraps(func)
    async def async_wrapper(*args, **kwargs):
        start = time.perf_counter()
        try:
            result = await func(*args, **kwargs)
            return result
        finally:
            elapsed = time.perf_counter() - start
            logger.debug(f"{func.__name__} took {elapsed:.4f} seconds")
    
    @wraps(func)
    def sync_wrapper(*args, **kwargs):
        start = time.perf_counter()
        try:
            result = func(*args, **kwargs)
            return result
        finally:
            elapsed = time.perf_counter() - start
            logger.debug(f"{func.__name__} took {elapsed:.4f} seconds")
    
    return async_wrapper if asyncio.iscoroutinefunction(func) else sync_wrapper


# ============= Web3 Utilities =============


def wei_to_ether(wei: Union[int, str, Decimal]) -> Decimal:
    """Convert Wei to Ether"""
    return Decimal(str(wei)) / Decimal(10**18)

def ether_to_wei(ether: Union[float, str, Decimal]) -> int:
    """Convert Ether to Wei"""
    return int(Decimal(str(ether)) * Decimal(10**18))


# ============= Math & Financial Utilities =============

def calculate_percentage_change(old_value: Decimal, new_value: Decimal) -> Decimal:
    """Calculate percentage change between two values"""
    if old_value == 0:
        return Decimal(0)
    return ((new_value - old_value) / old_value) * 100

def calculate_slippage(expected_price: Decimal, actual_price: Decimal) -> Decimal:
    """Calculate slippage percentage"""
    if expected_price == 0:
        return Decimal(0)
    return abs((actual_price - expected_price) / expected_price) * 100


def calculate_moving_average(values: List[float], window: int) -> float:
    """Calculate simple moving average"""
    if len(values) < window:
        return float(np.mean(values))
    return float(np.mean(values[-window:]))

def calculate_ema(values: List[float], period: int) -> List[float]:
    """Calculate Exponential Moving Average"""
    if not values or period <= 0:
        return []
    
    ema = []
    multiplier = 2 / (period + 1)
    
    # Start with SMA for first value
    if len(values) >= period:
        ema.append(sum(values[:period]) / period)
    else:
        ema.append(sum(values) / len(values))
    
    # Calculate EMA for rest
    for i in range(1, len(values)):
        if i < period:
            ema.append(sum(values[:i+1]) / (i+1))
        else:
            ema.append((values[i] * multiplier) + (ema[-1] * (1 - multiplier)))
    
    return ema
