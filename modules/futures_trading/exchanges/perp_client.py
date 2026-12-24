"""USDT-margined perpetuals on Binance or Bybit, over ccxt.

One object per process. Market data always comes from the mainnet public API,
so paper trading needs no keys. The authenticated client exists only when
``connect(live=True)`` is given credentials; every order method requires it.

Symbols in and out are 'BTC/USDT'. ccxt resolves that string to the SPOT market
on Bybit, so it is translated to 'BTC/USDT:USDT' for every call.
"""
import asyncio
import logging
import time
from typing import Any, Dict, List, Optional

logger = logging.getLogger("PerpClient")

DAY_MS = 86_400_000
MAX_TICKER_AGE_MS = 120_000

# Regular-tier fees, fraction of notional.
TAKER_FEE = {'binance': 0.0005, 'bybit': 0.00055}


class OrderRejected(RuntimeError):
    """The exchange refused the order, or a precondition for sending it failed."""


def surely_not_sent(exc: Exception) -> bool:
    """The order did not reach the book. After anything else (timeout, dropped
    connection, 5xx) it may still fill a moment later."""
    if isinstance(exc, OrderRejected):
        return True
    import ccxt
    return isinstance(exc, ccxt.ExchangeError)


def canonical_symbol(symbol: str) -> str:
    """'btcusdt', 'BTC/USDT', 'BTC/USDT:USDT' -> 'BTC/USDT'."""
    s = str(symbol or '').strip().upper().split(':')[0]
    if s and '/' not in s:
        for quote in ('USDT', 'USDC'):
            if s.endswith(quote) and len(s) > len(quote):
                return f"{s[:-len(quote)]}/{quote}"
    return s


def ccxt_symbol(symbol: str) -> str:
    s = canonical_symbol(symbol)
    return f"{s}:{s.split('/')[1]}" if '/' in s else s


def _is_noop_setting(exc: Exception) -> bool:
    """The margin mode or leverage already has the requested value."""
    msg = str(exc).lower()
    return any(t in msg for t in (
        'no need to change', 'not modified', '-4046', '110026', '110043'))


class PerpClient:
    def __init__(self, exchange: str = 'binance', testnet: bool = False):
        self.exchange = exchange.lower()
        if self.exchange not in TAKER_FEE:
            raise ValueError(f"Unsupported exchange: {exchange}")
        self.testnet = testnet
        self.taker_fee = TAKER_FEE[self.exchange]
        self._public = None
        self._trade = None

    # ---------------------------------------------------------- lifecycle

    def _build(self, **auth):
        import ccxt.async_support as ccxt
        cls = ccxt.binanceusdm if self.exchange == 'binance' else ccxt.bybit
        opts = {'enableRateLimit': True, 'timeout': 20000,
                'options': {'adjustForTimeDifference': True, 'fetchCurrencies': False}}
        if self.exchange == 'bybit':
            opts['options']['defaultType'] = 'swap'
        return cls({**opts, **auth})

    async def connect(self, live: bool = False, api_key: str = '', api_secret: str = '') -> None:
        """Load markets. Safe to call again after a failure."""
        if self._public is None:
            client = self._build()
            try:
                await client.load_markets()
            except BaseException:
                await client.close()
                raise
            self._public = client
        if live and self._trade is None:
            if not (api_key and api_secret):
                raise OrderRejected(
                    f"live trading needs {self.exchange.upper()} API credentials")
            client = self._build(apiKey=api_key, secret=api_secret)
            try:
                if self.testnet:
                    self._use_testnet(client)
                await client.load_markets()
            except BaseException:
                await client.close()
                raise
            self._trade = client

    def _use_testnet(self, client) -> None:
        try:
            client.set_sandbox_mode(True)
        except Exception:
            # Newer ccxt replaced the Binance futures testnet with demo trading.
            client.enable_demo_trading(True)

    @property
    def connected(self) -> bool:
        return self._public is not None

    @property
    def live(self) -> bool:
        return self._trade is not None

    async def close(self) -> None:
        for client in (self._public, self._trade):
            if client is not None:
                try:
                    await client.close()
                except Exception as e:
                    logger.debug(f"ccxt close: {e}")
        self._public = self._trade = None

    # -------------------------------------------------------- market data

    def has_market(self, symbol: str) -> bool:
        m = self._public.markets.get(ccxt_symbol(symbol)) if self._public else None
        return bool(m) and m.get('active') is not False

    def round_quantity(self, symbol: str, notional: float, price: float) -> float:
        """Order quantity at exchange precision, or 0.0 if below its minimums."""
        client = self._trade or self._public
        sym = ccxt_symbol(symbol)
        limits = client.markets[sym].get('limits') or {}
        try:
            qty = float(client.amount_to_precision(sym, notional / price))
        except Exception:  # ccxt raises when the amount rounds to zero
            return 0.0
        min_qty = (limits.get('amount') or {}).get('min') or 0.0
        min_cost = (limits.get('cost') or {}).get('min') or 0.0
        return qty if qty >= min_qty and qty * price >= min_cost else 0.0

    async def get_prices(self, symbols: List[str]) -> Dict[str, float]:
        """Last prices. Symbols with a missing or stale ticker are left out."""
        if not symbols:
            return {}
        wanted = {ccxt_symbol(s): canonical_symbol(s) for s in symbols}
        tickers = await self._public.fetch_tickers(list(wanted))
        now = time.time() * 1000
        out = {}
        for sym, name in wanted.items():
            t = tickers.get(sym) or {}
            last, ts = t.get('last'), t.get('timestamp')
            if last and float(last) > 0 and (not ts or now - ts < MAX_TICKER_AGE_MS):
                out[name] = float(last)
        return out

    async def get_closed_daily(self, symbol: str, days: int) -> List[list]:
        """The last `days` CLOSED UTC daily candles: [ts, open, high, low, close, volume]."""
        rows = await self._public.fetch_ohlcv(ccxt_symbol(symbol), '1d', limit=days + 1)
        today = int(time.time() * 1000) // DAY_MS * DAY_MS
        return [r for r in rows if r[0] < today][-days:]

    async def get_closed_candles(self, symbol: str, timeframe: str, limit: int) -> List[list]:
        """The last `limit` finished candles of an intraday timeframe such as '15m'."""
        length = self._public.parse_timeframe(timeframe) * 1000
        rows = await self._public.fetch_ohlcv(ccxt_symbol(symbol), timeframe, limit=limit + 1)
        now = time.time() * 1000
        return [r for r in rows if r[0] + length <= now][-limit:]

    async def get_funding_events(self, symbol: str, since_ms: int,
                                 until_ms: Optional[int] = None) -> List[tuple]:
        """Settled funding as (timestamp_ms, rate), since_ms < ts <= until_ms."""
        end = until_ms or int(time.time() * 1000)
        if end <= since_ms:
            return []
        rows = await self._public.fetch_funding_rate_history(
            ccxt_symbol(symbol), since=since_ms, limit=200, params={'until': end})
        return sorted((int(r['timestamp']), float(r['fundingRate'])) for r in rows
                      if since_ms < int(r['timestamp']) <= end)

    async def get_funding_rate(self, symbol: str) -> Optional[float]:
        r = await self._public.fetch_funding_rate(ccxt_symbol(symbol))
        rate = r.get('fundingRate')
        return float(rate) if rate is not None else None

    # ------------------------------------------------------------- orders

    def _require_live(self):
        if self._trade is None:
            raise OrderRejected("no authenticated exchange client")
        return self._trade

    async def _prepare(self, symbol: str, leverage: int) -> None:
        """Isolated margin and leverage must be in force before any entry."""
        client = self._require_live()
        sym = ccxt_symbol(symbol)
        if self.exchange == 'bybit':
            calls = [client.set_margin_mode('isolated', sym, {'leverage': leverage}),
                     client.set_leverage(leverage, sym)]
        else:
            calls = [client.set_margin_mode('isolated', sym), client.set_leverage(leverage, sym)]
        error = None
        for call in calls:
            if error is not None:
                call.close()
                continue
            try:
                await call
            except Exception as e:
                if not _is_noop_setting(e):
                    error = e
        if error is not None:
            raise OrderRejected(f"{symbol}: margin/leverage setup failed: {error}") from error

    async def open_long(self, symbol: str, quantity: float, leverage: int = 1) -> Dict:
        await self._prepare(symbol, leverage)
        return await self._market(symbol, 'buy', quantity, reduce_only=False)

    async def open_short(self, symbol: str, quantity: float, leverage: int = 1) -> Dict:
        await self._prepare(symbol, leverage)
        return await self._market(symbol, 'sell', quantity, reduce_only=False)

    async def close_market(self, symbol: str, is_long: bool, quantity: float) -> Dict:
        return await self._market(symbol, 'sell' if is_long else 'buy', quantity, reduce_only=True)

    async def _market(self, symbol: str, side: str, quantity: float, reduce_only: bool) -> Dict:
        client = self._require_live()
        sym = ccxt_symbol(symbol)
        params: Dict[str, Any] = {'reduceOnly': True} if reduce_only else {}
        if self.exchange == 'binance':
            params['newOrderRespType'] = 'RESULT'
        order = await client.create_order(sym, 'market', side, quantity, None, params)
        if not order.get('average') and order.get('id'):
            # Bybit acknowledges first and fills a moment later.
            await asyncio.sleep(0.5)
            try:
                trades = await client.fetch_my_trades(sym, limit=50)
                fills = [t for t in trades if t.get('order') == order['id']]
                qty = sum(float(t['amount']) for t in fills)
                if qty > 0:
                    order['average'] = sum(float(t['amount']) * float(t['price']) for t in fills) / qty
                    order['filled'] = qty
            except Exception as e:
                logger.warning(f"{symbol}: could not read fills for order: {e}")
        return order

    # ---------------------------------------------------- protective stops

    async def place_stop(self, symbol: str, is_long: bool, stop_price: float) -> str:
        """Reduce-only stop on the whole position, held by the exchange."""
        client = self._require_live()
        sym = ccxt_symbol(symbol)
        market = client.market(sym)
        price = client.price_to_precision(sym, stop_price)
        if self.exchange == 'bybit':
            # A position-level stop: Bybit drops it when the position closes.
            await client.private_post_v5_position_trading_stop({
                'category': 'linear', 'symbol': market['id'], 'stopLoss': price,
                'slTriggerBy': 'MarkPrice', 'tpslMode': 'Full', 'positionIdx': 0})
            return 'position-stop'
        # Binance serves conditional futures orders only from the algo endpoint
        # (since 2025-12); /fapi/v1/order answers -4120 for STOP_MARKET.
        r = await client.request('algoOrder', 'fapiPrivate', 'POST', {
            'algoType': 'CONDITIONAL', 'symbol': market['id'],
            'side': 'SELL' if is_long else 'BUY', 'type': 'STOP_MARKET',
            'triggerPrice': price, 'closePosition': 'true', 'workingType': 'MARK_PRICE'})
        algo_id = r.get('algoId')
        if not algo_id:
            raise OrderRejected(f"{symbol}: stop order not acknowledged")
        return str(algo_id)

    async def has_stop(self, symbol: str) -> bool:
        client = self._require_live()
        market = client.market(ccxt_symbol(symbol))
        if self.exchange == 'bybit':
            r = await client.private_get_v5_position_list(
                {'category': 'linear', 'symbol': market['id']})
            rows = (r.get('result') or {}).get('list') or []
            return any(float(p.get('stopLoss') or 0) > 0 for p in rows)
        r = await client.request('openAlgoOrders', 'fapiPrivate', 'GET', {'symbol': market['id']})
        rows = r if isinstance(r, list) else (r.get('orders') or [])
        return any(str(o.get('orderType') or o.get('type')) == 'STOP_MARKET' for o in rows)

    async def cancel_stop(self, symbol: str, stop_id: Optional[str]) -> None:
        """Best effort: a leftover closePosition stop cannot open anything."""
        if self.exchange != 'binance' or not stop_id:
            return
        try:
            await self._require_live().request(
                'algoOrder', 'fapiPrivate', 'DELETE', {'algoId': stop_id})
        except Exception as e:
            logger.info(f"{symbol}: stop {stop_id} not cancelled (already gone?): {e}")

    # ------------------------------------------------------ account state

    async def free_balance(self) -> float:
        """USDT available as margin."""
        balance = await self._require_live().fetch_balance()
        return float((balance.get('USDT') or {}).get('free') or 0)

    async def positions(self) -> Dict[str, Dict]:
        """Open exchange positions by canonical symbol."""
        rows = await self._require_live().fetch_positions()
        out = {}
        for r in rows:
            size = abs(float(r.get('contracts') or 0)) * float(r.get('contractSize') or 1)
            if size <= 0:
                continue
            name = canonical_symbol(r['symbol'])
            out[name] = {
                'symbol': name,
                'side': str(r.get('side') or '').upper(),
                'size': size,
                'entry_price': float(r.get('entryPrice') or 0),
                'mark_price': float(r.get('markPrice') or 0),
                'leverage': int(float(r.get('leverage') or 1)),
                'liquidation_price': float(r.get('liquidationPrice') or 0) or None,
                'margin_type': str(r['marginMode']).upper() if r.get('marginMode') else None,
            }
        return out

    async def get_position(self, symbol: str) -> Optional[Dict]:
        pos = (await self.positions()).get(canonical_symbol(symbol))
        if pos and self.exchange == 'bybit' and pos['margin_type'] != 'ISOLATED':
            # On unified accounts the margin mode is account-wide and the
            # per-position field always reads as cross.
            info = await self._require_live().private_get_v5_account_info({})
            if (info.get('result') or {}).get('marginMode') == 'ISOLATED_MARGIN':
                pos['margin_type'] = 'ISOLATED'
        return pos

    async def closing_fill(self, symbol: str, is_long: bool, since_ms: int) -> Optional[Dict]:
        """Average price and fees of the fills that reduced a position."""
        rows = await self._require_live().fetch_my_trades(
            ccxt_symbol(symbol), since=since_ms, limit=200)
        fills = [t for t in rows if t.get('side') == ('sell' if is_long else 'buy')]
        qty = sum(float(t['amount']) for t in fills)
        if qty <= 0:
            return None
        return {
            'price': sum(float(t['amount']) * float(t['price']) for t in fills) / qty,
            'quantity': qty,
            'fee': sum(float((t.get('fee') or {}).get('cost') or 0) for t in fills),
        }
