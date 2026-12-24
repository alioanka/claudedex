"""
/analytics page and its API: results per trading module from closed trades.

Everything is USD, after recorded costs, without rows tagged as phantom, and
one book at a time: real fills once a module has any, paper before that. The
`basis` field says which. `?book=paper|live` overrides it.
"""
import logging
import math
from collections import defaultdict
from datetime import datetime, timedelta
from statistics import fmean, stdev
from typing import Dict, List

from aiohttp import web

from monitoring.module_stats import TRADE_SOURCES, closed_trades, combine, fetch_module_stats

logger = logging.getLogger("AnalyticsRoutes")

# Module names as /api/modules spells them.
MODULES = {
    'dex_trading': 'dex', 'futures_trading': 'futures', 'solana_trading': 'solana',
    'solana_strategies': 'solana', 'copy_trading': 'copy', 'ai_analysis': 'ai',
}
HOURS = {'1h': 1, '4h': 4, '24h': 24, '7d': 168, '30d': 720, 'all': None}


def _streaks(pnls: List[float]):
    current = best = worst = 0
    for pnl in pnls:
        if pnl > 0:
            current = current + 1 if current > 0 else 1
        elif pnl < 0:
            current = current - 1 if current < 0 else -1
        best, worst = max(best, current), min(worst, current)
    return current, best, -worst


def _daily(trades: List[Dict]) -> Dict[str, float]:
    days = defaultdict(float)
    for trade in trades:
        days[trade['closed_at'].strftime('%Y-%m-%d')] += trade['pnl']
    return dict(days)


def _calendar_daily(trades: List[Dict]) -> List[float]:
    """Result per calendar day, idle days as 0. Annualising only the days with
    trades by sqrt(365) would overstate Sharpe and volatility."""
    days = _daily(trades)
    if not days:
        return []
    first, last = (trades[i]['closed_at'].date() for i in (0, -1))
    return [days.get(str(first + timedelta(d)), 0.0) for d in range((last - first).days + 1)]


def performance(trades: List[Dict], starting_balance: float) -> Dict:
    """Metrics of closed trades, oldest first. Drawdown is a share of the peak
    of starting balance plus realised PnL; Sharpe uses calendar days."""
    pnls = [t['pnl'] for t in trades]
    wins, losses = [p for p in pnls if p > 0], [p for p in pnls if p < 0]
    total = sum(pnls)
    equity = peak = starting_balance
    drawdown = 0.0
    for pnl in pnls:
        equity += pnl
        peak = max(peak, equity)
        drawdown = max(drawdown, (peak - equity) / peak if peak > 0 else 0.0)
    daily = _calendar_daily(trades)
    spread = stdev(daily) if len(daily) > 1 else 0.0
    downside = math.sqrt(fmean(min(d, 0) ** 2 for d in daily)) if daily else 0.0
    current, best, worst = _streaks(pnls)
    durations = [(t['closed_at'] - t['opened_at']).total_seconds() for t in trades if t['opened_at']]
    return {
        'total_trades': len(pnls), 'winning_trades': len(wins), 'losing_trades': len(losses),
        'win_rate': round(len(wins) / len(pnls) * 100, 2) if pnls else 0.0,
        'total_pnl': total, 'realized_pnl': total, 'net_pnl': total, 'unrealized_pnl': 0.0,
        'profit_factor': round(sum(wins) / -sum(losses), 2) if losses else (999.0 if wins else 0.0),
        'sharpe_ratio': round(fmean(daily) / spread * math.sqrt(365), 2) if spread else 0.0,
        'sortino_ratio': round(fmean(daily) / downside * math.sqrt(365), 2) if downside else 0.0,
        'max_drawdown': round(drawdown * 100, 2),
        'current_drawdown': round((peak - equity) / peak * 100, 2) if peak > 0 else 0.0,
        'avg_win': fmean(wins) if wins else 0.0, 'avg_loss': fmean(losses) if losses else 0.0,
        'avg_trade_duration_seconds': int(fmean(durations)) if durations else 0,
        'avg_daily_pnl': fmean(daily) if daily else 0.0,
        'current_streak': current, 'max_win_streak': best, 'max_loss_streak': worst,
        'best_trade': max(pnls, default=0.0), 'worst_trade': min(pnls, default=0.0),
        'start_time': trades[0]['closed_at'].isoformat() if trades else None,
        'end_time': trades[-1]['closed_at'].isoformat() if trades else None,
    }


class AnalyticsRoutes:
    def __init__(self, analytics_engine=None, jinja_env=None, db_manager=None):
        self.jinja_env = jinja_env
        self.db = db_manager

    def setup_routes(self, app: web.Application):
        app.router.add_get('/analytics', self.analytics_page)
        for path, handler in (
                ('performance/{module}', self.get_performance), ('risk/{module}', self.get_risk),
                ('comparison', self.get_comparison), ('portfolio', self.get_portfolio),
                ('equity/{module}', self.get_equity_curve), ('trades/{module}', self.get_trade_history),
                ('daily-pnl/{module}', self.get_daily_pnl)):
            app.router.add_get(f'/api/analytics/{path}', handler)

    def _pool(self):
        pool = getattr(self.db, 'pool', None)
        if pool is None:
            raise web.HTTPServiceUnavailable(
                text='{"success": false, "error": "Database not available"}', content_type='application/json')
        return pool

    async def _trades(self, request, default_timeframe: str, limit: int = 20000):
        name = request.match_info['module']
        module = MODULES.get(name, name)
        if module not in TRADE_SOURCES:
            raise web.HTTPNotFound(
                text='{"success": false, "error": "unknown module"}', content_type='application/json')
        hours = HOURS.get(request.query.get('timeframe', default_timeframe), HOURS[default_timeframe])
        return await closed_trades(self._pool(), module, book=request.query.get('book'), hours=hours, limit=limit)

    async def _starting_balance(self) -> float:
        """Configured total balance; drawdown and volatility are shares of it."""
        value = await self._pool().fetchval(
            "SELECT value FROM config_settings WHERE config_type = 'portfolio' AND key = 'initial_balance'")
        try:
            return max(float(value), 1.0)
        except (TypeError, ValueError):
            return 400.0  # what migrations seed

    @staticmethod
    def _ok(data, basis=None):
        return web.json_response({'success': True, 'data': {**data, 'basis': basis} if basis else data})

    async def analytics_page(self, request: web.Request) -> web.Response:
        html = self.jinja_env.get_template('analytics.html').render(
            summary=None, analytics_available=True, timestamp=datetime.now())
        return web.Response(text=html, content_type='text/html')

    async def get_performance(self, request: web.Request) -> web.Response:
        basis, trades = await self._trades(request, 'all')
        return self._ok({'module_name': request.match_info['module'],
                         'timeframe': request.query.get('timeframe', 'all'),
                         **performance(trades, await self._starting_balance())}, basis)

    async def get_risk(self, request: web.Request) -> web.Response:
        """Historical risk of the module's daily results. Exposure fields are
        zero with `exposure_available` false: only the module itself knows them."""
        basis, trades = await self._trades(request, 'all')
        daily = sorted(_calendar_daily(trades))
        enough = len(_daily(trades)) >= 20  # a tail estimate from fewer days is noise

        def tail(share):
            return max(0.0, -daily[int(len(daily) * share)]) if enough else 0.0
        worst = daily[:max(1, int(len(daily) * 0.05))] if enough else []
        spread = stdev(daily) / await self._starting_balance() * 100 if len(daily) > 1 else 0.0
        return self._ok({
            'module_name': request.match_info['module'], 'days': len(daily), 'var_available': enough,
            'var_95': tail(0.05), 'var_99': tail(0.01), 'cvar_95': max(0.0, -fmean(worst)) if worst else 0.0,
            'daily_volatility': round(spread, 2), 'annual_volatility': round(spread * math.sqrt(365), 2),
            'exposure_available': False, 'total_exposure': 0.0, 'net_exposure': 0.0,
            'largest_position_pct': 0.0, 'avg_leverage': 1.0,
        }, basis)

    async def get_comparison(self, request: web.Request) -> web.Response:
        stats, basis = await self._headline(request)
        active = {m: s[basis] for m, s in stats.items() if s[basis]['trades']}
        by_pnl = sorted(active, key=lambda m: active[m]['pnl'], reverse=True)
        by_count = sorted(active, key=lambda m: active[m]['trades'], reverse=True)
        return self._ok({
            'best_performer': by_pnl[0] if by_pnl else None, 'worst_performer': by_pnl[-1] if by_pnl else None,
            'most_active': by_count[0] if by_count else None, 'least_active': by_count[-1] if by_count else None,
            'rankings': [{'module': m, **active[m]} for m in by_pnl]}, basis)

    async def get_portfolio(self, request: web.Request) -> web.Response:
        stats, basis = await self._headline(request)
        total = combine(stats, basis)
        active = {m: s[basis] for m, s in stats.items() if s[basis]['trades']}
        return self._ok({
            'total_pnl': total['pnl'], 'total_trades': total['trades'], 'win_rate': total['win_rate'],
            'active_modules': len(active),
            'best_performer': max(active, key=lambda m: active[m]['pnl']) if active else None}, basis)

    async def _headline(self, request):
        stats = await fetch_module_stats(self._pool())
        book = request.query.get('book')
        if book not in ('paper', 'live'):
            book = 'live' if combine(stats, 'live')['trades'] else 'paper'
        return stats, book

    async def get_equity_curve(self, request: web.Request) -> web.Response:
        basis, trades = await self._trades(request, '7d')
        total, curve = 0.0, []
        for trade in trades:
            total += trade['pnl']
            curve.append(total)
        step = max(1, len(curve) // 500)
        return self._ok({
            'equity_curve': curve[::-step][::-1],  # always keeps the latest point
            'start_time': trades[0]['closed_at'].isoformat() if trades else None,
            'end_time': trades[-1]['closed_at'].isoformat() if trades else None}, basis)

    async def get_trade_history(self, request: web.Request) -> web.Response:
        limit = max(1, min(int(request.query.get('limit', 1000)), 10000))
        basis, trades = await self._trades(request, 'all', limit)
        return self._ok({'trades': [{
            'trade_id': t['trade_id'], 'token': t['token'], 'side': t['side'],
            'entry_price': t['entry_price'], 'exit_price': t['exit_price'], 'size': t['size'], 'pnl': t['pnl'],
            'entry_timestamp': t['opened_at'].isoformat() if t['opened_at'] else None,
            'exit_timestamp': t['closed_at'].isoformat(), 'timestamp': t['closed_at'].isoformat(),
            'duration_seconds': int((t['closed_at'] - t['opened_at']).total_seconds()) if t['opened_at'] else None,
        } for t in reversed(trades)], 'total': len(trades), 'limit': limit}, basis)

    async def get_daily_pnl(self, request: web.Request) -> web.Response:
        basis, trades = await self._trades(request, '30d')
        daily = _daily(trades)
        total, cumulative = 0.0, []
        for pnl in daily.values():
            total += pnl
            cumulative.append(total)
        return self._ok({'dates': list(daily), 'pnl': list(daily.values()), 'cumulative': cumulative}, basis)
