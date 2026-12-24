"""Binance public archive: download hourly klines and funding, load as aligned panels.

    python -m research.data --dir research/data --start 2022-01 --end 2026-11
"""
import argparse
import concurrent.futures as cf
import datetime as dt
import http.client
import io
import sys
import time
import urllib.error
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Sequence

import numpy as np
import pandas as pd

BASE = "https://s3-ap-northeast-1.amazonaws.com/data.binance.vision/data"
SYMBOLS = ("BTC ETH SOL BNB XRP DOGE ADA AVAX LINK LTC DOT BCH TRX ATOM UNI NEAR FIL ETC AAVE XLM").split()
KINDS = {
    "1h": "futures/um/monthly/klines/{p}/1h/{p}-1h-{m}.zip",
    "fund": "futures/um/monthly/fundingRate/{p}/{p}-fundingRate-{m}.zip",
    "spot": "spot/monthly/klines/{p}/1h/{p}-1h-{m}.zip",
}
KLINE_HEADER = ("open_time,open,high,low,close,volume,close_time,quote_volume,count,"
                "taker_buy_volume,taker_buy_quote_volume,ignore")
HOUR_MS = 3_600_000
MAX_UNZIPPED = 50_000_000


def months(start: str, end: str) -> List[str]:
    return [str(p) for p in pd.period_range(start, end, freq="M")]


def _fetch(url: str) -> Optional[str]:
    """File text, or None when the archive has no such month."""
    error: Exception = RuntimeError("no attempt")
    for attempt in range(6):
        time.sleep(attempt)
        try:
            with urllib.request.urlopen(url, timeout=30) as resp:
                archive = zipfile.ZipFile(io.BytesIO(resp.read()))
            info = archive.infolist()[0]
            if info.file_size > MAX_UNZIPPED:
                raise ValueError(f"{url}: unexpectedly large")
            return archive.read(info).decode()
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return None
            error = e
        except (OSError, http.client.HTTPException, zipfile.BadZipFile) as e:
            error = e
    raise RuntimeError(f"download failed: {url}: {error}")


def download(directory: Path, symbols: Sequence[str], start: str, end: str,
             kinds: Sequence[str] = tuple(KINDS)) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    wanted = months(start, end)

    def job(args):
        symbol, kind = args
        pair, header, rows, missing = symbol + "USDT", None, [], []
        for month in wanted:
            text = _fetch(f"{BASE}/{KINDS[kind].format(p=pair, m=month)}")
            if text is None:
                missing.append(month)
                continue
            for line in text.splitlines():
                if line[:1].isdigit():
                    rows.append(line)
                elif line:
                    header = line
        header = header or KLINE_HEADER
        (directory / f"{pair}_{kind}.csv").write_text("\n".join([header, *rows]) + "\n")
        return pair, kind, len(rows), missing

    with cf.ThreadPoolExecutor(12) as pool:
        for pair, kind, count, missing in pool.map(job, [(s, k) for s in symbols for k in kinds]):
            print(f"{pair} {kind}: {count} rows" + (f", missing {missing}" if missing else ""), flush=True)


@dataclass
class Panel:
    """Hourly arrays (time x symbol). Row t covers [index[t], index[t] + 1h)."""
    symbols: List[str]
    index: pd.DatetimeIndex
    open: np.ndarray
    close: np.ndarray
    funding: np.ndarray            # rate settled AT index[t], else 0
    spot_open: Optional[np.ndarray] = None

    def slice(self, columns: Sequence[int]) -> "Panel":
        c = list(columns)
        return Panel([self.symbols[i] for i in c], self.index, self.open[:, c], self.close[:, c],
                     self.funding[:, c], None if self.spot_open is None else self.spot_open[:, c])


def _to_index(values: pd.Series) -> pd.DatetimeIndex:
    # Spot archives switched from milliseconds to microseconds in 2025.
    v = values.astype("int64")
    v = v.where(v < 10 ** 14, v // 1000)
    return pd.to_datetime((v // HOUR_MS) * HOUR_MS, unit="ms", utc=True)


def _klines(path: Path) -> pd.DataFrame:
    d = pd.read_csv(path, usecols=["open_time", "open", "close"])
    d.index = _to_index(d.pop("open_time"))
    return d[~d.index.duplicated()].sort_index()


def load_panel(directory: Path, symbols: Sequence[str] = tuple(SYMBOLS), spot: bool = False) -> Panel:
    """Gaps carry the last close forward, so a gap bar has zero return."""
    directory = Path(directory)
    pairs = [s + "USDT" for s in symbols]
    frames = {p: _klines(directory / f"{p}_1h.csv") for p in pairs}
    index = pd.date_range(min(f.index[0] for f in frames.values()),
                          max(f.index[-1] for f in frames.values()), freq="h")
    close = pd.DataFrame({p: frames[p].close.reindex(index).ffill() for p in pairs})
    open_ = pd.DataFrame({p: frames[p].open.reindex(index) for p in pairs}).fillna(close)
    funding = {}
    for p in pairs:
        f = pd.read_csv(directory / f"{p}_fund.csv")
        s = pd.Series(f.last_funding_rate.to_numpy(float), index=_to_index(f.calc_time))
        funding[p] = s.groupby(level=0).sum().reindex(index).fillna(0.0)
    spot_open = None
    if spot:
        sp = {p: _klines(directory / f"{p}_spot.csv") for p in pairs}
        sc = pd.DataFrame({p: sp[p].close.reindex(index).ffill() for p in pairs})
        spot_open = pd.DataFrame({p: sp[p].open.reindex(index) for p in pairs}).fillna(sc).to_numpy(float)
    return Panel(pairs, index, open_.to_numpy(float), close.to_numpy(float),
                 pd.DataFrame(funding).to_numpy(float), spot_open)


def main() -> int:
    last_month = (dt.date.today().replace(day=1) - dt.timedelta(days=1)).strftime("%Y-%m")
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--dir", type=Path, default=Path("research/data"))
    a.add_argument("--start", default="2022-01")
    a.add_argument("--end", default=last_month)
    a.add_argument("--symbols", default=",".join(SYMBOLS))
    a.add_argument("--kinds", default=",".join(KINDS))
    o = a.parse_args()
    download(o.dir, o.symbols.upper().split(","), o.start, o.end, o.kinds.split(","))
    return 0


if __name__ == "__main__":
    sys.exit(main())
