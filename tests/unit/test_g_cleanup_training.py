"""The AI trainer learns from recorded closed trades only."""
import json
import os
import uuid
from datetime import datetime, timedelta, timezone

import asyncpg
import pytest

from data.migration_manager import DEFAULT_DIR
from ml.training import auto_trainer
from ml.training.auto_trainer import AutoMLTrainer

PAIR = {"liquidity_usd": 50_000, "volume_24h": 9_000, "price_change_24h": -3.5}


def _trainer(tmp_path, **config):
    return AutoMLTrainer({"model_dir": str(tmp_path / "models"), **config})


async def test_without_a_database_nothing_is_trained(tmp_path):
    trainer = _trainer(tmp_path)
    assert (await trainer.fetch_training_data()).empty
    assert await trainer.train_models() == {}
    assert list((tmp_path / "models").iterdir()) == []
    assert not hasattr(auto_trainer.AutoMLTrainer, "_generate_synthetic_data")


async def test_a_failed_query_gives_no_rows(tmp_path):
    class Down:
        def acquire(self):
            raise OSError("down")

    trainer = _trainer(tmp_path)
    trainer.db_pool = Down()
    assert (await trainer.fetch_training_data()).empty


@pytest.mark.requires_db
async def test_reads_the_migrated_trades_table(tmp_path):
    creds = dict(host=os.getenv("DB_HOST", "127.0.0.1"), port=int(os.getenv("DB_PORT", "5432")),
                 user=os.getenv("DB_USER", "bot_user"), password=os.getenv("DB_PASSWORD", ""))
    name = f"t_{uuid.uuid4().hex[:12]}"
    try:
        admin = await asyncpg.connect(**creds, database="postgres", timeout=3)
        await admin.execute(f'CREATE DATABASE "{name}"')
    except (OSError, TimeoutError, asyncpg.PostgresError) as e:
        pytest.skip(f"no usable Postgres: {e}")
    now = datetime.now(timezone.utc)

    async def add(conn, trade_id, metadata, status="closed", exit_time=now, pnl=1):
        await conn.execute(
            "INSERT INTO trades (trade_id, token_address, chain, side, entry_price, exit_price, amount,"
            " usd_value, profit_loss, strategy, entry_timestamp, exit_timestamp, status, metadata)"
            " VALUES ($1, '0xabc', 'base', 'buy', 1, 2, 1, 1, $5, 'momentum', $2, $2, $3, $4::jsonb)",
            trade_id, exit_time, status, json.dumps(metadata), pnl)

    try:
        async with asyncpg.create_pool(**creds, database=name, min_size=1, max_size=2) as pool:
            async with pool.acquire() as conn:
                await conn.execute(next(DEFAULT_DIR.glob("154_*.sql")).read_text())
                await add(conn, "good", {"pair": PAIR, "ml": {"pump_probability": 0.7}})
                await add(conn, "loss", {"pair": PAIR}, pnl=-1)
                await add(conn, "phantom", {"pair": PAIR, "excluded": True})
                await add(conn, "open", {"pair": PAIR}, status="open")
                await add(conn, "old", {"pair": PAIR}, exit_time=now - timedelta(days=60))
                await add(conn, "no_features", {})
                await add(conn, "no_result", {"pair": PAIR}, pnl=None)
            trainer = _trainer(tmp_path)
            trainer.db_pool = pool
            frame = (await trainer.fetch_training_data()).set_index("trade_id")
            assert sorted(frame.index) == ["good", "loss"]
            assert frame.loc["good", ["token_address", "liquidity", "volume_24h", "price_change_24h",
                                      "pump_probability"]].tolist() == ["0xabc", 50_000, 9_000, -3.5, 0.7]
            assert frame["is_win"].to_dict() == {"good": True, "loss": False}
            assert await trainer.train_models() == {}  # fewer than min_trades
    finally:
        await admin.execute(f'DROP DATABASE "{name}" WITH (FORCE)')
        await admin.close()


async def test_mock_run_never_writes_to_the_directory_the_engine_reads(monkeypatch):
    from types import SimpleNamespace

    from scripts import train_ensemble as script

    saved = []

    class Predictor:
        model_dir = script.MODEL_DIR_DEFAULT

        async def retrain(self, frame):
            return {"m": 1}

        async def update_models(self, models):
            saved.append(self.model_dir)

    monkeypatch.setattr(script, "build_dataframe", lambda rows: (None, Predictor()))
    monkeypatch.setattr(script, "_class_counts",
                        lambda frame: {"n_samples": 400, "pump_pos": 1, "rug_pos": 1})
    monkeypatch.setattr(script, "cv_metrics", lambda frame: {})
    await script.run(SimpleNamespace(mock=True, days=90, dry_run_no_save=False))
    assert len(saved) == 1 and "mock_ensemble_" in str(saved[0])
