-- Core DEX tables. The DEX process used to create them when it connected, so a
-- database that only had its migrations applied (a dashboard-only install, CI)
-- was missing them. Existing installs already have every one of these.

CREATE TABLE IF NOT EXISTS trades (
    id SERIAL PRIMARY KEY,
    trade_id TEXT UNIQUE NOT NULL,
    token_address TEXT NOT NULL,
    chain TEXT NOT NULL,
    side TEXT NOT NULL CHECK (side IN ('buy', 'sell')),
    entry_price DECIMAL(30, 18) NOT NULL,
    exit_price DECIMAL(30, 18),
    amount DECIMAL(30, 18) NOT NULL,
    usd_value DECIMAL(20, 2) NOT NULL,
    gas_fee DECIMAL(20, 8),
    slippage DECIMAL(5, 4),
    profit_loss DECIMAL(20, 8),
    profit_loss_percentage DECIMAL(10, 4),
    strategy TEXT NOT NULL,
    risk_score DECIMAL(5, 4),
    ml_confidence DECIMAL(5, 4),
    entry_timestamp TIMESTAMPTZ NOT NULL,
    exit_timestamp TIMESTAMPTZ,
    status TEXT NOT NULL DEFAULT 'open',
    metadata JSONB,
    created_at TIMESTAMPTZ DEFAULT NOW(),
    updated_at TIMESTAMPTZ DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_trades_token_address ON trades(token_address);
CREATE INDEX IF NOT EXISTS idx_trades_status ON trades(status);
CREATE INDEX IF NOT EXISTS idx_trades_entry_timestamp ON trades(entry_timestamp DESC);
CREATE INDEX IF NOT EXISTS idx_trades_strategy ON trades(strategy);
CREATE INDEX IF NOT EXISTS idx_trades_metadata ON trades USING gin(metadata);

CREATE TABLE IF NOT EXISTS positions (
    id SERIAL PRIMARY KEY,
    position_id TEXT UNIQUE NOT NULL,
    token_address TEXT NOT NULL,
    chain TEXT NOT NULL,
    entry_price DECIMAL(30, 18) NOT NULL,
    current_price DECIMAL(30, 18),
    stop_loss DECIMAL(30, 18),
    take_profit JSONB,
    amount DECIMAL(30, 18) NOT NULL,
    usd_value DECIMAL(20, 2) NOT NULL,
    unrealized_pnl DECIMAL(20, 8),
    unrealized_pnl_percentage DECIMAL(10, 4),
    risk_score DECIMAL(5, 4),
    correlation_score DECIMAL(5, 4),
    opened_at TIMESTAMPTZ NOT NULL,
    last_updated TIMESTAMPTZ DEFAULT NOW(),
    status TEXT NOT NULL DEFAULT 'open',
    metadata JSONB
);

CREATE INDEX IF NOT EXISTS idx_positions_status ON positions(status);
CREATE INDEX IF NOT EXISTS idx_positions_token ON positions(token_address);
CREATE INDEX IF NOT EXISTS idx_positions_opened_at ON positions(opened_at DESC);

CREATE TABLE IF NOT EXISTS market_data (
    time TIMESTAMPTZ NOT NULL,
    token_address TEXT NOT NULL,
    chain TEXT NOT NULL,
    price DECIMAL(30, 18) NOT NULL,
    volume_24h DECIMAL(30, 18),
    volume_5m DECIMAL(30, 18),
    liquidity_usd DECIMAL(20, 2),
    market_cap DECIMAL(20, 2),
    holders INTEGER,
    buy_count_5m INTEGER,
    sell_count_5m INTEGER,
    unique_buyers_5m INTEGER,
    unique_sellers_5m INTEGER,
    price_change_5m DECIMAL(10, 4),
    price_change_1h DECIMAL(10, 4),
    price_change_24h DECIMAL(10, 4),
    metadata JSONB,
    PRIMARY KEY (time, token_address, chain)
);

CREATE INDEX IF NOT EXISTS idx_market_data_token ON market_data(token_address);
CREATE INDEX IF NOT EXISTS idx_market_data_time ON market_data(time DESC);

-- TimescaleDB is optional; without it this stays a plain table.
DO $$ BEGIN
    PERFORM create_hypertable('market_data', 'time',
        chunk_time_interval => INTERVAL '1 day', if_not_exists => TRUE, migrate_data => TRUE);
EXCEPTION WHEN undefined_function THEN NULL;
END $$;

CREATE TABLE IF NOT EXISTS alerts (
    id SERIAL PRIMARY KEY,
    alert_id TEXT UNIQUE NOT NULL,
    alert_type TEXT NOT NULL,
    priority TEXT NOT NULL,
    title TEXT NOT NULL,
    message TEXT,
    data JSONB,
    channels JSONB,
    sent_at TIMESTAMPTZ DEFAULT NOW(),
    acknowledged BOOLEAN DEFAULT FALSE,
    acknowledged_at TIMESTAMPTZ
);

CREATE INDEX IF NOT EXISTS idx_alerts_type ON alerts(alert_type);
CREATE INDEX IF NOT EXISTS idx_alerts_priority ON alerts(priority);
CREATE INDEX IF NOT EXISTS idx_alerts_sent_at ON alerts(sent_at DESC);

CREATE TABLE IF NOT EXISTS performance_metrics (
    id SERIAL PRIMARY KEY,
    period TEXT NOT NULL,
    start_date TIMESTAMPTZ NOT NULL,
    end_date TIMESTAMPTZ NOT NULL,
    total_trades INTEGER,
    winning_trades INTEGER,
    losing_trades INTEGER,
    total_pnl DECIMAL(20, 8),
    total_pnl_percentage DECIMAL(10, 4),
    sharpe_ratio DECIMAL(10, 4),
    sortino_ratio DECIMAL(10, 4),
    calmar_ratio DECIMAL(10, 4),
    max_drawdown DECIMAL(10, 4),
    win_rate DECIMAL(5, 4),
    avg_win DECIMAL(20, 8),
    avg_loss DECIMAL(20, 8),
    best_trade DECIMAL(20, 8),
    worst_trade DECIMAL(20, 8),
    var_95 DECIMAL(20, 8),
    cvar_95 DECIMAL(20, 8),
    metadata JSONB,
    created_at TIMESTAMPTZ DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_performance_period ON performance_metrics(period);
CREATE INDEX IF NOT EXISTS idx_performance_dates ON performance_metrics(start_date, end_date);

CREATE TABLE IF NOT EXISTS token_analysis (
    id SERIAL PRIMARY KEY,
    token_address TEXT NOT NULL,
    chain TEXT NOT NULL,
    analysis_timestamp TIMESTAMPTZ NOT NULL,
    risk_score DECIMAL(5, 4),
    honeypot_risk DECIMAL(5, 4),
    rug_probability DECIMAL(5, 4),
    pump_probability DECIMAL(5, 4),
    liquidity_score DECIMAL(5, 4),
    holder_score DECIMAL(5, 4),
    contract_score DECIMAL(5, 4),
    developer_score DECIMAL(5, 4),
    social_score DECIMAL(5, 4),
    technical_score DECIMAL(5, 4),
    volume_score DECIMAL(5, 4),
    metadata JSONB,
    created_at TIMESTAMPTZ DEFAULT NOW(),
    UNIQUE(token_address, chain, analysis_timestamp)
);

CREATE INDEX IF NOT EXISTS idx_token_analysis_address ON token_analysis(token_address);
CREATE INDEX IF NOT EXISTS idx_token_analysis_timestamp ON token_analysis(analysis_timestamp DESC);
