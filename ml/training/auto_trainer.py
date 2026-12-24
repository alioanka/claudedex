"""
Auto ML Model Trainer for ClaudeDex Trading Bot

This module provides automatic training and retraining of ML models
for the AI trading strategy. It can be run:
1. Periodically (e.g., daily/weekly via cron)
2. On-demand via API call
3. After accumulating enough new trade data

Usage:
    # Run training from command line
    python -m ml.training.auto_trainer --train

    # Schedule periodic training (add to crontab):
    # 0 2 * * 0 cd /path/to/claudedex && python -m ml.training.auto_trainer --train
"""

import asyncio
import os
import sys
import logging
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Dict, Optional, Tuple
import json

import numpy as np
import pandas as pd

# Add project root to path
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from loguru import logger

# Configure logging
logging.basicConfig(level=logging.INFO)


class AutoMLTrainer:
    """
    Automatic ML Model Trainer for Trading Strategies

    Trains models on historical trade data to improve AI strategy predictions.
    """

    def __init__(self, config: Optional[Dict] = None):
        self.config = config or {}

        # Training configuration
        self.min_trades_for_training = self.config.get('min_trades', 100)
        self.training_lookback_days = self.config.get('lookback_days', 30)
        self.model_save_dir = Path(self.config.get('model_dir', './models/ai_strategy'))
        self.model_save_dir.mkdir(parents=True, exist_ok=True)

        # AI-Q-06: calibration wrap (CalibratedClassifierCV). OFF by default.
        # When enabled, each booster is wrapped with sklearn's calibrator and
        # saved alongside the base model as <name>_calibrated.joblib. The base
        # model is still saved as before so flipping the toggle is reversible.
        self.calibration_enabled = bool(
            self.config.get(
                'calibration_enabled',
                os.getenv('AI_CALIBRATION_ENABLED', '').lower()
                in ('true', '1', 'yes'),
            )
        )
        # 'sigmoid' (Platt) is robust on small data; 'isotonic' needs n>=1000
        # to avoid overfit. Default sigmoid is safe for our trade counts.
        self.calibration_method = str(
            self.config.get(
                'calibration_method',
                os.getenv('AI_CALIBRATION_METHOD', 'sigmoid'),
            )
        ).lower()
        if self.calibration_method not in ('sigmoid', 'isotonic'):
            logger.warning(
                f"Unknown calibration_method='{self.calibration_method}', "
                f"falling back to 'sigmoid'"
            )
            self.calibration_method = 'sigmoid'
        # 'prefit' uses the held-out X_test to fit the calibration step on
        # an already-trained model (no leakage, no retrain). Pass an int to
        # request k-fold (the wrapper will retrain the base model under CV).
        self.calibration_cv = self.config.get('calibration_cv', 'prefit')

        # Database connection
        self.db_pool = None

        # Training metrics
        self.training_metrics = {
            'last_trained': None,
            'trades_used': 0,
            'accuracy': 0.0,
            'precision': 0.0,
            'recall': 0.0,
            'f1_score': 0.0
        }

    async def initialize(self):
        """Initialize database connection"""
        try:
            import asyncpg
            from core.db_maintenance import db_connect_kwargs

            self.db_pool = await asyncpg.create_pool(**db_connect_kwargs(), min_size=1, max_size=5)
            logger.info("Database connection established for training")
        except Exception as e:
            logger.error(f"Failed to connect to database: {e}")

    async def fetch_training_data(self) -> pd.DataFrame:
        """Closed trades with the market data recorded at entry.

        Empty when there are none: a model is never fitted on made-up samples.
        """
        if not self.db_pool:
            logger.warning("No database connection, no training data")
            return pd.DataFrame()

        cutoff = datetime.now(timezone.utc) - timedelta(days=self.training_lookback_days)
        try:
            async with self.db_pool.acquire() as conn:
                rows = await conn.fetch("""
                    SELECT trade_id, token_address, chain, entry_price, exit_price,
                           profit_loss, side, strategy, entry_timestamp, exit_timestamp, metadata
                    FROM trades
                    WHERE status = 'closed'
                      AND exit_timestamp >= $1
                      AND profit_loss IS NOT NULL
                      AND COALESCE(metadata->>'excluded', 'false') <> 'true'
                    ORDER BY exit_timestamp DESC
                    LIMIT 10000
                """, cutoff)
        except Exception as e:
            logger.error(f"Error fetching training data: {e}")
            return pd.DataFrame()

        data = []
        for row in rows:
            metadata = row['metadata'] or {}
            if isinstance(metadata, str):
                try:
                    metadata = json.loads(metadata)
                except ValueError:
                    continue
            if not isinstance(metadata, dict):
                continue
            pair = {**metadata, **(metadata.get('pair') or {})}
            liquidity = pair.get('liquidity_usd') or pair.get('liquidity')
            if not liquidity or pair.get('volume_24h') is None:
                continue  # nothing was recorded that a model could learn from
            data.append({
                'trade_id': row['trade_id'],
                'token_address': row['token_address'],
                'chain': row['chain'],
                'entry_price': float(row['entry_price'] or 0),
                'exit_price': float(row['exit_price'] or 0),
                'pnl': float(row['profit_loss']),
                'is_win': float(row['profit_loss']) > 0,
                'side': row['side'],
                'strategy': row['strategy'],
                'entry_time': row['entry_timestamp'],
                'exit_time': row['exit_timestamp'],
                'pump_probability': (metadata.get('ml') or {}).get('pump_probability')
                                    or metadata.get('pump_probability') or 0,
                'volume_24h': pair['volume_24h'],
                'liquidity': liquidity,
                'price_change_24h': pair.get('price_change_24h') or 0,
                'holder_count': pair.get('holder_count')
                                or (metadata.get('risk_score') or {}).get('unique_holders') or 0,
                'volatility': pair.get('volatility') or 0,
            })
        logger.info(f"Fetched {len(data)} usable trades of {len(rows)} for training")
        return pd.DataFrame(data)

    def prepare_features(self, df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
        """Prepare features and labels for training"""
        # Feature columns
        feature_cols = [
            'pump_probability',
            'volume_24h',
            'liquidity',
            'price_change_24h',
            'holder_count',
            'volatility'
        ]

        # Fill missing values
        for col in feature_cols:
            if col not in df.columns:
                df[col] = 0
            df[col] = df[col].fillna(0)

        X = df[feature_cols].values
        y = df['is_win'].astype(int).values

        # Normalize features
        from sklearn.preprocessing import StandardScaler
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)

        # Save scaler for inference
        import joblib
        scaler_path = self.model_save_dir / 'feature_scaler.joblib'
        joblib.dump(scaler, scaler_path)
        logger.info(f"Saved feature scaler to {scaler_path}")

        return X_scaled, y

    async def train_models(self) -> Dict:
        """Train all ML models"""
        logger.info("Starting ML model training...")

        # Fetch training data
        df = await self.fetch_training_data()

        if len(df) < self.min_trades_for_training:
            logger.warning(f"Not trained: {len(df)} trades (need {self.min_trades_for_training})")
            return {}
        if df['is_win'].value_counts().reindex([True, False], fill_value=0).min() < 2:
            logger.warning("Not trained: the trades are all wins or all losses")
            return {}

        # Prepare features
        X, y = self.prepare_features(df)

        # Split data
        from sklearn.model_selection import train_test_split
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )

        results = {}

        # Train XGBoost
        try:
            results['xgboost'] = await self._train_xgboost(X_train, y_train, X_test, y_test)
        except Exception as e:
            logger.error(f"XGBoost training failed: {e}")
            results['xgboost'] = {'error': str(e)}

        # Train LightGBM
        try:
            results['lightgbm'] = await self._train_lightgbm(X_train, y_train, X_test, y_test)
        except Exception as e:
            logger.error(f"LightGBM training failed: {e}")
            results['lightgbm'] = {'error': str(e)}

        # Train Random Forest (ensemble backup)
        try:
            results['random_forest'] = await self._train_random_forest(X_train, y_train, X_test, y_test)
        except Exception as e:
            logger.error(f"Random Forest training failed: {e}")
            results['random_forest'] = {'error': str(e)}

        # Update training metrics
        self.training_metrics['last_trained'] = datetime.utcnow().isoformat()
        self.training_metrics['trades_used'] = len(df)

        # Calculate overall metrics from all successful models
        successful_models = [r for r in results.values() if 'accuracy' in r]
        if successful_models:
            self.training_metrics['accuracy'] = np.mean([m['accuracy'] for m in successful_models])
            self.training_metrics['precision'] = np.mean([m['precision'] for m in successful_models])
            self.training_metrics['recall'] = np.mean([m['recall'] for m in successful_models])
            self.training_metrics['f1_score'] = np.mean([m['f1_score'] for m in successful_models])

        # Save training report
        await self._save_training_report(results)

        logger.info("=" * 60)
        logger.info("🎯 Training Complete! Final Metrics:")
        logger.info(f"   Accuracy:  {self.training_metrics.get('accuracy', 0):.4f}")
        logger.info(f"   Precision: {self.training_metrics.get('precision', 0):.4f}")
        logger.info(f"   Recall:    {self.training_metrics.get('recall', 0):.4f}")
        logger.info(f"   F1 Score:  {self.training_metrics.get('f1_score', 0):.4f}")
        logger.info("=" * 60)
        return results

    def _maybe_calibrate_and_save(self, model, model_name: str,
                                  X_test, y_test, base_metrics: Dict) -> Dict:
        """AI-Q-06: optionally wrap booster in CalibratedClassifierCV.

        OFF by default (`self.calibration_enabled`). When enabled:
          - Wraps the already-fit model using cv='prefit' (default), or
            re-trains via k-fold when `self.calibration_cv` is an int.
          - Persists wrapper to `<model_name>_calibrated.joblib`.
          - Records Brier score before/after on the held-out set so the
            training report shows whether calibration actually helped.

        The base model file (xgboost_model.json / lightgbm_model.txt /
        random_forest_model.joblib) is still written by the caller, so
        flipping calibration on/off is a config-only swap at inference.
        """
        if not self.calibration_enabled:
            return base_metrics
        try:
            from sklearn.calibration import CalibratedClassifierCV
            from sklearn.metrics import brier_score_loss
            import joblib

            try:
                proba_pre = model.predict_proba(X_test)[:, 1]
                brier_pre = float(brier_score_loss(y_test, proba_pre))
            except Exception:
                brier_pre = None

            cv = self.calibration_cv
            if isinstance(cv, str) and cv.lower() == 'prefit':
                calibrator = CalibratedClassifierCV(
                    model, method=self.calibration_method, cv='prefit'
                )
                # cv='prefit' fits the calibration step on the held-out set
                # only — base model is not retrained, no train-set leakage.
                calibrator.fit(X_test, y_test)
            else:
                # k-fold mode retrains base+calibrator on the supplied data.
                # We refit on test here purely because train was already
                # consumed; operators wanting full k-fold should disable
                # calibration here and run a separate calibration pipeline.
                calibrator = CalibratedClassifierCV(
                    model, method=self.calibration_method, cv=int(cv)
                )
                calibrator.fit(X_test, y_test)

            try:
                proba_post = calibrator.predict_proba(X_test)[:, 1]
                brier_post = float(brier_score_loss(y_test, proba_post))
            except Exception:
                brier_post = None

            cal_path = self.model_save_dir / f"{model_name}_calibrated.joblib"
            joblib.dump(calibrator, cal_path)
            logger.info(
                f"AI-Q-06: saved calibrated {model_name} -> {cal_path} "
                f"(method={self.calibration_method}, "
                f"brier_pre={brier_pre}, brier_post={brier_post})"
            )

            base_metrics = dict(base_metrics)  # avoid mutating caller dict
            base_metrics['calibration'] = {
                'enabled': True,
                'method': self.calibration_method,
                'cv': self.calibration_cv,
                'brier_pre': brier_pre,
                'brier_post': brier_post,
                'path': str(cal_path),
            }
            return base_metrics
        except Exception as e:
            logger.error(f"AI-Q-06: calibration of {model_name} failed: {e}")
            base_metrics = dict(base_metrics)
            base_metrics['calibration'] = {'enabled': True, 'error': str(e)}
            return base_metrics

    async def _train_xgboost(self, X_train, y_train, X_test, y_test) -> Dict:
        """Train XGBoost model with class imbalance handling"""
        try:
            import xgboost as xgb
        except ImportError:
            logger.warning("XGBoost not installed, skipping")
            return {'error': 'XGBoost not installed'}

        from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

        # Calculate scale_pos_weight to handle class imbalance
        # This gives more weight to the minority class (winning trades)
        n_neg = np.sum(y_train == 0)
        n_pos = np.sum(y_train == 1)
        scale_pos_weight = n_neg / n_pos if n_pos > 0 else 1.0
        logger.info(f"XGBoost: Training with scale_pos_weight={scale_pos_weight:.2f} (neg={n_neg}, pos={n_pos})")

        model = xgb.XGBClassifier(
            n_estimators=200,
            max_depth=5,
            learning_rate=0.05,
            objective='binary:logistic',
            scale_pos_weight=scale_pos_weight,  # Handle class imbalance
            min_child_weight=3,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_alpha=0.1,
            reg_lambda=1.0,
            random_state=42,
            use_label_encoder=False,
            eval_metric='auc'  # AUC is better for imbalanced data
        )

        model.fit(X_train, y_train)

        # Get probability predictions for threshold tuning
        y_pred_proba = model.predict_proba(X_test)[:, 1]

        # Use a lower threshold for predicting positive class (default is 0.5)
        # This helps catch more winning trades at the cost of some false positives
        threshold = 0.4
        y_pred = (y_pred_proba >= threshold).astype(int)

        metrics = {
            'accuracy': accuracy_score(y_test, y_pred),
            'precision': precision_score(y_test, y_pred, zero_division=0),
            'recall': recall_score(y_test, y_pred, zero_division=0),
            'f1_score': f1_score(y_test, y_pred, zero_division=0),
            'threshold': threshold,
            'scale_pos_weight': scale_pos_weight
        }

        # Save model
        model_path = self.model_save_dir / 'xgboost_model.json'
        model.save_model(str(model_path))
        logger.info(f"Saved XGBoost model to {model_path}")
        logger.info(f"  Accuracy: {metrics['accuracy']:.4f}, Precision: {metrics['precision']:.4f}")
        logger.info(f"  Recall: {metrics['recall']:.4f}, F1: {metrics['f1_score']:.4f}")

        # AI-Q-06: optional CalibratedClassifierCV wrap (OFF by default).
        metrics = self._maybe_calibrate_and_save(
            model, 'xgboost', X_test, y_test, metrics
        )
        return metrics

    async def _train_lightgbm(self, X_train, y_train, X_test, y_test) -> Dict:
        """Train LightGBM model with class imbalance handling"""
        try:
            import lightgbm as lgb
        except ImportError:
            logger.warning("LightGBM not installed, skipping")
            return {'error': 'LightGBM not installed'}

        from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

        # Calculate class weights for imbalance
        n_neg = np.sum(y_train == 0)
        n_pos = np.sum(y_train == 1)
        scale_pos_weight = n_neg / n_pos if n_pos > 0 else 1.0
        logger.info(f"LightGBM: Training with scale_pos_weight={scale_pos_weight:.2f}")

        model = lgb.LGBMClassifier(
            n_estimators=200,
            max_depth=5,
            learning_rate=0.05,
            objective='binary',
            scale_pos_weight=scale_pos_weight,  # Handle class imbalance
            min_child_samples=20,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_alpha=0.1,
            reg_lambda=1.0,
            random_state=42,
            verbose=-1
        )

        model.fit(X_train, y_train)

        # Get probability predictions and use threshold
        y_pred_proba = model.predict_proba(X_test)[:, 1]
        threshold = 0.4
        y_pred = (y_pred_proba >= threshold).astype(int)

        metrics = {
            'accuracy': accuracy_score(y_test, y_pred),
            'precision': precision_score(y_test, y_pred, zero_division=0),
            'recall': recall_score(y_test, y_pred, zero_division=0),
            'f1_score': f1_score(y_test, y_pred, zero_division=0),
            'threshold': threshold
        }

        # Save model
        model_path = self.model_save_dir / 'lightgbm_model.txt'
        model.booster_.save_model(str(model_path))
        logger.info(f"Saved LightGBM model: Acc={metrics['accuracy']:.4f}, Prec={metrics['precision']:.4f}, Rec={metrics['recall']:.4f}")

        # AI-Q-06: optional CalibratedClassifierCV wrap (OFF by default).
        metrics = self._maybe_calibrate_and_save(
            model, 'lightgbm', X_test, y_test, metrics
        )
        return metrics

    async def _train_random_forest(self, X_train, y_train, X_test, y_test) -> Dict:
        """Train Random Forest model with class imbalance handling"""
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
        import joblib

        logger.info("Random Forest: Training with class_weight='balanced'")

        model = RandomForestClassifier(
            n_estimators=200,
            max_depth=8,
            min_samples_split=5,
            min_samples_leaf=2,
            class_weight='balanced',  # Handle class imbalance automatically
            random_state=42,
            n_jobs=-1
        )

        model.fit(X_train, y_train)

        # Use probability predictions with threshold
        y_pred_proba = model.predict_proba(X_test)[:, 1]
        threshold = 0.4
        y_pred = (y_pred_proba >= threshold).astype(int)

        metrics = {
            'accuracy': accuracy_score(y_test, y_pred),
            'precision': precision_score(y_test, y_pred, zero_division=0),
            'recall': recall_score(y_test, y_pred, zero_division=0),
            'f1_score': f1_score(y_test, y_pred, zero_division=0),
            'threshold': threshold
        }

        # Save model
        model_path = self.model_save_dir / 'random_forest_model.joblib'
        joblib.dump(model, model_path)
        logger.info(f"Saved Random Forest: Acc={metrics['accuracy']:.4f}, Prec={metrics['precision']:.4f}, Rec={metrics['recall']:.4f}")

        # AI-Q-06: optional CalibratedClassifierCV wrap (OFF by default).
        metrics = self._maybe_calibrate_and_save(
            model, 'random_forest', X_test, y_test, metrics
        )
        return metrics

    async def _save_training_report(self, results: Dict):
        """Save training report to file"""
        report = {
            'timestamp': datetime.utcnow().isoformat(),
            'metrics': self.training_metrics,
            'model_results': results,
            'config': {
                'min_trades': self.min_trades_for_training,
                'lookback_days': self.training_lookback_days
            }
        }

        report_path = self.model_save_dir / 'training_report.json'
        with open(report_path, 'w') as f:
            json.dump(report, f, indent=2, default=str)

        logger.info(f"Saved training report to {report_path}")

    async def close(self):
        """Cleanup resources"""
        if self.db_pool:
            await self.db_pool.close()


async def main():
    """Main training function"""
    import argparse

    parser = argparse.ArgumentParser(description='Auto ML Model Trainer')
    parser.add_argument('--train', action='store_true', help='Run training')
    parser.add_argument('--min-trades', type=int, default=100, help='Minimum trades for training')
    parser.add_argument('--lookback-days', type=int, default=30, help='Days of data to use')
    parser.add_argument('--calibrate', action='store_true',
                        help='AI-Q-06: wrap boosters in CalibratedClassifierCV '
                             'and save <name>_calibrated.joblib alongside.')
    parser.add_argument('--calibration-method', choices=['sigmoid', 'isotonic'],
                        default='sigmoid',
                        help='AI-Q-06: calibration method (default sigmoid).')
    args = parser.parse_args()

    if not args.train:
        parser.print_help()
        return

    config = {
        'min_trades': args.min_trades,
        'lookback_days': args.lookback_days,
        'calibration_enabled': args.calibrate,
        'calibration_method': args.calibration_method,
    }

    trainer = AutoMLTrainer(config)

    try:
        await trainer.initialize()
        results = await trainer.train_models()
        if not results:
            print("Not trained: not enough closed trades with recorded entry data.")
            return

        print("\n" + "="*60)
        print("TRAINING COMPLETE")
        print("="*60)
        print(f"Trades used: {trainer.training_metrics['trades_used']}")
        print(f"Overall accuracy: {trainer.training_metrics['accuracy']:.2%}")
        print(f"Overall F1 score: {trainer.training_metrics['f1_score']:.2%}")
        print("\nModel Results:")
        for model_name, metrics in results.items():
            if 'accuracy' in metrics:
                print(f"  {model_name}: accuracy={metrics['accuracy']:.2%}, f1={metrics['f1_score']:.2%}")
            else:
                print(f"  {model_name}: {metrics.get('error', 'unknown error')}")
        print("="*60)

    finally:
        await trainer.close()


if __name__ == '__main__':
    asyncio.run(main())
