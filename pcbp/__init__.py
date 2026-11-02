"""PCBP — Predictive Crypto Bot Platform.

A self-learning Python crypto trading bot with:
- online (incremental) learning that keeps learning with or without AI assist
- persistent memory (journal + model checkpoints) so it remembers across runs
- Alpaca paper-trading-first execution with hard live-trading interlocks
- optional Z.AI GLM-5.3 assistance for regime analysis and tuning hints
"""

__version__ = "0.2.0"

from pcbp.config import BotConfig, TradingMode  # noqa: F401
