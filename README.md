# market_upbit

Upbit KRW market backtesting (5m) with a 3-stage entry signal and BTC regime filter.

## Strategy (3-stage)
1) Liquidity filter: KRW volume (approx.) over last 1 hour
2) Trend/Momentum: EMA(20) > EMA(60) and 1h momentum > 0
3) Entry timing: Breakout above last N bars + volume spike

## BTC Regime Filter
- Use KRW-BTC (5m) regime:
  - `EMA(20) > EMA(60)` => allow new entries
  - otherwise, block new entries (existing positions are managed normally)

## How to run
```bash
pip install -r requirements.txt
python backtest_upbit_5m_allkrw_btc_regime.py
