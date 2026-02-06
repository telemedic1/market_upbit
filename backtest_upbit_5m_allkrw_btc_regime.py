import os
import time
from dataclasses import dataclass
from datetime import datetime
from typing import Dict, List, Tuple, Optional

import numpy as np
import pandas as pd
import pyupbit
from tqdm import tqdm

# ================== 백테스트 설정 ==================
INTERVAL = "minute5"

# 업비트 분봉은 길게 뽑으려면 호출이 많이 필요합니다.
# 처음엔 30~90일로 테스트 후, 점점 늘리세요.
START = "2025-11-01"
END   = "2025-12-31"

# 포트폴리오
INITIAL_CASH = 1_000_000
KRW_PER_TRADE = 50_000
MAX_HOLDING = 3

# 비용: 매수/매도 각각 적용 (수수료 + 슬리피지)
FEE_BPS = 5.0        # 0.05% = 5 bps
SLIP_BPS = 5.0       # 0.05% = 5 bps
COST_PER_SIDE = (FEE_BPS + SLIP_BPS) / 10_000.0  # 예: 0.001 = 0.1% (매수/매도 각각)

# 3단계 신호 파라미터
MIN_KRW_1H_VOL = 300_000_000  # 최근 1시간 거래대금 최소 (원)
EMA_FAST = 20
EMA_SLOW = 60
BREAKOUT_LOOKBACK = 20
VOL_SPIKE_MULT = 1.8

# 청산 규칙
STOP_LOSS = -0.012        # -1.2%
TAKE_PROFIT = 0.02        # +2.0%
TRAIL_FROM_PEAK = 0.009   # 고점 대비 -0.9%
TIME_STOP_MIN = 60        # 60분 지나면 시간손절

# 데이터 캐시
CACHE_DIR = "cache_ohlcv"
os.makedirs(CACHE_DIR, exist_ok=True)

RESULT_DIR = "results"
os.makedirs(RESULT_DIR, exist_ok=True)

# 업비트 호출 간 딜레이(레이트리밋 완화)
API_SLEEP = 0.12
# ====================================================


def ema(series: pd.Series, span: int) -> pd.Series:
    return series.ewm(span=span, adjust=False).mean()


def to_dt(s: str) -> pd.Timestamp:
    return pd.Timestamp(s)


def cache_path(ticker: str) -> str:
    safe = ticker.replace("/", "_")
    return os.path.join(CACHE_DIR, f"{safe}_{INTERVAL}.parquet")


def load_cached_df(ticker: str) -> Optional[pd.DataFrame]:
    path = cache_path(ticker)
    if os.path.exists(path):
        try:
            return pd.read_parquet(path)
        except Exception:
            return None
    return None


def save_cached_df(ticker: str, df: pd.DataFrame):
    df.to_parquet(cache_path(ticker))


def fetch_ohlcv_range(ticker: str, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    """
    pyupbit.get_ohlcv는 to(마지막 시각 기준) + count 방식.
    긴 기간은 end부터 거꾸로 여러 번 호출해야 합니다.
    """
    cached = load_cached_df(ticker)
    if cached is not None and not cached.empty:
        cmin, cmax = cached.index.min(), cached.index.max()
        if cmin <= start and cmax >= end:
            return cached.loc[start:end].copy()

    frames = []
    to = end
    while True:
        df = pyupbit.get_ohlcv(ticker, interval=INTERVAL, to=to, count=200)
        time.sleep(API_SLEEP)

        if df is None or df.empty:
            break

        frames.append(df)
        earliest = df.index.min()
        if earliest <= start:
            break

        to = earliest - pd.Timedelta(minutes=5)

    if not frames:
        return pd.DataFrame()

    full = pd.concat(frames).sort_index()
    full = full[~full.index.duplicated(keep="last")]
    save_cached_df(ticker, full)

    return full.loc[start:end].copy()


def compute_signals(df: pd.DataFrame) -> pd.DataFrame:
    """
    df columns (lowercase): open, high, low, close, volume, value(있을 수도)
    """
    out = df.copy()
    close = out["close"]
    vol = out["volume"]

    out["ema_fast"] = ema(close, EMA_FAST)
    out["ema_slow"] = ema(close, EMA_SLOW)

    # 최근 1시간(5분봉 12개) 거래대금 근사
    out["krw_vol_1h"] = (close * vol).rolling(12).sum()

    # 최근 1시간 모멘텀
    out["mom_1h"] = close / close.shift(12) - 1.0

    # 돌파: 직전 20봉 최고가
    out["prev_high"] = close.shift(1).rolling(BREAKOUT_LOOKBACK).max()

    # 거래량 스파이크: 직전 20봉 평균
    out["prev_vol_avg"] = vol.shift(1).rolling(BREAKOUT_LOOKBACK).mean()

    # 3단계
    out["stage1_liq"] = out["krw_vol_1h"] >= MIN_KRW_1H_VOL
    out["stage2_trend"] = out["ema_fast"] > out["ema_slow"]
    out["stage2_mom"] = out["mom_1h"] > 0
    out["stage3_break"] = close > out["prev_high"]
    out["stage3_vol"] = vol > (out["prev_vol_avg"] * VOL_SPIKE_MULT)

    out["entry_signal_raw"] = (
        out["stage1_liq"] &
        out["stage2_trend"] &
        out["stage2_mom"] &
        out["stage3_break"] &
        out["stage3_vol"]
    )

    # 룩어헤드 방지: 신호 다음 봉에서 진입
    out["entry_signal"] = out["entry_signal_raw"].shift(1).fillna(False)

    return out


@dataclass
class Position:
    qty: float
    entry: float
    entry_time: pd.Timestamp
    peak: float


def should_exit(pos: Position, price: float, now: pd.Timestamp) -> Optional[str]:
    ret = price / pos.entry - 1.0
    peak_dd = price / pos.peak - 1.0

    if now - pos.entry_time >= pd.Timedelta(minutes=TIME_STOP_MIN):
        return "time_stop"
    if ret <= STOP_LOSS:
        return "stop_loss"
    if ret >= TAKE_PROFIT:
        return "take_profit"
    if peak_dd <= -TRAIL_FROM_PEAK:
        return "trailing_stop"
    return None


def summarize(equity_df: pd.DataFrame) -> Dict[str, float]:
    eq = equity_df["equity"].dropna()
    if eq.empty:
        return {"total_return": 0.0, "cagr": 0.0, "max_dd": 0.0, "sharpe": 0.0}

    total_return = float(eq.iloc[-1] / eq.iloc[0] - 1.0)
    peak = eq.cummax()
    dd = (eq / peak) - 1.0
    max_dd = float(dd.min())

    ret = eq.pct_change().fillna(0.0)
    if ret.std(ddof=0) == 0:
        sharpe = 0.0
    else:
        sharpe = float(np.sqrt(288 * 365) * ret.mean() / ret.std(ddof=0))  # 5분봉 기준 참고용

    days = (eq.index[-1] - eq.index[0]).days
    years = max(days / 365.25, 1e-9)
    cagr = (1.0 + total_return) ** (1.0 / years) - 1.0 if years > 0 else 0.0

    return {"total_return": total_return, "cagr": float(cagr), "max_dd": max_dd, "sharpe": sharpe}


def backtest_portfolio(
    data_map: Dict[str, pd.DataFrame],
    tickers: List[str],
    start: pd.Timestamp,
    end: pd.Timestamp,
    btc_sig: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    포트폴리오 백테스트:
      - 매 봉마다: 보유포지션 청산 체크(다음 봉 시가 체결 가정 단순화)
      - BTC 레짐 ON일 때만 신규 매수
      - 신규 매수는 진입 신호 종목 중 1시간 모멘텀 높은 순으로 채움
    """
    timeline = pd.date_range(start=start, end=end, freq="5min")
    cash = float(INITIAL_CASH)
    positions: Dict[str, Position] = {}

    equity_rows = []
    trade_rows = []

    for ts in tqdm(timeline, desc="Simulating"):
        # BTC 레짐: ema_fast > ema_slow 일 때만 신규 매수 허용
        regime_on = False
        if btc_sig is not None and ts in btc_sig.index:
            regime_on = bool(btc_sig.loc[ts, "regime_on"])

        # 1) 청산 체크
        for t in list(positions.keys()):
            df = data_map.get(t)
            if df is None or ts not in df.index:
                continue

            price_exit = float(df.loc[ts, "open"])  # 단순화: 청산은 해당 봉 시가
            pos = positions[t]
            if price_exit > pos.peak:
                pos.peak = price_exit

            reason = should_exit(pos, price_exit, ts)
            if reason:
                proceeds = pos.qty * price_exit * (1.0 - COST_PER_SIDE)
                pnl = (price_exit / pos.entry - 1.0) * 100.0
                cash += proceeds
                trade_rows.append({
                    "time": ts, "ticker": t, "side": "SELL",
                    "price": price_exit, "qty": pos.qty,
                    "reason": reason, "pnl_pct": pnl,
                    "btc_regime": int(regime_on),
                })
                del positions[t]

        # 2) 신규 진입 (BTC 레짐 ON일 때만)
        slots = MAX_HOLDING - len(positions)
        if regime_on and slots > 0 and cash >= KRW_PER_TRADE:
            candidates = []
            for t in tickers:
                if t in positions:
                    continue
                df = data_map.get(t)
                if df is None or df.empty or ts not in df.index:
                    continue
                if bool(df.loc[ts, "entry_signal"]):
                    mom = float(df.loc[ts, "mom_1h"])
                    candidates.append((t, mom))

            candidates.sort(key=lambda x: x[1], reverse=True)

            for t, mom in candidates[:slots]:
                if cash < KRW_PER_TRADE:
                    break
                df = data_map[t]
                price_entry = float(df.loc[ts, "open"])  # 단순화: 진입은 해당 봉 시가

                effective_buy = KRW_PER_TRADE * (1.0 - COST_PER_SIDE)
                qty = effective_buy / price_entry

                cash -= KRW_PER_TRADE
                positions[t] = Position(qty=qty, entry=price_entry, entry_time=ts, peak=price_entry)

                trade_rows.append({
                    "time": ts, "ticker": t, "side": "BUY",
                    "price": price_entry, "qty": qty,
                    "reason": f"signal(mom={mom:.4f})",
                    "pnl_pct": np.nan,
                    "btc_regime": int(regime_on),
                })

        # 3) 평가
        mv = 0.0
        for t, pos in positions.items():
            df = data_map.get(t)
            if df is None or ts not in df.index:
                continue
            price = float(df.loc[ts, "close"])
            mv += pos.qty * price * (1.0 - COST_PER_SIDE)

        equity_rows.append({
            "time": ts,
            "equity": cash + mv,
            "cash": cash,
            "positions": len(positions),
            "btc_regime": int(regime_on),
        })

    equity_df = pd.DataFrame(equity_rows).set_index("time")
    trades_df = pd.DataFrame(trade_rows)
    return equity_df, trades_df


def main():
    start = to_dt(START)
    end = to_dt(END)

    tickers = pyupbit.get_tickers(fiat="KRW")
    # 대상은 KRW 전체, 단 BTC는 레짐 기준으로만 쓰고 매매 대상에선 제외
    tickers = [t for t in tickers if t != "KRW-BTC"]

    print(f"[INFO] KRW tickers (ex BTC): {len(tickers)}  period: {START} ~ {END}")
    print(f"[INFO] Costs per side: {(COST_PER_SIDE*100):.3f}%  (fee+slip)")

    # --- BTC 레짐 데이터 준비 ---
    btc_df = fetch_ohlcv_range("KRW-BTC", start, end)
    if btc_df is None or btc_df.empty:
        raise RuntimeError("KRW-BTC data fetch failed.")
    btc_df = btc_df.rename(columns=str.lower)
    btc_sig = compute_signals(btc_df)
    btc_sig["regime_on"] = (btc_sig["ema_fast"] > btc_sig["ema_slow"])

    # --- 알트 데이터 수집 + 신호 계산 ---
    data_map: Dict[str, pd.DataFrame] = {}
    for t in tqdm(tickers, desc="Fetching OHLCV (cached)"):
        try:
            df = fetch_ohlcv_range(t, start, end)
            if df is None or df.empty:
                continue
            df = df.rename(columns=str.lower)
            df = compute_signals(df)
            data_map[t] = df
        except Exception:
            continue

    print(f"[INFO] Loaded data for {len(data_map)} tickers")

    equity_df, trades_df = backtest_portfolio(data_map, tickers, start, end, btc_sig)
    stats = summarize(equity_df)

    print("\n=== RESULT ===")
    print(f"Equity start: {equity_df['equity'].iloc[0]:.0f}")
    print(f"Equity end:   {equity_df['equity'].iloc[-1]:.0f}")
    print(f"Total Return: {stats['total_return']*100:.2f}%")
    print(f"CAGR:         {stats['cagr']*100:.2f}% (기간이 짧으면 의미 약함)")
    print(f"MaxDD:        {stats['max_dd']*100:.2f}%")
    print(f"Sharpe(5m):   {stats['sharpe']:.2f} (참고용)")
    print(f"Trades:       {len(trades_df)}")

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    equity_path = os.path.join(RESULT_DIR, f"equity_{stamp}.csv")
    trades_path = os.path.join(RESULT_DIR, f"trades_{stamp}.csv")
    equity_df.to_csv(equity_path, encoding="utf-8-sig")
    trades_df.to_csv(trades_path, index=False, encoding="utf-8-sig")

    print(f"\nSaved:\n- {equity_path}\n- {trades_path}")


if __name__ == "__main__":
    main()
