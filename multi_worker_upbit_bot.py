import os
import time
import threading
import queue
from dataclasses import dataclass
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import pyupbit

# ================= 설정 =================
PAPER = True               # 처음엔 True 강추
INTERVAL = "minute5"
SCAN_EVERY_SEC = 20

TOTAL_CASH = 150_000
WORKERS = 3
CASH_PER_WORKER = TOTAL_CASH // WORKERS  # 50,000

# 신호(예시): 3단계 + BTC 레짐(신규 진입만)
MIN_KRW_1H_VOL = 300_000_000
EMA_FAST = 20
EMA_SLOW = 60
BREAKOUT_LOOKBACK = 20
VOL_SPIKE_MULT = 1.8

# 청산
STOP_LOSS = -0.015
TAKE_PROFIT = 0.03
TRAIL_FROM_PEAK = 0.012
TIME_STOP_MIN = 90

# 비용(단순 반영: paper에서만 사용 예시)
FEE_BPS = 5.0
SLIP_BPS = 5.0
COST_PER_SIDE = (FEE_BPS + SLIP_BPS) / 10_000.0

# 워커별 동시 1포지션(장기 프로젝트면 단순하게 시작 추천)
ONE_POSITION_PER_WORKER = True
# =======================================

def now():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")

def ema(s: pd.Series, span: int) -> pd.Series:
    return s.ewm(span=span, adjust=False).mean()

def get_ohlcv(ticker: str, count=200) -> pd.DataFrame | None:
    df = pyupbit.get_ohlcv(ticker, interval=INTERVAL, count=count)
    if df is None or df.empty:
        return None
    df = df.rename(columns=str.lower)
    return df

def krw_vol_1h(df: pd.DataFrame) -> float:
    last12 = df.tail(12)
    return float((last12["close"] * last12["volume"]).sum())

def btc_regime_on(btc_df: pd.DataFrame) -> bool:
    c = btc_df["close"]
    ef = ema(c, EMA_FAST).iloc[-1]
    es = ema(c, EMA_SLOW).iloc[-1]
    return bool(ef > es)

def entry_signal(df: pd.DataFrame) -> bool:
    # 1) liquidity
    if krw_vol_1h(df) < MIN_KRW_1H_VOL:
        return False

    close = df["close"]
    vol = df["volume"]

    ef = ema(close, EMA_FAST).iloc[-1]
    es = ema(close, EMA_SLOW).iloc[-1]
    if not (ef > es):
        return False

    mom_1h = close.iloc[-1] / close.iloc[-12] - 1.0
    if mom_1h <= 0:
        return False

    recent_high = close.iloc[-(BREAKOUT_LOOKBACK+1):-1].max()
    if not (close.iloc[-1] > recent_high):
        return False

    vol_avg = vol.iloc[-(BREAKOUT_LOOKBACK+1):-1].mean()
    if not (vol.iloc[-1] > vol_avg * VOL_SPIKE_MULT):
        return False

    return True

def get_price(ticker: str) -> float | None:
    return pyupbit.get_current_price(ticker)

def upbit_client():
    access = os.environ.get("UPBIT_ACCESS_KEY")
    secret = os.environ.get("UPBIT_SECRET_KEY")
    if not access or not secret:
        raise RuntimeError("환경변수 UPBIT_ACCESS_KEY / UPBIT_SECRET_KEY 설정 필요")
    return pyupbit.Upbit(access, secret)

@dataclass
class Position:
    ticker: str
    qty: float
    entry: float
    entry_time: datetime
    peak: float

class Shared:
    def __init__(self):
        self.ticker_lock = threading.Lock()
        self.ticker_claims: set[str] = set()  # “현재 누가 들고/예약한” 종목
        self.signal_q: queue.Queue[str] = queue.Queue(maxsize=500)
        self.stop_event = threading.Event()

shared = Shared()

class Worker(threading.Thread):
    def __init__(self, wid: int):
        super().__init__(daemon=True)
        self.wid = wid
        self.cash = float(CASH_PER_WORKER)
        self.pos: Position | None = None

    def log(self, msg: str):
        print(f"[{now()}] W{self.wid} {msg}", flush=True)

    def claim_release(self, ticker: str):
        with shared.ticker_lock:
            shared.ticker_claims.discard(ticker)

    def buy(self, ticker: str, price: float):
        # paper: 비용 반영해서 qty 산정
        spend = min(self.cash, float(CASH_PER_WORKER))
        if spend <= 0:
            self.log("no cash")
            self.claim_release(ticker)
            return

        effective = spend * (1.0 - COST_PER_SIDE)
        qty = effective / price

        if PAPER:
            self.cash -= spend
            self.pos = Position(ticker=ticker, qty=qty, entry=price, entry_time=datetime.now(), peak=price)
            self.log(f"PAPER BUY {ticker} price={price:.0f} spend={spend:.0f} qty={qty:.6f}")
        else:
            # 실거래는 시장가 주문 (주의: 체결 평균가/수량 조회 로직 권장)
            up = upbit_client()
            up.buy_market_order(ticker, spend)
            self.cash -= spend  # 단순화
            self.pos = Position(ticker=ticker, qty=qty, entry=price, entry_time=datetime.now(), peak=price)
            self.log(f"REAL BUY {ticker} price~={price:.0f} spend={spend:.0f}")

    def sell(self, price: float, reason: str):
        assert self.pos is not None
        t = self.pos.ticker
        qty = self.pos.qty

        if PAPER:
            proceeds = qty * price * (1.0 - COST_PER_SIDE)
            pnl = (price / self.pos.entry - 1.0) * 100
            self.cash += proceeds
            self.log(f"PAPER SELL {t} price={price:.0f} value={proceeds:.0f} pnl={pnl:.2f}% reason={reason}")
        else:
            up = upbit_client()
            up.sell_market_order(t, qty)
            pnl = (price / self.pos.entry - 1.0) * 100
            self.log(f"REAL SELL {t} price~={price:.0f} pnl={pnl:.2f}% reason={reason}")

        self.pos = None
        self.claim_release(t)

    def should_exit(self, price: float) -> str | None:
        assert self.pos is not None
        self.pos.peak = max(self.pos.peak, price)

        ret = price / self.pos.entry - 1.0
        peak_dd = price / self.pos.peak - 1.0
        if datetime.now() - self.pos.entry_time > timedelta(minutes=TIME_STOP_MIN):
            return "time_stop"
        if ret <= STOP_LOSS:
            return "stop_loss"
        if ret >= TAKE_PROFIT:
            return "take_profit"
        if peak_dd <= -TRAIL_FROM_PEAK:
            return "trailing_stop"
        return None

    def run(self):
        self.log(f"start cash={self.cash:.0f}")
        while not shared.stop_event.is_set():
            try:
                # 1) 포지션 관리
                if self.pos is not None:
                    price = get_price(self.pos.ticker)
                    if price:
                        reason = self.should_exit(price)
                        if reason:
                            self.sell(price, reason)
                    time.sleep(2)
                    continue

                # 2) 신규 진입 (워커당 1포지션이면 큐에서 하나만)
                ticker = shared.signal_q.get(timeout=1.0)
                if ONE_POSITION_PER_WORKER and self.pos is not None:
                    # 혹시나 경쟁상황이면 claim 해제
                    self.claim_release(ticker)
                    continue

                price = get_price(ticker)
                if not price:
                    self.claim_release(ticker)
                    continue

                self.buy(ticker, price)

            except queue.Empty:
                continue
            except Exception as e:
                self.log(f"ERROR {e}")
                time.sleep(2)

class Scanner(threading.Thread):
    def __init__(self, tickers: list[str]):
        super().__init__(daemon=True)
        self.tickers = tickers

    def log(self, msg: str):
        print(f"[{now()}] SCAN {msg}", flush=True)

    def try_claim(self, ticker: str) -> bool:
        with shared.ticker_lock:
            if ticker in shared.ticker_claims:
                return False
            shared.ticker_claims.add(ticker)
            return True

    def run(self):
        self.log(f"start tickers={len(self.tickers)}")
        while not shared.stop_event.is_set():
            try:
                # BTC 레짐 OFF면 신규 매수 신호 생산 자체를 중단
                btc = get_ohlcv("KRW-BTC", count=200)
                if btc is None:
                    time.sleep(SCAN_EVERY_SEC)
                    continue

                if not btc_regime_on(btc):
                    self.log("BTC regime OFF -> skip new entries")
                    time.sleep(SCAN_EVERY_SEC)
                    continue

                # 스캔
                for t in self.tickers:
                    if shared.stop_event.is_set():
                        break

                    # 이미 누가 보유/예약이면 skip
                    with shared.ticker_lock:
                        if t in shared.ticker_claims:
                            continue

                    df = get_ohlcv(t, count=200)
                    if df is None or len(df) < 120:
                        continue

                    if entry_signal(df):
                        # claim 후 큐에 넣기
                        if self.try_claim(t):
                            try:
                                shared.signal_q.put_nowait(t)
                                self.log(f"signal -> queued {t}")
                            except queue.Full:
                                # 큐가 꽉 차면 claim 풀고 넘어감
                                with shared.ticker_lock:
                                    shared.ticker_claims.discard(t)

                    time.sleep(0.05)  # API 부담 완화

                time.sleep(SCAN_EVERY_SEC)

            except Exception as e:
                self.log(f"ERROR {e}")
                time.sleep(5)

def main():
    tickers = pyupbit.get_tickers(fiat="KRW")
    tickers = [t for t in tickers if t != "KRW-BTC"]

    scanner = Scanner(tickers)
    workers = [Worker(i+1) for i in range(WORKERS)]

    scanner.start()
    for w in workers:
        w.start()

    print(f"[{now()}] RUNNING (PAPER={PAPER}). Ctrl+C to stop.", flush=True)
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        print(f"[{now()}] stopping...", flush=True)
        shared.stop_event.set()
        time.sleep(2)

if __name__ == "__main__":
    main()
