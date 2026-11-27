# custom_strategies/pay_the_bills.py
"""Pay the Bills: put half the money in each of the two funds that have been winning.

Checked on the last trading day of the month:

    1. Look at five funds: US stocks (SPY), US tech (QQQ), foreign stocks (EFA),
       emerging markets (EEM) and gold (GLD).
    2. Keep the two that rose the most over 3, 6 and 12 months.
    3. Skip a fund if its price is below its own 200-day average. That means
       it has been falling.
    4. An empty seat goes to SHY, a short-term government bond fund, basically cash.
       The backtester pays nothing on money that just sits there so this gives better yield than cash.

Six funds in total. The backtester can only buy a fund once, so if both seats
are SHY it holds SHY once, with half the account.

Days before the start date say nothing. The backtester only buys when "hold"
shows up for the first time, and the earlier days are only there so the
averages are ready.
"""

import numpy as np
import pandas as pd

from config import CONFIG
from helpers.registry import register_strategy
from helpers.timeframe_utils import get_bars_for_period

# --- settings ---------------------------------------------------------------

_TIMEFRAME = CONFIG.get("timeframe", "D")
_MULTIPLIER = CONFIG.get("timeframe_multiplier", 1)
_START = CONFIG.get("start_date")

# The five funds we compare.
UNIVERSE = ("SPY", "QQQ", "EFA", "EEM", "GLD")
# Where an empty seat goes. Near-cash.
CASH = "SHY"
ALL_FUNDS = UNIVERSE + (CASH,)

# About 3, 6 and 12 months.
LOOKBACKS = (
    get_bars_for_period("63d", _TIMEFRAME, _MULTIPLIER), # 3 months
    get_bars_for_period("126d", _TIMEFRAME, _MULTIPLIER), # 6 months
    get_bars_for_period("252d", _TIMEFRAME, _MULTIPLIER), # 12 months
)
# "Healthy" means the price is above this average.
TREND_BARS = get_bars_for_period("200d", _TIMEFRAME, _MULTIPLIER)


# --- the rule, in small pieces ----------------------------------------------


def _closing_prices(prices, index):
    """Daily closing prices for every fund, lined up on the same dates.

    A missing day keeps the last known price.
    """
    columns = {}
    for name in ALL_FUNDS:
        columns[name] = prices[name]["Close"].reindex(index).ffill()
    return pd.DataFrame(columns, index=index)


def _percent_gained(closes, days):
    """How much the price rose over the last `days` trading days. 0.10 means up 10%."""
    price_back_then = closes.shift(days)
    return closes / price_back_then - 1


def _average_gain(closes, lookbacks):
    """Average of the 3, 6 and 12 month gains. Blank until all three exist."""
    gains = [_percent_gained(closes, days) for days in lookbacks]
    return sum(gains) / len(gains)


def _is_healthy(closes, trend):
    """True when the price is above its own average. Rising funds pass, falling ones don't."""
    average = closes.rolling(trend).mean()
    return closes > average


def _is_last_day_of_month(index):
    """True only on the last trading day of the month. That is the only day we decide."""
    dates = index
    if getattr(dates, "tz", None) is not None:
        dates = dates.tz_localize(None)
    month = pd.Series(dates).dt.to_period("M")
    next_bar_is_a_new_month = month.shift(-1) != month
    # The very last day has no "next" day, but we still decide on it.
    next_bar_is_a_new_month.iloc[-1] = True
    return pd.Series(next_bar_is_a_new_month.to_numpy(), index=index)


def _choose_two_funds(closes, lookbacks, trend):
    """Pick two funds at each month end, then keep that pick until the next month ends.

    A seat with nobody healthy in it gets SHY.
    """
    healthy = _is_healthy(closes, trend)
    score = _average_gain(closes[list(UNIVERSE)], lookbacks)
    score = score.where(healthy[list(UNIVERSE)])

    seat_one = pd.Series(pd.NA, index=closes.index, dtype="object")
    seat_two = pd.Series(pd.NA, index=closes.index, dtype="object")
    decision_days = closes.index[_is_last_day_of_month(closes.index).to_numpy()]

    for day in decision_days:
        ranking = score.loc[day].dropna().sort_values(ascending=False)
        picked = list(ranking.index[:2])
        while len(picked) < 2:
            picked.append(CASH)
        seat_one.at[day] = picked[0]
        seat_two.at[day] = picked[1]

    return seat_one.ffill(), seat_two.ffill()


def _no_decision_before_start(signal, index, start_date):
    """Set the signal to 0 before the start date, so the first real day can still be a buy."""
    start = pd.Timestamp(start_date)
    if getattr(index, "tz", None) is not None:
        start = start.tz_localize(index.tz)
    signal[index < start] = 0
    return signal


def pay_the_bills_logic(df, prices, symbol, lookbacks=LOOKBACKS, trend=TREND_BARS, start_date=None):
    """1 means hold this fund, -1 means don't, 0 means no decision yet.

    Called once per fund. Same two winners every time. Only those two get a 1.
    """
    closes = _closing_prices(prices, df.index)
    seat_one, seat_two = _choose_two_funds(closes, lookbacks, trend)

    # SHY in both seats is still one SHY holding.
    hold_this_one = seat_one.eq(symbol) | seat_two.eq(symbol)
    signal = np.where(hold_this_one, 1, -1)

    if start_date is not None:
        signal = _no_decision_before_start(signal, df.index, start_date)

    df["Signal"] = signal
    return df


# --- hook the backtester calls ----------------------------------------------


@register_strategy(
    name="Pay the Bills (Strongest Two)",
    # Hand us every fund's prices, not just the one being scored.
    dependencies=[name.lower() for name in ALL_FUNDS],
    params={
        "lookbacks": LOOKBACKS,
        "trend": TREND_BARS,
        "start_date": _START,
    },
)
def pay_the_bills(df, **kwargs):
    """Hold the two strongest healthy funds, half the account each."""
    prices = {}
    for name in ALL_FUNDS:
        prices[name] = kwargs[f"{name.lower()}_df"]

    return pay_the_bills_logic(
        df,
        prices,
        symbol=kwargs["symbol"],
        lookbacks=kwargs["lookbacks"],
        trend=kwargs["trend"],
        start_date=kwargs["start_date"],
    )
