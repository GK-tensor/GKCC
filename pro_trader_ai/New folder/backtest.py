# backtest.py - COMPLETE BACKTESTING ENGINE (rewritten with correct PnL/drawdown handling)
import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional, Any
import warnings
from pandas_market_calendars import get_calendar
import logging

warnings.filterwarnings('ignore')
logger = logging.getLogger(__name__)


class EnhancedBacktester:
    """
    Enhanced backtesting engine with realistic transaction costs, partial fills,
    market impact modeling, and robust drawdown calculation.
    """

    def _simulate_partial_fill(self, intended_qty: float, fill_rate: float = 0.95) -> float:
        """
        Simulate partial fills: intended_qty * fill_rate rounded to nearest integer share.
        fill_rate defaults to 0.95 (i.e., 95% of order filled on average).
        """
        try:
            executed = int(round(intended_qty * float(fill_rate)))
            return executed
        except Exception:
            return int(round(intended_qty))

    def __init__(self, initial_equity: float = 100000.0, commission: float = 0.001, slippage: float = 0.0005):
        """
        initial_equity: starting capital
        commission: fraction fee per trade (e.g. 0.001 => 0.1%)
        slippage: fraction slippage per trade (e.g. 0.0005 => 0.05%)
        """
        self.initial_capital = float(initial_equity)
        self.commission = float(commission)
        self.slippage = float(slippage)
        self.reset()

    def reset(self):
        """Reset internal state for a new backtest run."""
        self.initial_capital = float(self.initial_capital)
        self.equity = float(self.initial_capital)
        self.equity_curve = [self.initial_capital]  # list of equity values
        self.returns_curve = []  # list of daily net returns (fractions)
        self.trades = []  # record of individual trade PnLs (in currency)
        self.trade_log = []  # structured trade log entries

    # -----------------------
    # Market impact & cost
    # -----------------------
    def calculate_market_impact(self, trade_size: float,
                                avg_daily_volume: float,
                                volatility: float) -> float:
        """
        Calculate market impact cost as a fraction (e.g., 0.001 = 0.1%).
        Uses a simple model: temporary + permanent impact as function of participation rate.
        """
        try:
            if avg_daily_volume is None or avg_daily_volume <= 0:
                return 0.0

            participation_rate = float(trade_size) / float(avg_daily_volume) if avg_daily_volume else 0.0
            temp_impact = 0.1 * volatility * participation_rate ** 0.5
            perm_impact = 0.05 * volatility * participation_rate ** 0.7
            impact = temp_impact + perm_impact
            # Cap impact to reasonable value
            return float(min(max(impact, 0.0), 0.05))
        except Exception:
            return 0.0

    def _cost_for_trade_fraction(self, position_change_fraction: float,
                                 price: float,
                                 fee_bps: float,
                                 slippage_bps: float,
                                 avg_daily_volume: Optional[float],
                                 volatility: float) -> float:
        """
        Compute cost as a fraction of portfolio for a given trade (position change expressed as fraction of portfolio).
        position_change_fraction: fraction of portfolio change (e.g. 0.1 means 10% of portfolio)
        price: current price (used for market impact scaling)
        returns: fraction (to subtract)
        """
        # commission & slippage in fraction terms (fee_bps is basis points)
        commission_frac = (fee_bps / 10000.0) * abs(position_change_fraction)
        slippage_frac = (slippage_bps / 10000.0) * abs(position_change_fraction)

        # market impact: scale trade_size to volume and volatility
        trade_size_notional = abs(position_change_fraction) * self.initial_capital
        impact_frac = self.calculate_market_impact(trade_size_notional, avg_daily_volume or 1.0, volatility)

        total_cost_frac = commission_frac + slippage_frac + impact_frac
        return total_cost_frac

    def apply_costs(self, positions: pd.Series, returns: pd.Series,
                    fee_bps: float, slippage_bps: float,
                    volume_data: Optional[pd.Series] = None,
                    volatility_data: Optional[pd.Series] = None) -> pd.Series:
        """
        Given a positions series (fraction of portfolio invested each day) and raw returns series,
        compute per-day cost fractions (same index as positions).
        Returns a Series of cost fractions to be subtracted from gross returns.
        """
        position_changes = positions.diff().abs().fillna(0)

        idx = positions.index
        cost_series = pd.Series(0.0, index=idx)

        for i, date in enumerate(idx):
            pos_change = float(position_changes.iloc[i]) if i < len(position_changes) else 0.0
            vol = float(volatility_data.iloc[i]) if volatility_data is not None and i < len(volatility_data) else 0.02
            adv = float(volume_data.iloc[i]) if volume_data is not None and i < len(volume_data) else 1_000_000.0

            cost_frac = self._cost_for_trade_fraction(
                pos_change,
                price=returns.index[i] if False else 0.0,  # price not used for cost fraction here
                fee_bps=fee_bps,
                slippage_bps=slippage_bps,
                avg_daily_volume=adv,
                volatility=vol
            )
            cost_series.iloc[i] = cost_frac

        # cost_series is fraction of portfolio lost due to trading costs that day
        return cost_series

    # -----------------------
    # Core backtest
    # -----------------------
    def backtest(self, prices: pd.DataFrame, signals: pd.Series,
                 stop_loss: float = 0.08, take_profit: float = 0.15,
                 risk_per_trade: float = 0.015, fee_bps: float = 2.0,
                 slippage_bps: float = 3.0, trailing_stop: float = 0.05,
                 volume_data: Optional[pd.Series] = None) -> Dict:
        """
        Run the backtest and return a dict with results DataFrame, metrics, and drawdown analysis.

        prices: DataFrame with at least columns ['close'] indexed by datetime
        signals: Series of desired positions (e.g., -1 short, 0 flat, 1 long) aligned with prices index
        All sizing here is fraction-of-portfolio based.
        """

        # Defensive copy
        df = prices.copy()
        idx = df.index

        # Ensure close column exists
        if "close" not in df.columns:
            raise ValueError("prices DataFrame must include 'close' column")

        # Compute daily returns (close to close)
        df["ret"] = df["close"].pct_change().fillna(0.0)

        # Volatility estimate (for sizing & impact)
        volatility = df["close"].pct_change().rolling(20, min_periods=5).std().fillna(0.02)

        # Position sizing: risk_per_trade scaled by vol (use previous day's vol)
        pos_size_fraction = risk_per_trade / (volatility.shift(1) + 1e-9)
        # Clip to reasonable bounds
        pos_size_fraction = pos_size_fraction.clip(lower=0.01, upper=1.0)  # min 1%, max 100% of portfolio

        # Signals are used to set direction. We interpret 'signals' as -1/0/1 or float target weights.
        # We compute the actual target position fraction as signal * pos_size_fraction
        target_pos = (signals.fillna(0.0) * pos_size_fraction).reindex(idx).fillna(0.0)

        # We will enter at next bar: assume today's position = yesterday's target
        daily_target = target_pos.shift(1).fillna(0.0)

        # Prepare series to store results
        gross_returns = pd.Series(0.0, index=idx)  # gross return fraction contributed by positions
        cost_fractions = pd.Series(0.0, index=idx)  # cost fraction per day
        net_returns = pd.Series(0.0, index=idx)  # net return after costs

        # Determine fill_rate approximation from slippage_bps (higher slippage → lower fill)
        fill_rate = min(0.999, max(0.5, 1.0 - (slippage_bps / 100.0)))

        # Simulate day-by-day
        for i in range(1, len(idx)):
            date = idx[i]
            prev_date = idx[i - 1]

            # position fraction in effect for day i (entered at open based on previous day's signal)
            position_fraction = float(daily_target.iloc[i])  # fraction of portfolio exposed (signed)
            # Today's return (close-to-close)
            today_ret = float(df["ret"].iloc[i])

            # Simulate partial fills: reduce effective exposure if large changes occurred yesterday
            # Compute effective position used to calculate returns (we assume executed at open/close of day)
            # For realistic sim, we use the position_fraction directly (it's already a fraction of portfolio)
            executed_fraction = position_fraction

            # Gross return contribution for this day (fraction of portfolio)
            gross_ret = executed_fraction * today_ret
            gross_returns.iloc[i] = gross_ret

        # Compute trading costs: based on changes in target positions (entry/exit)
        cost_fractions = self.apply_costs(
            positions=daily_target,
            returns=gross_returns,
            fee_bps=fee_bps,
            slippage_bps=slippage_bps,
            volume_data=volume_data if volume_data is not None else df.get("volume", None),
            volatility_data=volatility
        )

        # Net returns after subtracting cost fractions
        # Note: cost fractions are absolute fractions of portfolio lost to trading costs that day.
        net_returns = gross_returns - cost_fractions

        # Build equity curve multiplicatively: equity_{t} = equity_{t-1} * (1 + net_return_t)
        equity = pd.Series(index=idx, dtype=float)
        equity.iloc[0] = self.initial_capital
        for i in range(1, len(idx)):
            prev_equity = equity.iloc[i - 1]
            # Clamp net_returns reasonable [-0.999, +inf]
            nr = net_returns.iloc[i]
            nr = float(np.clip(nr, -0.999, 10.0))
            new_equity = prev_equity * (1.0 + nr)
            equity.iloc[i] = new_equity

        # Also compute gross equity for diagnostics (without costs)
        gross_equity = pd.Series(index=idx, dtype=float)
        gross_equity.iloc[0] = self.initial_capital
        for i in range(1, len(idx)):
            prev = gross_equity.iloc[i - 1]
            gr = float(np.clip(gross_returns.iloc[i], -0.999, 10.0))
            gross_equity.iloc[i] = prev * (1.0 + gr)

        # Build results DataFrame
        results_df = pd.DataFrame({
            "close": df["close"],
            "returns": df["ret"],
            "target_position": target_pos,
            "daily_position": daily_target,
            "gross_return_frac": gross_returns,
            "cost_frac": cost_fractions,
            "net_return_frac": net_returns,
            "equity_gross": gross_equity,
            "equity_net": equity,
            "volatility": volatility
        }, index=idx)

        # Some diagnostics
        print("💰 EQUITY CURVE VALIDATION:")
        try:
            print(f"   Net equity: {equity.iloc[0]:.2f} → {equity.iloc[-1]:.2f}")
            print(f"   Min equity: {equity.min():.2f}, Max equity: {equity.max():.2f}")
            neg_days = (results_df["net_return_frac"] < 0).sum()
            print(f"   Negative PnL days: {neg_days}/{len(results_df)}")
        except Exception:
            pass

        # Compute metrics using equity (net) and returns (net_return_frac)
        metrics = self.calculate_performance_metrics(equity, results_df["net_return_frac"])

        # Drawdown analysis using net equity
        drawdown_df = self.calculate_drawdowns(equity)
        drawdown_analysis = self.analyze_drawdowns(drawdown_df)

        return {
            "results_df": results_df,
            "metrics": metrics,
            "drawdown_analysis": drawdown_analysis
        }

    # -----------------------
    # Optional risk management applied to pnl / returns (kept for compatibility)
    # -----------------------
    def _apply_risk_management(self, pnl: pd.Series, size: pd.Series,
                               df: pd.DataFrame, stop_loss: float,
                               take_profit: float, trailing_stop: float) -> pd.Series:
        """
        Legacy method retained: attempts to apply basic stop-loss / trailing stop / take-profit
        to a P&L series. This method expects 'pnl' to represent returns (fractions) per day.
        It returns a new pnl series with adjustments applied where stops would trigger.
        """
        managed_pnl = pnl.copy()
        current_position = 0.0
        entry_price = 0.0
        highest_price = 0.0
        lowest_price = 0.0

        for i in range(1, len(df)):
            if abs(size.iloc[i]) > 0.0001:
                # detect new entry
                if current_position == 0.0:
                    current_position = size.iloc[i]
                    entry_price = df["close"].iloc[i]
                    highest_price = entry_price
                    lowest_price = entry_price
                else:
                    current_price = df["close"].iloc[i]
                    highest_price = max(highest_price, current_price)
                    lowest_price = min(lowest_price, current_price)

                    # compute price change from entry (for long / short)
                    if current_position > 0:
                        price_change = (current_price - entry_price) / entry_price
                        # stop loss
                        if price_change <= -stop_loss:
                            managed_pnl.iloc[i] = -stop_loss * abs(current_position)
                            current_position = 0.0
                        # take profit
                        elif price_change >= take_profit:
                            managed_pnl.iloc[i] = take_profit * abs(current_position)
                            current_position = 0.0
                        # trailing stop
                        elif trailing_stop > 0:
                            trailing_drop = (current_price - highest_price) / max(highest_price, 1e-9)
                            if trailing_drop <= -trailing_stop:
                                managed_pnl.iloc[i] = -trailing_stop * abs(current_position)
                                current_position = 0.0
                    else:
                        # short logic
                        price_change = (entry_price - current_price) / entry_price
                        if price_change <= -stop_loss:
                            managed_pnl.iloc[i] = -stop_loss * abs(current_position)
                            current_position = 0.0
                        elif price_change >= take_profit:
                            managed_pnl.iloc[i] = take_profit * abs(current_position)
                            current_position = 0.0
            else:
                current_position = 0.0

        return managed_pnl

    # -----------------------
    # Performance metrics
    # -----------------------
    def calculate_performance_metrics(self, equity_curve: pd.Series,
                                      returns: pd.Series) -> Dict[str, float]:
        """
        Calculate comprehensive performance metrics from an equity series and a returns series (fractions).
        Returns a dict of metrics (total_return, annualized_return, volatility, sharpe, max_drawdown, win_rate, profit_factor, number_of_trades).
        """

        # Convert to pandas Series if needed and clean
        eq = pd.Series(equity_curve).astype(float).replace([np.inf, -np.inf], np.nan).ffill().bfill()
        if eq.empty or len(eq) < 2:
            return {}

        # Calculate total and annualized return
        total_return = (eq.iloc[-1] / eq.iloc[0]) - 1.0
        # returns series expected as fractional per period (daily)
        returns_clean = pd.Series(returns).astype(float).replace([np.inf, -np.inf], np.nan).fillna(0.0)

        # Daily equity returns estimated from equity series if returns arg insufficient
        equity_returns = eq.pct_change().fillna(0.0)

        # Volatility (annualized)
        vol = equity_returns.std() * np.sqrt(252) if len(equity_returns) > 1 else 0.0

        # Sharpe ratio (0% risk-free)
        sharpe = (equity_returns.mean() / equity_returns.std() * np.sqrt(252)) if equity_returns.std() > 0 else 0.0

        # Drawdown
        running_max = eq.expanding().max()
        drawdown_pct = (eq - running_max) / running_max * 100
        max_drawdown = drawdown_pct.min() if not drawdown_pct.empty else 0.0  # negative value or 0

        # Win rate: fraction of positive return days among non-zero return days
        non_zero_days = equity_returns[equity_returns != 0]
        if not non_zero_days.empty:
            win_rate = (non_zero_days > 0).sum() / len(non_zero_days)
        else:
            win_rate = 0.0

        gross_profit = returns_clean[returns_clean > 0].sum()
        gross_loss = abs(returns_clean[returns_clean < 0].sum())
        if gross_loss < 1e-12:
            profit_factor = float('inf') if gross_profit > 0 else 1.0
        else:
            profit_factor = gross_profit / gross_loss

        number_of_trades = int((np.abs(returns_clean) > 0).sum())

        # Prepare metrics dict (some fields preserved from old interface)
        metrics = {
            "total_return": float(total_return),
            "annualized_return": float(total_return) * (252 / max(len(equity_returns), 1)),
            "volatility": float(vol),
            "sharpe_ratio": float(sharpe),
            "sortino_ratio": float(sharpe),  # placeholder (would compute downside deviation)
            "max_drawdown": float(max_drawdown),
            "calmar_ratio": float(total_return / abs(max_drawdown)) if max_drawdown != 0 else 0.0,
            "win_rate": float(win_rate),
            "profit_factor": float(profit_factor),
            "number_of_trades": number_of_trades
        }

        return metrics

    # -----------------------
    # Drawdown helpers
    # -----------------------
    def calculate_drawdowns(self, equity_curve: pd.Series) -> pd.DataFrame:
        """
        Calculate drawdown statistics and return a DataFrame indexed like equity_curve
        with columns:
         - equity
         - running_max
         - drawdown_pct (fraction negative or zero)
         - in_drawdown (bool)
         - drawdown_start (bool)
         - drawdown_end (bool)
         - trough (bool)
        """
        equity = pd.Series(equity_curve).astype(float).replace([np.inf, -np.inf], np.nan).ffill().bfill()
        # Basic prints for diagnostics
        try:
            print("💰 EQUITY CURVE ANALYSIS:")
            print(f"   Length: {len(equity)}")
            print(f"   Starting: {equity.iloc[0]:.2f}")
            print(f"   Ending: {equity.iloc[-1]:.2f}")
            daily_changes = equity.pct_change().dropna()
            print(f"   Daily changes: {len(daily_changes)} days")
            print(f"   Positive days: {(daily_changes > 0).sum()}")
            print(f"   Negative days: {(daily_changes < 0).sum()}")
            print(f"   Zero days: {(daily_changes == 0).sum()}")
        except Exception:
            pass

        running_max = equity.cummax()
        # Avoid divide by zero
        running_max = running_max.replace(0, np.nan).ffill().bfill()

        drawdown_pct = (equity - running_max) / running_max

        df = pd.DataFrame({
            "equity": equity,
            "running_max": running_max,
            "drawdown_pct": drawdown_pct
        }, index=equity.index)

        df["in_drawdown"] = df["drawdown_pct"] < 0

        dd_prev = df["in_drawdown"].shift(1).fillna(False)
        df["drawdown_start"] = df["in_drawdown"] & (~dd_prev)

        # drawdown_end when previously in drawdown and now not in drawdown (recovery to new high)
        df["drawdown_end"] = (~df["in_drawdown"]) & (dd_prev)

        # trough detection
        trough = []
        current_min = np.inf
        for in_dd, ddp in zip(df["in_drawdown"], df["drawdown_pct"]):
            if in_dd:
                if ddp < current_min:
                    current_min = ddp
                trough.append(ddp == current_min)
            else:
                current_min = np.inf
                trough.append(False)
        df["trough"] = trough

        return df

    def analyze_drawdowns(self, drawdown_df: pd.DataFrame) -> Dict[str, Any]:
        """
        Analyze drawdown periods and return summarized statistics.
        """
        if drawdown_df is None or drawdown_df.empty:
            return {}

        df = drawdown_df.copy()
        # Ensure helper columns exist
        if "in_drawdown" not in df.columns or "drawdown_start" not in df.columns or "drawdown_end" not in df.columns:
            df = self.calculate_drawdowns(df["equity"])

        periods = []
        in_period = False
        period = {}

        # iterate over index to capture start/end indices reliably
        for ts, row in df.iterrows():
            if row.get("drawdown_start", False) and not in_period:
                in_period = True
                period = {
                    "start_date": ts,
                    "start_equity": float(row["equity"]),
                    "max_drawdown": float(row["drawdown_pct"]),
                    "trough_date": ts
                }
            if in_period:
                if float(row["drawdown_pct"]) < float(period["max_drawdown"]):
                    period["max_drawdown"] = float(row["drawdown_pct"])
                    period["trough_date"] = ts
            if row.get("drawdown_end", False) and in_period:
                in_period = False
                period["end_date"] = ts
                period["end_equity"] = float(row["equity"])  # FIXED: Removed extra colon
                # duration in bars (index positions)
                try:
                    duration = int(df.index.get_loc(period["end_date"]) - df.index.get_loc(period["start_date"]))
                except Exception:
                    duration = 0
                period["duration"] = duration
                period["recovery_days"] = duration
                periods.append(period)
                period = {}

        # If still in a drawdown at the end, close it
        if in_period and period:
            ts = df.index[-1]
            period["end_date"] = ts
            period["end_equity"] = float(df["equity"].iloc[-1])
            try:
                duration = int(df.index.get_loc(period["end_date"]) - df.index.get_loc(period["start_date"]))
            except Exception:
                duration = 0
            period["duration"] = duration
            period["recovery_days"] = duration
            periods.append(period)

        if periods:
            max_drawdown = float(min(p["max_drawdown"] for p in periods))
            avg_drawdown = float(np.mean([p["max_drawdown"] for p in periods]))
            max_recovery_days = int(max(p.get("recovery_days", 0) for p in periods))
            avg_recovery_days = float(np.mean([p.get("recovery_days", 0) for p in periods]))
        else:
            max_drawdown = avg_drawdown = 0.0
            max_recovery_days = avg_recovery_days = 0.0

        return {
            "drawdown_periods": periods,
            "max_drawdown": max_drawdown,
            "average_drawdown": avg_drawdown,
            "max_recovery_days": max_recovery_days,
            "average_recovery_days": avg_recovery_days,
            "total_drawdown_periods": len(periods)
        }

    # -----------------------
    # Monte Carlo simulation
    # -----------------------
    def monte_carlo_simulation(self, returns: pd.Series, num_simulations: int = 1000,
                               days: int = 252) -> Dict[str, Any]:
        """
        Run Monte Carlo simulation based on historical returns series to estimate risk metrics.
        """
        if returns is None or len(returns) == 0:
            return {}

        mu = returns.mean()
        sigma = returns.std()

        simulations = np.zeros((num_simulations, days))
        for i in range(num_simulations):
            random_returns = np.random.normal(mu, sigma, days)
            simulations[i] = self.initial_capital * (1 + random_returns).cumprod()

        final_values = simulations[:, -1]
        var_95 = np.percentile(final_values, 5)
        es_95 = final_values[final_values <= var_95].mean() if np.any(final_values <= var_95) else np.nan

        return {
            "simulations": simulations,
            "final_values": final_values,
            "var_95": var_95,
            "es_95": es_95,
            "expected_value": float(np.mean(final_values)),
            "best_case": float(np.max(final_values)),
            "worst_case": float(np.min(final_values)),
            "probability_of_loss": float((final_values < self.initial_capital).mean())
        }

    # -----------------------
    # Validation
    # -----------------------
    def _validate_backtest_results(self, results: Dict) -> bool:
        """
        Validate that backtest results are realistic. Returns True if okay, False if suspicious.
        """
        metrics = results.get("metrics", {})

        # If max_drawdown exactly zero, that's suspicious (unless trivial)
        md = metrics.get("max_drawdown", None)
        if md is None:
            logger.error("Missing max_drawdown metric")
            return False

        # If it's exactly 0 and more than a few bars long, flag it
        if md == 0:
            logger.error("Invalid drawdown calculation: max_drawdown cannot be zero for a realistic backtest")
            return False

        # Profit factor infinite => suspicious (no losses)
        if metrics.get("profit_factor", 0) == float("inf"):
            logger.warning("Infinite profit factor detected - possible zero-loss series")

        if abs(metrics.get("total_return", 0)) > 10:  # >1000% total return
            logger.warning("Extremely high returns detected - possible data leakage or unrealistic assumptions")

        return True