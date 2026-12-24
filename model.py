"""USD in millions. Rows are paths, columns are daily observations including day 0."""
from dataclasses import dataclass
import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Terms:
    btc: int = 1000
    spot: float = 90000
    face: float = 30
    reserve: float = 5
    coupon: float = .08
    multiple: float = 1.25
    years: int = 3
    mu: float = .10
    rate: float = .04  # nominal, compounded semiannually
    sigma: float = .60
    intensity: float = 2
    jump_mean: float = -.20  # log multiplier
    jump_sd: float = .15
    haircut: float = 0  # fraction lost on early BTC liquidation

    @property
    def assets(self):
        return self.btc * self.spot / 1e6

    @property
    def floor(self):
        return self.multiple * self.face

    @property
    def r(self):
        return 2 * np.log1p(self.rate / 2)


def paths(t, jumps=True, n=10000, seed=42, pricing=False):
    """Exact grid transitions. Reusing the seed pairs Brownian shocks across models."""
    rng = np.random.default_rng(seed)
    shape = (n, 252 * t.years)
    log_returns = rng.standard_normal(shape) * (t.sigma / np.sqrt(252))
    drift = t.r if pricing else t.mu
    if jumps:
        k = np.expm1(t.jump_mean + .5 * t.jump_sd**2)
        drift -= t.intensity * k
        counts = rng.poisson(t.intensity / 252, shape)
        # A sum of m independent normal jumps is normal with variance m * sd^2.
        hit = counts > 0
        m = counts[hit]
        log_returns[hit] += rng.normal(m * t.jump_mean, np.sqrt(m) * t.jump_sd)
    log_returns += (drift - .5 * t.sigma**2) / 252
    np.cumsum(log_returns, axis=1, out=log_returns)
    np.exp(log_returns, out=log_returns)
    return t.assets * np.column_stack((np.ones(n), log_returns))


def first_floor(a, t):
    breach = a < t.floor
    return np.where(breach.any(axis=1), breach.argmax(axis=1), a.shape[1])


def waterfall(a, t, floor_days=None):
    """Closed-form schedule for a non-earning reserve with equal coupons."""
    n, width = a.shape
    end = width - 1
    assert end == 252 * t.years
    c = t.face * t.coupon / 2
    due = np.arange(126, end + 1, 126)
    short = due[c * np.arange(1, len(due)+1) > t.reserve + 1e-10]
    cash_day = short[0] if short.size else end + 1
    floor_day = first_floor(a, t) if floor_days is None else floor_days
    day = np.minimum(floor_day, min(end, cash_day))
    # Floor has priority on ties. All exits settle accrued interest first.
    reason = np.select([day == floor_day, day == cash_day],
                       ['floor', 'cash'], default='maturity')
    default = reason != 'maturity'
    prior = np.maximum(0, (day - 1) // 126)
    balance = np.maximum(0, t.reserve - prior * c)
    accrued = c * (day / 126 - prior)
    cash_used = np.minimum(balance, accrued)
    assets = a[np.arange(n), day]
    proceeds = assets * (1 - t.haircut * default)
    btc_interest = np.minimum(proceeds, accrued - cash_used)
    principal = np.minimum(t.face, proceeds - btc_interest)
    interest = cash_used + btc_interest
    loss = np.maximum(0, t.face - principal + accrued - interest)
    loss[loss < 1e-10] = 0
    # Discount previous full coupons as an annuity, then the final settlement.
    factors = np.exp(-t.r * due / 252)
    pv = c * np.r_[0, factors.cumsum()][prior] + (principal + interest)*np.exp(-t.r*day/252)
    return pd.DataFrame(dict(day=day, reason=reason, default=default,
        exit_assets=assets, prior_coupons=prior, reserve_left=balance-cash_used,
        btc_interest=btc_interest, interest_paid=prior*c+interest,
        principal_paid=principal, loss=loss, pv=pv))


def metrics(a, x, t):
    """Physical measures. DD uses unconstrained terminal log assets."""
    logs = np.log(a[:, -1] / t.face)
    d = x.default
    return dict(pd=d.mean(), floor_pd=(x.reason=='floor').mean(),
        cash_pd=(x.reason=='cash').mean(), loss_pd=(x.loss>0).mean(),
        el_usd=x.loss.mean()*1e6, el_face=x.loss.mean()/t.face,
        lgd=x.loss[d].mean()/t.face if d.any() else np.nan,
        dd=logs.mean()/logs.std(ddof=1), terminal_below_face=(logs<0).mean(),
        mean_life=x.day.mean()/252)


def par_coupon(a, t):
    """Solve for the annual coupon making expected discounted receipts equal face."""
    from dataclasses import replace
    fd = first_floor(a, t)
    def value(c):
        return waterfall(a, replace(t, coupon=c), fd).pv.mean()
    lo, hi = 0., .50
    if not value(lo) <= t.face <= value(hi):
        raise ValueError('Par coupon outside search range')
    for _ in range(35):
        mid = (lo + hi)/2
        if value(mid) < t.face:
            lo = mid
        else:
            hi = mid
    if abs(value(hi)-t.face) > 1e-6:
        raise ValueError('Reserve timing discontinuity at candidate root')
    return hi
