"""Paired liquidation stress. Run python stress.py after the base case."""
import pandas as pd
from model import Terms, paths, waterfall, metrics, par_coupon
from run import OUT

if __name__ == '__main__':
    OUT.mkdir(exist_ok=True)
    t = Terms(haircut=.15)
    a = paths(t)
    row = metrics(a,waterfall(a,t),t)
    del a
    q = paths(t,pricing=True)
    row['price_per_100'] = 100*waterfall(q,t).pv.mean()/t.face
    row['par_coupon'] = par_coupon(q,t)
    row['spread_bp'] = 10000*(row['par_coupon']-t.rate)
    table = pd.DataFrame({'Merton_15pct_haircut':row})
    print(table)
    table.to_csv(OUT/'stress.csv')
