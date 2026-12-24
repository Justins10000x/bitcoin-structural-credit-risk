"""Deterministic regression checks. Run with python checks.py."""
from dataclasses import replace
import numpy as np
from model import Terms, waterfall, paths, par_coupon

t = Terms()
a = np.full((5,757),90.)
a[1,63] = 20
a[2,126] = 37.5
a[3,630] = 29
a[4,1] = 36
x = waterfall(a,t)
assert x.reason.tolist() == ['cash','floor','cash','floor','floor']
np.testing.assert_allclose(x.loss,[0,10,0,2,0])
np.testing.assert_allclose(x.interest_paid,[6,.6,6,6,1.2/126])
np.testing.assert_allclose(x.btc_interest,[1,0,1,1,0])
assert x.reserve_left[0] == 0
y = waterfall(a[:1],replace(t,reserve=7.2))
assert y.reason[0]=='maturity' and y.day[0]==756
np.testing.assert_allclose(y.interest_paid,7.2)
np.testing.assert_allclose(par_coupon(a[:1],t),.04,atol=1e-9)
np.testing.assert_array_equal(paths(t,False,50),paths(replace(t,intensity=0),True,50))
print('All checks passed')
