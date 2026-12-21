import unittest
import numpy as np
from forecasting import scores, seasonal_naive, backtest, interval_from_errors
from lstm import LSTM

class ForecastTest(unittest.TestCase):
    def test_metrics(self):
        m=scores([10,20],[9,22]);self.assertAlmostEqual(m["MAPE_pct"],10)
        self.assertAlmostEqual(m["RMSE"],np.sqrt(2.5));self.assertAlmostEqual(m["R2"],.9)
    def test_no_future_data(self):
        seen=[]
        def spy(y,h):seen.append(len(y));return np.repeat(y[-1],h)
        backtest(np.arange(40),{"spy":spy},[20,30],5)
        self.assertEqual(seen,[20,30])
    def test_band(self):
        lo,hi=interval_from_errors([10,20],[-1,2,3],.95)
        self.assertTrue(np.all(lo<[10,20]));self.assertTrue(np.all(hi>[10,20]))
    def test_lstm_training(self):
        rng=np.random.default_rng(44);x=rng.normal(0,.3,(80,5,1));y=x[:,-1,0]
        m=LSTM(1,hidden=5,seed=2);initial=np.mean((m.predict(x)-y)**2)
        history=m.fit(x,y,epochs=20)
        self.assertLess(history[-1],initial)
if __name__=="__main__":unittest.main()
