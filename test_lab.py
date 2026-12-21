import unittest
import numpy as np
import simulator as S
import modeling as M

class LabTest(unittest.TestCase):
    def setUp(self):
        self.rng=np.random.default_rng(42)
    def test_interference_and_charge(self):
        c=np.array([.3,1.4,1.2,.7,.8,2.])
        self.assertGreater(S.potential(c)[0],S.potential(c,interference=False)[0])
        self.assertLess(S.potential(c)[4],S.potential(c,interference=False)[4])
        self.assertGreater(S.conductivity(c,25),0)
    def test_measurement(self):
        m=S.simulate(S.WATER,rng=self.rng)
        self.assertLessEqual(m.elapsed,300);self.assertGreaterEqual(m.elapsed,60)
        self.assertTrue(np.all(np.isfinite(m.x)))
    def test_calibration(self):
        q=S.calibrate(0,rng=self.rng)
        self.assertGreater(q["r2"],.98)
    def test_models(self):
        records=S.campaign(40,2,"lab","EXP",.2,"auto",True,False,self.rng)
        df=S.integrate(records)
        self.assertEqual(len(df),40)
        self.assertTrue((df.n_repeats==2).all())
        models=[("Random forest",dict(trees=15,depth=5,leaf=2,max_features=.7)),("MLP",dict(units=12,layers=1,epochs=80,lr=.005,alpha=.001,batch=16,activation="tanh")),("Ridge",dict(alpha=.1))]
        for name,p in models:
            res=M.fit_model(df,S.FEATURES,S.TARGETS[:2],name,p)
            self.assertEqual(res.pred_val.shape,(8,2))
            self.assertTrue(np.isfinite(res.pred_val).all())
            if name in ["Random forest","MLP"]:self.assertEqual(len(res.importance),9)
            if name=="MLP":self.assertTrue(len(res.loss))
        self.assertEqual(len(M.noise_stress(res)),5)
        self.assertEqual(len(M.ablation(res)),len(S.FEATURES))
if __name__=="__main__":unittest.main()
