"""Cross-language regression tests: exported model inference must match Python."""
import json,subprocess,unittest
import numpy as np
from backend import train_request

def request(alg,target="all"):
    rng=np.random.default_rng(42)
    X=rng.normal(size=(80,10));C=np.exp(X[:,:6]*.3)
    return {"id":"test","action":"train","rows":[{"x":x.tolist(),"c":c.tolist(),"kind":"lab"} for x,c in zip(X,C)],
            "opts":{"algorithm":alg,"chosen":[True]*10,"target":target,"ratio":80,"logY":True,"lambda":.1,"neighbors":5,"depth":4,"trees":10,
                "boostTrees":10,"boostDepth":3,"boostEta":.1,"boostLambda":1,"boostGamma":0,"boostMin":1,"boostSub":1,"boostCols":1,
                "layers":2,"unitsByLayer":[8,12,16,16,16,16],"epochs":25,"activation":"tanh","lr":.005,"alpha":.001}}

class BackendTests(unittest.TestCase):
    def test_all_algorithms(self):
        for alg in ("linear","ridge","knn","tree","forest","xgb","mlp"):
            with self.subTest(alg=alg):
                q=request(alg);result=train_request(q)
                order=np.random.default_rng(2026).permutation(80);indices=order[64:]
                xs=[q["rows"][i]["x"] for i in indices]
                node='require("./frontend/predict.js");const p=JSON.parse(require("fs").readFileSync(0,"utf8"));const m=globalThis.CAVA_PREDICT.hydrate(p.model);console.log(JSON.stringify(p.X.map(x=>m.predict(x))))'
                out=subprocess.check_output(["node","-e",node],input=json.dumps({"model":result,"X":xs}),text=True)
                np.testing.assert_allclose(np.asarray(json.loads(out)),np.array([v["p"] for v in result["result"]]).T,atol=2e-5,rtol=2e-5)
                self.assertEqual(len(result["outs"]),6)
                self.assertEqual(result["nte"],16)
                if alg in ("forest","xgb","mlp"):self.assertEqual(len(result["importance"]),10)
    def test_insufficient_groups(self):
        q=request("ridge");q["rows"]=[q["rows"][0]]*80
        with self.assertRaises(ValueError):train_request(q)
    def test_single_ion(self):
        r=train_request(request("ridge","2"));self.assertEqual(r["outs"],[2])
    def test_missing_signals(self):
        q=request("ridge")
        for r in q["rows"][:10]:r["x"][0]=None
        self.assertEqual(train_request(q)["ntr"]+train_request(q)["nte"],70)
if __name__=="__main__":unittest.main()
