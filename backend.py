"""Actual sklearn/XGBoost training. Export only JSON parameters for local inference.
No shared caches, no pickle, no filesystem model storage, no user data persisted.
"""
import json
import math
import numpy as np
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.neighbors import KNeighborsRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

MAX_ROWS=12000
def bounded(opts,k,lo,hi,integer=False):
    v=opts.get(k)
    if isinstance(v,bool) or not isinstance(v,(int,float)) or not math.isfinite(v) or not lo<=v<=hi or (integer and int(v)!=v):
        raise ValueError(f"Niepoprawny parametr: {k}.")
    return int(v) if integer else float(v)

def estimator(o,n_train,seed):
    a=o["algorithm"]
    if a=="linear":return LinearRegression()
    if a=="ridge":return Ridge(alpha=bounded(o,"lambda",0,10))
    if a=="knn":return KNeighborsRegressor(n_neighbors=min(n_train,bounded(o,"neighbors",1,30,True)))
    if a=="tree":return DecisionTreeRegressor(max_depth=bounded(o,"depth",1,12,True),min_samples_leaf=3,random_state=seed)
    if a=="forest":return RandomForestRegressor(n_estimators=bounded(o,"trees",5,80,True),max_depth=bounded(o,"depth",1,12,True),min_samples_leaf=3,max_features="sqrt",random_state=seed,n_jobs=1)
    if a=="xgb":
        from xgboost import XGBRegressor
        return XGBRegressor(objective="reg:squarederror",n_estimators=bounded(o,"boostTrees",10,150,True),
            max_depth=bounded(o,"boostDepth",1,8,True),learning_rate=bounded(o,"boostEta",.01,.3),
            reg_lambda=bounded(o,"boostLambda",0,10),gamma=bounded(o,"boostGamma",0,2),
            min_child_weight=bounded(o,"boostMin",1,15,True),subsample=bounded(o,"boostSub",.4,1),
            colsample_bytree=bounded(o,"boostCols",.4,1),importance_type="total_gain",
            random_state=seed,n_jobs=1,verbosity=0,tree_method="hist")
    if a=="mlp":
        layers=bounded(o,"layers",1,6,True)
        sizes=o.get("unitsByLayer")
        if not isinstance(sizes,list) or len(sizes)<layers:raise ValueError("Brak rozmiarów warstw.")
        units=tuple(bounded({"u":v},"u",4,128,True) for v in sizes[:layers])
        act=o.get("activation")
        if act not in ("tanh","relu"):raise ValueError("Niepoprawna funkcja aktywacji.")
        epochs=bounded(o,"epochs",25,300,True)
        cost=sum((a+1)*b for a,b in zip((sum(o["chosen"]),)+units,units+(1,)))*n_train*epochs*(6 if o["target"]=="all" else 1)
        if cost>300_000_000:raise ValueError("Zmniejsz liczbę warstw, neuronów lub epok.")
        return MLPRegressor(hidden_layer_sizes=units,activation=act,learning_rate_init=bounded(o,"lr",.001,.03),
                alpha=bounded(o,"alpha",0,.02),max_iter=epochs,random_state=seed,solver="adam")
    raise ValueError("Nieznany algorytm.")

def dump_tree(est):
    t=est.tree_
    return {"left":t.children_left.tolist(),"right":t.children_right.tolist(),"feature":t.feature.tolist(),
            "threshold":t.threshold.tolist(),"value":t.value.reshape(-1).tolist()}

def dump_xgb(est,X):
    trees=[json.loads(s) for s in est.get_booster().get_dump(dump_format="json")]
    def leaf(node,x):
        if "leaf" in node:return float(node["leaf"])
        j=int(node["split"].removeprefix("f"))
        child=node["yes"] if np.float32(x[j])<np.float32(node["split_condition"]) else node["no"]
        return leaf(next(c for c in node["children"] if c["nodeid"]==child),x)
    offset=float(est.predict(X[:1],output_margin=True)[0])-sum(leaf(t,X[0]) for t in trees)
    return {"type":"xgb","trees":trees,"offset":offset}

def serialize(est,alg,X,y):
    if alg in ("linear","ridge"):
        return {"type":"linear","coef":np.asarray(est.coef_).reshape(-1).tolist(),"intercept":float(est.intercept_)}
    if alg=="knn":return {"type":"knn","X":X.tolist(),"y":y.tolist(),"k":est.n_neighbors}
    if alg=="tree":return {"type":"tree","tree":dump_tree(est)}
    if alg=="forest":return {"type":"forest","trees":[dump_tree(t) for t in est.estimators_]}
    if alg=="xgb":return dump_xgb(est,X)
    return {"type":"mlp","coefs":[c.tolist() for c in est.coefs_],"bias":[b.tolist() for b in est.intercepts_],"activation":est.activation}

def score(y,p):
    y=np.asarray(y);p=np.asarray(p);err=y-p
    sst=np.sum((y-y.mean())**2)
    return {"r2":float(1-np.sum(err**2)/sst) if sst>1e-20 else None,
            "mae":float(np.mean(np.abs(err))),"rmse":float(np.sqrt(np.mean(err**2)))}

def train_request(request):
    if request.get("action")!="train":raise ValueError("Nieznane żądanie.")
    rows=request.get("rows");o=request.get("opts")
    if not isinstance(rows,list) or not isinstance(o,dict) or not 1<=len(rows)<=MAX_ROWS:
        raise ValueError("Niepoprawny lub zbyt duży zbiór danych (maksymalnie 12 000 wierszy).")
    chosen=o.get("chosen")
    if not isinstance(chosen,list) or len(chosen)!=10 or any(type(v)!=bool for v in chosen) or not any(chosen):
        raise ValueError("Wybierz wejścia X.")
    ids=[i for i,v in enumerate(chosen) if v]
    if o.get("target")=="all":outs=list(range(6))
    elif str(o.get("target")) in [str(i) for i in range(6)]:outs=[int(o["target"])]
    else:raise ValueError("Wybierz jon docelowy.")
    if type(o.get("logY"))!=bool:raise ValueError("Niepoprawny tryb transformacji Y.")
    ratio=bounded(o,"ratio",50,90,True)/100
    alg=o.get("algorithm")
    if alg not in ("linear","ridge","knn","tree","forest","xgb","mlp"):raise ValueError("Nieznany algorytm.")
    clean=[];groups={}
    for row in rows:
        try:
            if len(row["x"])!=10 or len(row["c"])!=6:raise ValueError("Niepoprawne kolumny.")
            x=[float(row["x"][i]) for i in ids];c=[float(v) for v in row["c"]]
            if not all(math.isfinite(v) and abs(v)<=1e7 for v in x) or not all(math.isfinite(v) and 0<v<=100 for v in c):continue
        except (TypeError,KeyError,IndexError):continue
        # Same matrix + composition stays in one group, matching the original UI.
        key=(str(row.get("kind"))[:30],tuple(round(v,12) for v in c))
        groups.setdefault(key,[]).append(len(clean))
        clean.append((x,c))
    if len(groups)<20:raise ValueError("Potrzeba co najmniej 20 różnych składów próbek z kompletnymi cechami.")
    g=list(groups.values())
    order=np.random.default_rng(2026).permutation(len(g))
    n=max(12,min(len(g)-5,round(len(g)*ratio)))
    train=[i for j in order[:n] for i in g[j]]
    val=[i for j in order[n:] for i in g[j]]
    X=np.asarray([v[0] for v in clean]);C=np.asarray([v[1] for v in clean])
    Xtr0,Xva0=X[train],X[val]
    scaler=StandardScaler().fit(Xtr0);Xtr=scaler.transform(Xtr0);Xva=scaler.transform(Xva0)
    if any(np.ptp(C[train,i])<1e-10 for i in outs):raise ValueError("Jon docelowy ma stałe stężenie w treningu. Wybierz inny jon lub kampanię mieszanin.")
    result=[];spec=[];models=[];losses=[];importance=[]
    def inverse(p):
        p=np.asarray(p)
        if o["logY"]:p=np.exp(np.clip(p,-20,6))
        return np.clip(p,0,100)
    with threadpool_limits(limits=1):
        for i in outs:
            y=C[train,i];yt=np.log(np.maximum(y,1e-8)) if o["logY"] else y
            est=estimator(o,len(train),137+i)
            fit_args={"eval_set":[(Xtr,yt)],"verbose":False} if alg=="xgb" else {}
            est.fit(Xtr,yt,**fit_args)
            p0=inverse(est.predict(Xtr));p1=inverse(est.predict(Xva))
            result.append({"ion":i,"y":C[val,i].tolist(),"p":p1.tolist(),"train":score(y,p0),"test":score(C[val,i],p1)})
            spec.append(serialize(est,alg,Xtr,yt));models.append(est)
            if alg in ("forest","xgb"):importance.append(np.asarray(est.feature_importances_))
            if alg=="xgb":losses.append(np.asarray(est.evals_result()["validation_0"]["rmse"])**2)
            if alg=="mlp":losses.append(np.asarray(est.loss_curve_)*2)
        imp=None
        if alg in ("forest","xgb"):
            imp=[{"id":i,"value":float(v),"sd":None} for i,v in zip(ids,np.mean(importance,axis=0))]
        elif alg=="mlp":
            pr=np.random.default_rng(713);base=np.mean([r["test"]["mae"] for r in result]);imp=[]
            for j,i in enumerate(ids):
                dif=[]
                for _ in range(8):
                    xx=Xva.copy();xx[:,j]=pr.permutation(xx[:,j])
                    err=np.mean([np.mean(np.abs(C[val,k]-inverse(m.predict(xx)))) for k,m in zip(outs,models)])
                    dif.append(err-base)
                imp.append({"id":i,"value":float(np.mean(dif)),"sd":float(np.std(dif,ddof=1))})
    # Different MLP early-stop lengths: average only epochs shared by every model.
    loss=np.mean([v[:min(map(len,losses))] for v in losses],axis=0).tolist() if losses else None
    response={"ids":ids,"outs":outs,"result":result,"ntr":len(train),"nte":len(val),"name":alg,
            "importance":imp,"loss":loss,"options":o,"scaler":{"mean":scaler.mean_.tolist(),"scale":scaler.scale_.tolist()},"estimators":spec}
    # Ensure protocol is strict JSON; reject over-large serialized forests/models.
    encoded=json.dumps(response,allow_nan=False,separators=(",",":"))
    if len(encoded)>12_000_000:raise ValueError("Model jest zbyt duży do zapisania w przeglądarce. Zmniejsz głębokość lub liczbę drzew.")
    return response
