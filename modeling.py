"""Actual scikit-learn models, split by independent integrated samples."""
from dataclasses import dataclass
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.multioutput import MultiOutputRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.cross_decomposition import PLSRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor

@dataclass
class ModelResult:
    estimator: object
    algorithm: str
    features: list
    targets: list
    X_train: pd.DataFrame
    X_val: pd.DataFrame
    y_train: pd.DataFrame
    y_val: pd.DataFrame
    pred_train: np.ndarray
    pred_val: np.ndarray
    metrics: pd.DataFrame
    importance: pd.DataFrame | None
    loss: list | None
    parameters: dict

def make_estimator(algorithm, parameters, transform_y, n_features, n_targets, n_train):
    p=parameters
    if algorithm=="Linear regression":est=LinearRegression()
    elif algorithm=="Ridge":est=Ridge(alpha=p["alpha"])
    elif algorithm=="PLS":est=PLSRegression(n_components=min(p["components"],n_features,n_train-1),scale=False)
    elif algorithm=="KNN":est=KNeighborsRegressor(n_neighbors=min(p["neighbors"],n_train),weights=p["weights"])
    elif algorithm=="Decision tree":est=DecisionTreeRegressor(max_depth=p["depth"],min_samples_leaf=p["leaf"],random_state=42)
    elif algorithm=="Random forest":est=RandomForestRegressor(n_estimators=p["trees"],max_depth=p["depth"],min_samples_leaf=p["leaf"],max_features=p["max_features"],random_state=42,n_jobs=2)
    elif algorithm=="Gradient boosting":
        est=GradientBoostingRegressor(n_estimators=p["trees"],learning_rate=p["lr"],max_depth=p["depth"],random_state=42)
        if n_targets>1:est=MultiOutputRegressor(est)
    elif algorithm=="SVR":
        est=SVR(C=p["C"],epsilon=p["epsilon"],kernel=p["kernel"])
        if n_targets>1:est=MultiOutputRegressor(est)
    elif algorithm=="MLP":est=MLPRegressor(hidden_layer_sizes=tuple(p["units"] for _ in range(p["layers"])),
                                           activation=p["activation"],alpha=p["alpha"],learning_rate_init=p["lr"],
                                           max_iter=p["epochs"],batch_size=min(p["batch"],n_train),solver="adam",
                                           random_state=42,early_stopping=False)
    else:raise ValueError("Nieznany algorytm")
    pipeline=Pipeline([("scale",StandardScaler()),("model",est)])
    # Standardize targets as well to reduce differing scales; inverse in prediction.
    if transform_y:
        from sklearn.preprocessing import FunctionTransformer
        y_transform=Pipeline([("log",FunctionTransformer(np.log,np.exp,validate=True)),("scale",StandardScaler())])
    else:y_transform=StandardScaler()
    return TransformedTargetRegressor(regressor=pipeline,transformer=y_transform)

def predict_matrix(estimator,X):
    pred=np.asarray(estimator.predict(X))
    if pred.ndim==1:pred=pred[:,None]
    return np.maximum(pred,0.)

def per_target_metrics(y,pred,prefix):
    return pd.DataFrame({prefix+"_R2":r2_score(y,pred,multioutput="raw_values"),
                         prefix+"_MAE":mean_absolute_error(y,pred,multioutput="raw_values"),
                         prefix+"_RMSE":np.sqrt(mean_squared_error(y,pred,multioutput="raw_values"))},
                        index=y.columns)

def fit_model(data,features,targets,algorithm,parameters,train_fraction=.8,transform_y=True):
    """Split once, preprocess using training data only, evaluate on validation."""
    if not features or not targets:raise ValueError("Wybierz wejścia i wyjścia.")
    clean=data.dropna(subset=features+targets).copy()
    if clean.sample_id.duplicated().any():raise ValueError("Scal powtórzenia według sample_id przed treningiem.")
    if len(clean)<20:raise ValueError("Potrzeba co najmniej 20 kompletnych próbek.")
    if transform_y and (clean[targets]<=0).any().any():raise ValueError("Log wymaga dodatnich stężeń.")
    X,y=clean[features],clean[targets]
    X_train,X_val,y_train,y_val=train_test_split(X,y,train_size=train_fraction,random_state=2026)
    est=make_estimator(algorithm,parameters,transform_y,len(features),len(targets),len(X_train))
    est.fit(X_train,y_train)
    p_train,p_val=predict_matrix(est,X_train),predict_matrix(est,X_val)
    metrics=per_target_metrics(y_train,p_train,"train").join(per_target_metrics(y_val,p_val,"val"))
    final=est.regressor_.named_steps["model"]
    importance=None
    if algorithm=="Random forest":
        # MDI in standardized/log target space; correlation can distribute importance.
        importance=pd.DataFrame({"feature":features,"importance":final.feature_importances_,"method":"MDI"})
    elif algorithm=="MLP":
        # Permute only held-out validation input features; use inverse-transformed predictions.
        def negative_mae(estimator,X,y):
            return -mean_absolute_error(y,predict_matrix(estimator,X))
        pi=permutation_importance(est,X_val,y_val,scoring=negative_mae,n_repeats=8,random_state=713)
        importance=pd.DataFrame({"feature":features,"importance":pi.importances_mean,"sd":pi.importances_std,"method":"Permutation ΔMAE"})
    loss=list(final.loss_curve_) if algorithm=="MLP" else None
    return ModelResult(est,algorithm,features,targets,X_train,X_val,y_train,y_val,p_train,p_val,metrics,importance,loss,{**parameters,"transform_y":transform_y,"train_fraction":train_fraction})

def learning_curve(result):
    """Same validation examples, progressively larger subsets of training data."""
    rows=[];n=len(result.X_train);rng=np.random.default_rng(2026)
    order=rng.permutation(n)
    for count in sorted(set([max(10,int(n*f)) for f in [.25,.5,.75,1]])):
        if count>n:continue
        X,y=result.X_train.iloc[order[:count]],result.y_train.iloc[order[:count]]
        est=make_estimator(result.algorithm,result.parameters,result.parameters["transform_y"],len(result.features),len(result.targets),count)
        est.fit(X,y)
        rows.append({"n_train":count,"MAE train":mean_absolute_error(y,predict_matrix(est,X)),
                     "MAE validation":mean_absolute_error(result.y_val,predict_matrix(est,result.X_val))})
    return pd.DataFrame(rows)

def ablation(result):
    """Retrain excluding one feature, maintaining identical train/val samples."""
    if len(result.features)<2:return pd.DataFrame()
    rows=[]
    base=mean_absolute_error(result.y_val,result.pred_val)
    for removed in result.features:
        features=[f for f in result.features if f!=removed]
        est=make_estimator(result.algorithm,result.parameters,result.parameters["transform_y"],len(features),len(result.targets),len(result.X_train))
        est.fit(result.X_train[features],result.y_train)
        error=mean_absolute_error(result.y_val,predict_matrix(est,result.X_val[features]))
        rows.append({"removed":removed,"MAE validation":error,"delta_MAE":error-base})
    return pd.DataFrame(rows)

def noise_stress(result):
    """Add Gaussian errors to voltage features ONLY on validation, no retraining."""
    measurements=[c for c in result.features if c.startswith("E_")]
    rows=[];rng=np.random.default_rng(123)
    for sigma in [0,.5,1,2,5]:
        errors=[]
        for _ in range(5):
            X=result.X_val.copy()
            X[measurements]=X[measurements]+rng.normal(0,sigma,(len(X),len(measurements)))
            errors.append(mean_absolute_error(result.y_val,predict_matrix(result.estimator,X)))
        rows.append({"noise_SD_mV":sigma,"MAE_mean":np.mean(errors),"MAE_SD":np.std(errors,ddof=1)})
    return pd.DataFrame(rows)
