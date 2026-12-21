"""C.A.V.A. Electronic Tongue AI Lab — Streamlit teaching app."""
import inspect
import time
import uuid
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import simulator as S
import modeling as M
import hmac

st.set_page_config(page_title="C.A.V.A. Electronic Tongue AI Lab", page_icon="🧪", layout="wide")
st.markdown("""<style>
.block-container{max-width:1450px;padding-top:1.6rem}
[data-testid="stSidebar"]{background:#e8f0ed}
div[data-testid="stMetric"]{background:#eaf2ee;padding:10px 14px;border:1px solid #d5e5de;border-radius:10px}
h1,h2,h3{letter-spacing:-.025em}
</style>""",unsafe_allow_html=True)

def check_password():
    if st.session_state.get("authenticated", False):
        return True

    st.title("C.A.V.A. Electronic Tongue AI Lab")
    st.subheader("Wirtualne laboratorium badawcze")
    st.info("Wprowadź hasło przekazane przez prowadzącego.")

    def verify():
        entered = st.session_state.pop("password_input", "")
        expected = st.secrets["APP_PASSWORD"]

        st.session_state["authenticated"] = hmac.compare_digest(
            entered.encode("utf-8"),
            expected.encode("utf-8")
        )

    with st.form("login_form"):
        st.text_input(
            "Hasło dostępu",
            type="password",
            key="password_input"
        )
        st.form_submit_button("Wejdź do laboratorium", on_click=verify)

    if st.session_state.get("authenticated") is False:
        st.error("Nieprawidłowe hasło.")

    return False

if not check_password():
    st.stop()

PAGES=["Laboratorium","Pomiar wstępny","Kampania","Integracja danych","Analiza EDA","Modele AI","Eksperymenty ML","Test rzeczny"]
DEFAULTS={"records":[],"data":None,"calibrations":{},"prelim":{},"history":[],"result":None,"rng":np.random.default_rng(2026),"mask_previous":[S.IONS[0]],"selected_ions":[S.IONS[0]],"last_trace":None,"last_delta":None,"blind":None,"diagnostic":{},"last_manual":None}
for key,val in DEFAULTS.items():
    if key not in st.session_state:st.session_state[key]=val
state=st.session_state
rng=state.rng
st.sidebar.markdown("## C.A.V.A.\n**Research Lab**")
page=st.sidebar.radio("Etap warsztatu",PAGES)
st.sidebar.metric("Odczyty",len(state.records))
st.sidebar.caption("Dane syntetyczne • parametry hipotetyczne • wyniki ML obliczane rzeczywiście")
if st.sidebar.button("Rozpocznij nową sesję"):
    for key in list(state):del state[key]
    st.rerun()
st.title("Electronic Tongue AI Lab")
st.caption("Wirtualne laboratorium analityki środowiskowej · Streamlit / scikit-learn")

def code(*functions,label="Podejrzyj kod Python"):
    with st.expander(label):
        st.code("\n\n".join(inspect.getsource(f) for f in functions),language="python")
def download(df,name):
    if df is not None and not df.empty:
        st.download_button("Pobierz "+name,df.to_csv(index=False).encode("utf-8-sig"),file_name=name,mime="text/csv")
def mark_dirty():
    state.data=None;state.result=None;state.blind=None;state.diagnostic={}
def exp_id(prefix="EXP"):
    return prefix+"-"+uuid.uuid4().hex[:8].upper()
def duration_select(key):
    return st.selectbox("Czas pomiaru",["auto",60,120,300],format_func=lambda v:"Auto: 60–300 s" if v=="auto" else f"{v} s",key=key)
def matrix_select(key):
    return st.radio("Matryca",["lab","river"],format_func=lambda v:"Laboratoryjna" if v=="lab" else "Rzeczna (hipotetyczna)",horizontal=True,key=key)
def line_trace(trace,event=None,focus=None):
    cols=[S.FEATURES[S.IONS.index(focus)]] if focus in S.IONS else S.FEATURES[:6]
    cols=[k for k in cols if k in trace and trace[k].notna().any()]
    f=go.Figure()
    for col in cols:
        i=S.FEATURES.index(col);f.add_trace(go.Scatter(x=trace.time_s,y=trace[col],name=S.IONS[i],mode="lines",line=dict(color=S.COLORS[i],width=2)))
    if event is not None:f.add_vline(x=event,line_dash="dash",line_color="#b99a61",annotation_text="Zmiana konfiguracji")
    f.update_layout(template="plotly_white",height=350,margin=dict(l=20,r=16,t=18,b=15),xaxis_title="Czas [s]",yaxis_title="Potencjał [mV]",legend_title=None)
    return f
def beaker(mask):
    svg=['<svg viewBox="0 0 640 265" width="100%" role="img" aria-label="Matryca elektrod w zlewce"><rect x="20" y="156" width="600" height="90" rx="8" fill="#d9eef2"/><path d="M20 97 V231 Q20 246 35 246 H605 Q620 246 620 231 V97" fill="none" stroke="#90a8ae" stroke-width="2"/><path d="M20 156 H620" stroke="#9bc5ce"/>']
    for i,ion in enumerate(S.IONS+["pH","EC","REF"]):
        on=i>=6 or mask[i];y=70 if on else 0;x=58+i*65;k=S.COLORS[i] if i<6 else "#94a3b8"
        svg.append(f'<g transform="translate({x} {y})"><path d="M0 22 V13 Q0 5 10 5 H20" fill="none" stroke="#76888c" stroke-width="2.7"/><rect x="-16" y="22" width="32" height="123" rx="6" fill="{k}" fill-opacity=".16" stroke="{k}" stroke-width="1.5"/><rect x="-18" y="22" width="36" height="15" rx="4" fill="{k}"/><text x="0" y="80" fill="#28484e" font-weight="650" font-size="12" text-anchor="middle">{ion}</text><rect x="-14" y="129" width="28" height="14" rx="4" fill="{k}"/></g>')
    svg.append("</svg>");st.markdown("".join(svg),unsafe_allow_html=True)

if page=="Laboratorium":
    st.header("Wirtualne laboratorium")
    left,right=st.columns([1,1.65])
    with left:
        st.subheader("Konfiguracja")
        def next_probe():
            missing=[i for i in S.IONS if i not in state.selected_ions]
            if missing:state.selected_ions=state.selected_ions+[missing[0]]
        def all_probes():state.selected_ions=S.IONS.copy()
        def none_probes():state.selected_ions=[]
        a,b,d=st.columns(3)
        a.button("Dodaj ISE",on_click=next_probe)
        b.button("Wszystkie",on_click=all_probes)
        d.button("Wyjmij",on_click=none_probes)
        selected=st.multiselect("Zanurzone elektrody",S.IONS,key="selected_ions")
        mask=np.array([i in selected for i in S.IONS])
        cs=st.columns(2)
        c=np.array([cs[i%2].number_input(f"{n} [mmol/L]",min_value=.001,max_value=20.,value=v,step=.05,key=f"ion{i}") for i,(n,v) in enumerate(zip(S.IONS,[.3,1.4,1.2,.7,.8,2.]))])
        temp=st.slider("Temperatura [°C]",5.,40.,25.,.5)
        ph=st.slider("pH",5.5,9.,7.2,.1)
        matrix=matrix_select("matrix_lab")
        noise=st.slider("Szum [mV, SD]",0.,3.,.3,.1)
        interference=st.toggle("Interferencje jonowe",value=True)
        coupling=st.toggle("Hipotetyczne sprzężenie elektroniczne",value=True)
        duration=duration_select("duration_lab")
        speed=st.select_slider("Prędkość symulacji",options=[1,5,20,50],value=20,format_func=lambda v:f"{v}×")
        st.caption("Włożenie kolejnej elektrody samo w sobie nie powinno zmieniać potencjałów pozostałych; symulowany efekt przełączania pochodzi z opcjonalnego sprzężenia elektronicznego.")
    with right:
        st.subheader("Stanowisko pomiarowe")
        beaker(mask)
        m1,m2,m3=st.columns(3);m1.metric("Temperatura",f"{temp:.1f} °C");m2.metric("pH",f"{ph:.1f}");m3.metric("EC (proxy)",f"{S.conductivity(c,temp):.0f} µS/cm")
        old=np.array([i in state.mask_previous for i in S.IONS])
        if not np.array_equal(old,mask):
            state.last_trace,state.last_delta=S.insertion(c,temp,ph,matrix,old,mask,noise,duration,interference,coupling,rng)
            state.mask_previous=list(selected);state.last_manual=None
        eq=S.equilibrium(c,temp,matrix,mask,interference,coupling)
        mc=st.columns(3)
        for i,col in enumerate((mc*2)[:6]):
            col.metric(S.IONS[i],f"{eq[i]:.2f} mV" if mask[i] else "—",f"{eq[i]-S.potential(c,temp,False)[i]:+.2f} mV vs idealna" if mask[i] else None,delta_color="off")
        if state.last_delta is not None:
            st.subheader("Zmiana po dołączeniu kanału")
            st.dataframe(state.last_delta.round(3),hide_index=True)
        focus=st.selectbox("Kanał na wykresie",["Wszystkie"]+S.IONS,key="trace_focus")
        if st.button("Uruchom i zapisz pomiar",type="primary",disabled=not mask.any()):
            m=S.simulate(c,temp,ph,matrix,mask,noise,duration,interference,coupling,rng)
            chart=st.empty();bar=st.progress(0)
            stride=max(1,int(speed/3))
            for end in range(stride,len(m.trace),stride):
                chart.plotly_chart(line_trace(m.trace.iloc[:end+1],focus=focus),key=f"anim{end}")
                bar.progress(min(1.,end/m.elapsed));time.sleep(stride/speed)
            chart.empty();bar.empty()
            state.last_trace=m.trace;state.last_delta=None;state.last_manual=m
            ex=exp_id("MAN");state.records.append(S.record(ex,ex,matrix,c,m));mark_dirty()
            st.success("Zapisano pomiar.")
        if state.last_trace is not None:
            st.plotly_chart(line_trace(state.last_trace,10 if state.last_delta is not None else None,focus),key="current_trace")
            download(state.last_trace,"przebieg_potencjalow.csv")
        if state.last_manual:
            m=state.last_manual;st.info(f"Czas: {m.elapsed} s • stabilizacja: {'TAK' if m.stable else 'NIE'}")
            st.dataframe(pd.DataFrame({"Jon":S.IONS,"T90 z modelu [s]":m.t90,"Średnia końcowa [mV]":m.x[:6]}).round(2),hide_index=True)
        code(S.potential,S.insertion,S.simulate,S.is_stable)

elif page=="Pomiar wstępny":
    st.header("Wstępna analiza potencjometryczna")
    a,b=st.columns([1,1.5])
    with a:
        i=S.IONS.index(st.selectbox("Elektroda",S.IONS))
        noise=st.slider("Szum [mV]",0.,3.,.3,.1)
        dur=duration_select("pre_duration")
        def calibrate_many(ids):
            for j in ids:
                cal=S.calibrate(j,noise,dur,rng);state.calibrations[j]=cal
                ex=exp_id("CAL")
                for k,v in cal["points"].iterrows():
                    c=np.zeros(6);c[j]=v.concentration_mmol_L
                    x=np.full(9,np.nan);x[j]=v.E_mV;x[8]=25
                    m=S.Measurement(x,pd.DataFrame(),bool(v.stable),int(v.time_s),np.full(6,np.nan))
                    state.records.append(S.record(ex+str(k),ex,"cal",c,m))
            mark_dirty()
        if st.button("Kalibruj wybraną",type="primary"):calibrate_many([i])
        if st.button("Kalibruj wszystkie"):calibrate_many(range(6))
        st.table(pd.DataFrame([{"Jon":S.IONS[j],"Nachylenie [mV/dek.]":v["slope"],"R²":v["r2"]} for j,v in state.calibrations.items()]).round(4))
        sample_name=st.radio("Próbka",["Woda laboratoryjna","Próbka rzeczna"])
        c=S.WATER if sample_name=="Woda laboratoryjna" else S.RIVER
        kind="lab" if sample_name=="Woda laboratoryjna" else "river";temp=25 if kind=="lab" else 18
        def preliminary(ids):
            for j in ids:
                mask=np.arange(6)==j
                m=S.simulate(c,temp,7.2,kind,mask,noise,dur,True,False,rng)
                y=S.estimate(j,m.x[j],temp,state.calibrations[j]);state.prelim[(sample_name,j)]=(m,y)
                ex=exp_id("PRE");state.records.append(S.record(ex,ex,"pre",c,m))
            mark_dirty()
        if st.button("Zmierz wybraną",disabled=i not in state.calibrations):preliminary([i])
        if st.button("Zmierz wszystkie",disabled=len(state.calibrations)!=6):preliminary(range(6))
    with b:
        cal=state.calibrations.get(i)
        if cal:
            pts=cal["points"].copy();pts["log_c"]=np.log10(pts.concentration_mmol_L/1000)
            fig=px.scatter(pts,x="log_c",y="E_mV",labels={"log_c":"log₁₀(c / mol/L)","E_mV":"Potencjał [mV]"})
            fig.add_scatter(x=pts.log_c,y=cal["intercept"]+cal["slope"]*pts.log_c,mode="lines",name="Dopasowanie")
            st.plotly_chart(fig,key="calibration_graph")
            st.dataframe(pts.round(4),hide_index=True)
        else:st.info("Wykonaj kalibrację na sześciu poziomach stężenia.")
        reveal=st.checkbox("Ujawnij skład referencyjny")
        rows=[]
        for j in range(6):
            if (sample_name,j) in state.prelim:
                m,y=state.prelim[(sample_name,j)]
                row={"Jon":S.IONS[j],"E [mV]":m.x[j],"ISE [mmol/L]":y,"ISE [mg/L jonu]":y*S.MOLAR_MASS[j],"stabilny":m.stable,"Czas [s]":m.elapsed}
                if reveal:row.update({"Referencja [mmol/L]":c[j],"Błąd [%]":100*(y-c[j])/c[j]})
                rows.append(row)
        if rows:st.dataframe(pd.DataFrame(rows).round(3),hide_index=True)
        if (sample_name,i) in state.prelim:st.plotly_chart(line_trace(state.prelim[(sample_name,i)][0].trace),key="pre_trace")
        code(S.calibrate,S.estimate)

elif page=="Kampania":
    st.header("Kampania eksperymentalna")
    a,b,c=st.columns(3)
    n=a.slider("Próbki niezależne",20,400,100,10);reps=b.slider("Powtórzenia",1,5,3);noise=c.slider("Szum [mV]",0.,3.,.3,.1)
    matrix=matrix_select("campaign_matrix");dur=duration_select("campaign_duration")
    interference=st.toggle("Interferencje jonowe",value=True)
    coupling=st.toggle("Hipotetyczne sprzężenie elektroniczne",value=True)
    if st.button("Uruchom kampanię",type="primary"):
        with st.spinner("Generowanie pomiarów..."):
            state.records.extend(S.campaign(n,reps,matrix,exp_id(),noise,dur,interference,coupling,rng));mark_dirty()
        st.success(f"Wygenerowano {n} próbek i {n*reps} odczytów.")
    if state.records:
        raw=pd.DataFrame(state.records)
        st.dataframe(raw.groupby(["experiment","matrix"]).agg(próbki=("sample_id","nunique"),odczyty=("sample_id","size"),stabilne=("stable","sum"),średni_czas_s=("duration_s","mean")).reset_index(),hide_index=True)
        download(raw,"raw_measurements.csv")
    code(S.composition,S.campaign,S.record)

elif page=="Integracja danych":
    st.header("Integracja danych")
    st.caption("Kalibracje i pomiary wstępne są zachowane w surowym rejestrze, ale nie są częścią treningu. Powtórzenia są agregowane po sample_id.")
    if st.button("Scal i agreguj",type="primary",disabled=not state.records):
        state.data=S.integrate(state.records);state.result=None;state.blind=None;state.diagnostic={}
    if state.data is not None and not state.data.empty:
        df=state.data
        a,b,c=st.columns(3);a.metric("Próbki",len(df));b.metric("Kompletne",int(df[S.FEATURES].notna().all(axis=1).sum()));c.metric("Niestabilne",int((~df.stable).sum()))
        st.dataframe(df.round(4),hide_index=True);download(df,"electronic_tongue_dataset.csv")
    else:st.info("Najpierw wykonaj kampanię.")
    code(S.integrate)

elif page=="Analiza EDA":
    st.header("Exploratory Data Analysis")
    if state.data is None or state.data.empty:st.info("Zintegruj dane w poprzednim module.")
    else:
        df=state.data;nums=df.select_dtypes(include=np.number).columns.tolist()
        tab1,tab2,tab3=st.tabs(["Statystyka opisowa","Wizualizacje","Jakość danych i czas"])
        with tab1:
            desc=df[nums].describe().T;desc["median"]=df[nums].median();desc["IQR"]=desc["75%"]-desc["25%"];desc["CV [%]"]=100*desc["std"]/desc["mean"].abs().replace(0,np.nan);desc["skośność"]=df[nums].skew();desc["kurtoza nadmiarowa"]=df[nums].kurt();desc["braki"]=df[nums].isna().sum()
            st.dataframe(desc.round(4));download(desc.reset_index(),"descriptive_statistics.csv")
        with tab2:
            a,b,c=st.columns(3)
            x=a.selectbox("X",nums);y=b.selectbox("Y",nums,index=min(9,len(nums)-1));plot=c.selectbox("Wykres",["Histogram","Boxplot","Violin","Scatter","Liniowy","Macierz korelacji","Pairplot"])
            if plot=="Histogram":fig=px.histogram(df,x=x,marginal="box",color="matrix")
            elif plot=="Boxplot":fig=px.box(df,x="matrix",y=x,points="outliers")
            elif plot=="Violin":fig=px.violin(df,x="matrix",y=x,box=True,points="outliers")
            elif plot=="Scatter":fig=px.scatter(df,x=x,y=y,color="matrix",hover_name="sample_id")
            elif plot=="Liniowy":fig=px.line(df,x="sample_id",y=x,color="matrix",markers=True)
            elif plot=="Macierz korelacji":
                method=st.radio("Metoda",["pearson","spearman"],horizontal=True)
                selected=st.multiselect("Zmienne",nums,default=[v for v in S.FEATURES+S.TARGETS if v in nums])
                fig=px.imshow(df[selected].corr(method=method),zmin=-1,zmax=1,color_continuous_scale="RdBu",text_auto=".2f") if selected else go.Figure()
            else:
                selected=st.multiselect("Zmienne",nums,default=nums[:3],max_selections=6)
                fig=px.scatter_matrix(df,dimensions=selected,color="matrix") if selected else go.Figure()
            st.plotly_chart(fig,key="eda_chart")
        with tab3:
            st.dataframe(pd.DataFrame({"braki":df.isna().sum(),"udział [%]":100*df.isna().mean()}))
            st.metric("Duplikaty Sample ID",int(df.sample_id.duplicated().sum()))
            st.plotly_chart(px.histogram(df,x="duration_s",color="matrix",nbins=25),key="duration_hist")
            st.caption("T90 wyliczono ze stałej czasowej modelu dynamicznego; nie jest to doświadczalnie zwalidowany pomiar T90.")
            st.dataframe(df[[f"t90_{k}_s" for k in S.KEYS]].describe().T.round(2))
        with st.expander("Podejrzyj kod Python – EDA"):
            st.code('desc = df.describe().T\ndesc["median"] = df.median(numeric_only=True)\ncorrelation = df[features].corr(method="spearman")\nfig = px.scatter(df, x="E_NH4_mV", y="c_NH4_mmol_L")',language="python")

elif page=="Modele AI":
    st.header("AI Model Builder")
    df=state.data
    if df is None or df.empty:st.info("Przeprowadź kampanię i integrację danych.")
    else:
        features=st.multiselect("Zmienne wejściowe (X)",S.FEATURES,default=S.FEATURES,key="model_features")
        targets=st.multiselect("Zmienne wyjściowe (Y)",S.TARGETS,default=[S.TARGETS[0]],key="model_targets")
        algorithm=st.selectbox("Algorytm",["Linear regression","Ridge","PLS","KNN","Decision tree","Random forest","Gradient boosting","SVR","MLP"])
        a,b,c=st.columns(3);train_fraction=a.slider("Udział treningu [%]",50,90,80,5)/100
        transform=b.toggle("Logarytmiczne stężenie Y",value=True)
        p={}
        if algorithm=="Ridge":p["alpha"]=c.slider("Regularyzacja α",0.0,20.,.1,.1)
        elif algorithm=="PLS":p["components"]=c.slider("Komponenty PLS",1,len(features),min(2,len(features))) if len(features)>1 else 1
        elif algorithm=="KNN":p["neighbors"]=c.slider("Liczba sąsiadów",1,30,5);p["weights"]=st.radio("Wagi",["uniform","distance"],horizontal=True)
        elif algorithm in ["Decision tree","Random forest"]:
            p["depth"]=c.slider("Maks. głębokość",1,20,5);p["leaf"]=a.slider("Min. próbki w liściu",1,12,3)
            if algorithm=="Random forest":p["trees"]=b.slider("Liczba drzew",10,250,100,10);p["max_features"]=st.slider("Udział cech na podział",.1,1.,.7,.1)
        elif algorithm=="Gradient boosting":
            p["depth"]=c.slider("Maks. głębokość",1,8,3);p["trees"]=a.slider("Liczba drzew",10,250,100,10);p["lr"]=b.slider("Learning rate",.01,.3,.05,.01)
        elif algorithm=="SVR":p["C"]=c.slider("C",.1,50.,10.,.1);p["epsilon"]=a.slider("ε",.001,1.,.1,.001);p["kernel"]=st.selectbox("Kernel",["rbf","linear","poly"])
        elif algorithm=="MLP":
            p["layers"]=a.slider("Warstwy ukryte",1,3,2);p["units"]=b.slider("Neurony w warstwie",4,64,16,4);p["epochs"]=c.slider("Maks. epoki",25,600,200,25)
            p["lr"]=a.slider("Learning rate",.001,.03,.005,.001);p["alpha"]=b.slider("Regularyzacja L2",0.,.05,.001,.001);p["batch"]=c.slider("Batch size",8,64,16,8)
            p["activation"]=st.radio("Funkcja aktywacji",["tanh","relu","logistic"],horizontal=True)
        if st.button("Wytrenuj model",type="primary",disabled=not features or not targets):
            try:
                with st.spinner("Uczenie i walidacja..."):
                    result=M.fit_model(df,features,targets,algorithm,p,train_fraction,transform)
                    state.result=result;state.blind=None;state.diagnostic={}
                    state.history.append({"algorytm":algorithm,"cechy":len(features),"cele":", ".join(targets),"R2 val":result.metrics.val_R2.mean(),"MAE val":result.metrics.val_MAE.mean(),"RMSE val":result.metrics.val_RMSE.mean(),"hiperparametry":str(p)})
                st.success("Uczenie zakończone.")
            except ValueError as e:st.error(str(e))
        with st.expander("Podejrzyj kod Python – konfiguracja i uczenie"):
            st.code(inspect.getsource(M.make_estimator)+"\n\n"+inspect.getsource(M.fit_model),language="python")
            st.json({"algorithm":algorithm,"features":features,"targets":targets,"parameters":p,"train_fraction":train_fraction,"logY":transform})
        result=state.result
        if result is not None:
            st.subheader(f"Wyniki ostatniego modelu: {result.algorithm}")
            a,b=st.columns(2);a.metric("Trening",len(result.X_train));b.metric("Walidacja",len(result.X_val))
            st.dataframe(result.metrics.round(4));target=st.selectbox("Analit do wizualizacji",result.targets,key="performance_target")
            j=result.targets.index(target);y=result.y_val[target].to_numpy();pred=result.pred_val[:,j]
            c1,c2=st.columns(2)
            with c1:
                fig=px.scatter(x=y,y=pred,labels={"x":"Referencja [mmol/L]","y":"Predykcja [mmol/L]"})
                lo=min(y.min(),pred.min());hi=max(y.max(),pred.max());fig.add_shape(type="line",x0=lo,y0=lo,x1=hi,y1=hi,line=dict(dash="dash",color="#b99a61"))
                st.plotly_chart(fig,key="parity")
            with c2:
                fig=px.scatter(x=pred,y=y-pred,labels={"x":"Predykcja [mmol/L]","y":"Reszta [mmol/L]"});fig.add_hline(y=0,line_dash="dash")
                st.plotly_chart(fig,key="residuals")
            if result.importance is not None:
                st.subheader("Feature importance (MDI)" if result.algorithm=="Random forest" else "Permutation importance (SSN)")
                imp=result.importance.sort_values("importance")
                fig=px.bar(imp,x="importance",y="feature",orientation="h",error_x="sd" if "sd" in imp else None,labels={"importance":"Spadek impurity" if result.algorithm=="Random forest" else "Wzrost MAE [mmol/L]","feature":"Cecha"})
                st.plotly_chart(fig,key="importance")
                st.caption("MDI z treningu: podatna na korelacje i charakter podziałów. Permutation na walidacji: 8 powtórzeń, wzrost MAE po permutacji. Ujemna ważność może wystąpić; żadna z metod nie dowodzi przyczynowości.")
            if result.loss:
                st.subheader("Krzywa straty SSN")
                if len(result.loss)>=result.parameters["epochs"]:st.warning("Osiągnięto limit epok. Sieć mogła nie zakończyć optymalizacji — porównaj błąd walidacji po zmianie parametrów.")
                st.plotly_chart(px.line(x=np.arange(1,len(result.loss)+1),y=result.loss,labels={"x":"Epoka","y":"Strata treningowa (skalowane Y)"}),key="mlp_loss")
                st.caption("Krzywa straty treningowej, nie krzywa walidacyjna. Liczba epok jest limitem; algorytm może zakończyć wcześniej.")
            st.subheader("Porównanie eksperymentów")
            st.dataframe(pd.DataFrame(state.history).round(4),hide_index=True)
            download(pd.DataFrame(state.history),"model_history.csv")

elif page=="Eksperymenty ML":
    st.header("Interpretacja i odporność modeli")
    res=state.result
    if res is None:st.info("Najpierw wytrenuj model.")
    else:
        st.caption(f"Aktywny model: {res.algorithm}. Wszystkie eksperymenty wykorzystują ten sam podział trening/walidacja.")
        a,b,c=st.columns(3)
        if a.button("Krzywe uczenia"):
            with st.spinner("Uczenie na podzbiorach..."):state.diagnostic["learning"]=M.learning_curve(res)
        if b.button("Ablacja cech",disabled=len(res.features)<2):
            with st.spinner("Ponowne uczenie bez cech..."):state.diagnostic["ablation"]=M.ablation(res)
        if c.button("Test odporności na szum"):
            state.diagnostic["noise"]=M.noise_stress(res)
        if "learning" in state.diagnostic:
            st.subheader("Liczebność zbioru uczącego")
            st.plotly_chart(px.line(state.diagnostic["learning"],x="n_train",y=["MAE train","MAE validation"],markers=True),key="learning")
        if "ablation" in state.diagnostic:
            st.subheader("Usuwanie pojedynczej cechy i ponowny trening")
            st.plotly_chart(px.bar(state.diagnostic["ablation"].sort_values("delta_MAE"),x="delta_MAE",y="removed",orientation="h",labels={"delta_MAE":"Δ MAE [mmol/L]"}),key="ablation")
            st.caption("Wartości ujemne oznaczają poprawę po usunięciu cechy. Nie utożsamiać z permutation importance, która nie trenuje modelu ponownie.")
        if "noise" in state.diagnostic:
            st.subheader("Odporność na szum potencjałów")
            st.plotly_chart(px.line(state.diagnostic["noise"],x="noise_SD_mV",y="MAE_mean",error_y="MAE_SD",markers=True,labels={"noise_SD_mV":"SD szumu [mV]","MAE_mean":"MAE [mmol/L]"}),key="noise")
        code(M.learning_curve,M.ablation,M.noise_stress)

else:
    st.header("Blind River Test")
    res=state.result
    if res is None:st.info("Najpierw wytrenuj model.")
    else:
        noise=st.slider("Szum próbki [mV]",0.,5.,.3,.1)
        drift=st.slider("Dryft elektroniczny [mV]",-10.,10.,0.,.5)
        if st.button("Pobierz nową próbkę rzeczną",type="primary"):
            c=S.composition("river",rng);t=rng.uniform(12,23)
            m=S.simulate(c,t,7.2,"river",noise=noise,duration="auto",coupling=True,rng=rng)
            x=m.x.copy();x[:6]+=drift
            X=pd.DataFrame([dict(zip(S.FEATURES,x))])[res.features]
            pred=M.predict_matrix(res.estimator,X)[0]
            idx=[S.TARGETS.index(k) for k in res.targets]
            base=[S.estimate(j,x[j],t,state.calibrations.get(j)) for j in idx]
            state.blind={"c":c[idx],"indices":idx,"prediction":pred,"baseline":np.array(base),"x":x}
        blind=state.blind
        if blind is not None:
            st.dataframe(pd.DataFrame({"Czujnik":S.FEATURES,"Odpowiedź":blind["x"]}).round(3),hide_index=True)
            reveal=st.checkbox("Ujawnij rzeczywiste stężenia")
            frame=pd.DataFrame({"Jon":[S.IONS[i] for i in blind["indices"]],"Klasyczne ISE [mmol/L]":blind["baseline"],"ISE+ML [mmol/L]":blind["prediction"]})
            if reveal:frame["Referencja [mmol/L]"]=blind["c"]
            st.dataframe(frame.round(4),hide_index=True)
            if reveal:
                a,b=st.columns(2);a.metric("MAE klasyczne",f"{np.mean(abs(blind['c']-blind['baseline'])):.3f} mmol/L");b.metric("MAE model",f"{np.mean(abs(blind['c']-blind['prediction'])):.3f} mmol/L")
            st.caption("Próbka nie wchodzi do treningu. To niezależna weryfikacja na danych syntetycznych, nie dowód skuteczności w rzeczywistej wodzie.")
        code(M.predict_matrix,S.estimate)
st.divider()
st.caption("Model edukacyjny, niezwalidowany chemicznie. Aktywności przybliżono stężeniami. Współczynniki selektywności, sprzężenie i efekt matrycy są hipotetyczne. Dane sesji eksportuj do CSV przed zamknięciem.")
