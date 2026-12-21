(function(global){
'use strict';
const ions=['NH₄⁺','K⁺','Ca²⁺','Mg²⁺','NO₃⁻','Cl⁻'],names=['Amonowa','Potasowa','Wapniowa','Magnezowa','Azotanowa','Chlorkowa'],colors=['#73a18a','#47836c','#7996bd','#4d78a3','#c1a06b','#9e8053'];
const z=[1,1,2,2,-1,-1],pair=[1,0,3,2,5,4],K=[.20,.08,.10,.35,.07,.005],E0=[205,190,115,130,-180,-195],molar=[18.039,39.098,40.078,24.305,62.005,35.45];
const features=['E NH₄⁺ [mV]','E K⁺ [mV]','E Ca²⁺ [mV]','E Mg²⁺ [mV]','E NO₃⁻ [mV]','E Cl⁻ [mV]','pH','EC [µS/cm]','T [°C]','Czas stabilizacji [s]'];
const rng=seed=>()=>{seed=(Math.imul(seed,1664525)+1013904223)>>>0;return seed/4294967296};
const clamp=(v,a,b)=>Math.max(a,Math.min(b,v)), mean=a=>a.length?a.reduce((s,x)=>s+x,0)/a.length:NaN;
const quant=(a,p)=>{if(!a.length)return NaN;let b=a.slice().sort((x,y)=>x-y),i=(b.length-1)*p;return b[Math.floor(i)]+(b[Math.ceil(i)]-b[Math.floor(i)])*(i%1)};
const sd=a=>{let m=mean(a);return a.length>1?Math.sqrt(a.reduce((s,x)=>s+(x-m)**2,0)/(a.length-1)):0};
const normal=r=>Math.sqrt(-2*Math.log(Math.max(1e-10,r())))*Math.cos(2*Math.PI*r());
const slope=(i,t)=>59.159*(t+273.15)/298.15/z[i];
const ec=(a,t)=>{const pos=a[0]+a[1]+2*a[2]+2*a[3],neg=a[4]+a[5],na=Math.max(0,neg-pos)+.1,so=Math.max(0,pos-neg)/2+.05;return (a.reduce((s,v,i)=>s+v*[73.5,73.5,119,106,71.5,76.3][i],0)+50.1*na+160*so)*(1+.02*(t-25))};
const potential=(a,t,i,interference=true)=>E0[i]+slope(i,t)*Math.log10(Math.max(1e-9,(a[i]+(interference?K[i]*a[pair[i]]:0))/1000));
const offset=(kind,i)=>kind==='river'?[1.1,-.8,1.5,-1.2,.7,-.5][i]:0;
const tau=(a,i,kind)=>clamp((8+i*2+10/Math.sqrt(Math.max(.02,a[i])))*(kind==='river'?1.5:1),8,115);
const coupling=(i,mask)=>{let b=0;for(let j=0;j<6;j++)if(j!==i&&mask[j])b+=(i+j)%2?-.68:.82;return b};
const equilibrium=(a,t,i,kind,interference,mask,art)=>potential(a,t,i,interference)+offset(kind,i)+(art?coupling(i,mask):0);
function trace(a,t,kind,mask,ns,duration,r,interference=true,art=false){
 const end=ions.map((_,i)=>mask[i]?equilibrium(a,t,i,kind,interference,mask,art):null);
 return Array.from({length:duration+1},(_,j)=>end.map((v,i)=>v===null?null:v+(i%2?34:-32)*Math.exp(-j/tau(a,i,kind))+normal(r)*ns));
}
function stable(points,mask){
 if(points.length<21||!mask.slice(0,6).some(Boolean))return false;
 return mask.slice(0,6).every((on,i)=>{if(!on)return true;let a=points.slice(-20).map(p=>p[i]).filter(Number.isFinite);return a.length===20&&Math.abs(mean(a.slice(0,10))-mean(a.slice(10)))<=.5&&sd(a)<=1.2});
}
// Observed first qualifying 20-s window, checked every 5 s; not total acquisition time.
function firstStable(points,mask){
 for(let t=20;t<points.length;t+=5)if(stable(points.slice(0,t+1),mask))return t;
 return null;
}
function finishTrace(points,mode,mask){if(mode==='auto'){for(let i=60;i<points.length;i+=5)if(stable(points.slice(0,i+1),mask))return points.slice(0,i+1)}return points}
function measure(a,t,p,kind,mask,ns,duration,r,interference=true,art=false) {
 let points=finishTrace(trace(a,t,kind,mask,ns,duration==='auto'?300:+duration,r,interference,art),duration,mask);
 let x=ions.map((_,i)=>mask[i]?mean(points.slice(-20).map(v=>v[i])):null);
 return {x:x.concat([mask[6]?p+normal(r)*.015:null,mask[7]?ec(a,t)*(1+.01*normal(r)):null,mask[8]?t+normal(r)*.04:null,firstStable(points,mask)]),points,stable:stable(points,mask),duration:points.length-1};
}
function calibration(i,ns,r,duration='auto'){
 const levels=[.02,.05,.15,.5,1.5,5],mask=Array(9).fill(false);mask[i]=true;mask[8]=true;
 const points=levels.map(c=>{let a=Array(6).fill(0);a[i]=c;let m=measure(a,25,7,'lab',mask,ns,duration,r,false,false);return {c,e:m.x[i],stable:m.stable,duration:m.duration,tStable:m.x[9]}});
 const x=points.map(p=>Math.log10(p.c/1000)),y=points.map(p=>p.e),mx=mean(x),my=mean(y),m=x.reduce((s,v,j)=>s+(v-mx)*(y[j]-my),0)/x.reduce((s,v)=>s+(v-mx)**2,0),b=my-m*mx;
 const r2=1-y.reduce((s,v,j)=>s+(v-(b+m*x[j]))**2,0)/y.reduce((s,v)=>s+(v-my)**2,0);
 return {i,points,m,b,r2};
}
function estimate(cali,e,t){return 1000*10**clamp((e-cali.b)/(cali.m*(t+273.15)/298.15),-10,1)}
function composition(kind,r){const ranges=kind==='river'?[[.025,.65],[.15,2],[.5,3],[.2,2],[.12,2],[.5,5]]:[[.025,4],[.05,5],[.05,4],[.05,4],[.05,5],[.1,6]];return ranges.map(([a,b])=>Math.exp(Math.log(a)+r()*Math.log(b/a)))}
// Composition is specified once per independent sample; repeated readings share it.
function campaignSample(series, protocol, interferent, r){
 let a=protocol.c.slice(), t=protocol.temp, ph=protocol.ph, kind=protocol.kind;
 if(series==='water'){
  kind='lab';a=a.map(v=>clamp(v*Math.exp((2*r()-1)*Math.log(4)),.001,20));
  t=clamp(t+(2*r()-1)*2,5,40);ph=clamp(ph+(2*r()-1)*.4,5.5,9);
 }else if(series==='river'){
  kind='river';a=composition('river',r);t=12+r()*11;ph=6.7+r()*1.5;
 }else if(series==='interferent'){
  a[interferent]=clamp(a[interferent]*Math.exp((2*r()-1)*Math.log(4)),.001,20);
 }
 return {a,t,ph,kind};
}
function electrodeCombinations(sizes){return Array.from({length:63},(_,i)=>i+1).map(bits=>Array.from({length:6},(_,i)=>Boolean(bits&(1<<i)))).filter(m=>sizes.includes(m.filter(Boolean).length)).sort((a,b)=>a.filter(Boolean).length-b.filter(Boolean).length);}
function interferenceDesign(protocol,settings,r){
 const {target,selected,ofat,joint,levels,jointN}=settings;
 const ids=selected.map((on,i)=>on&&i!==target?i:-1).filter(i=>i>=0);
 if(!ids.length||(!ofat&&!(joint&&ids.length>=2)))return [];
 const q=(a,subseries,varied)=>({a,t:protocol.temp,ph:protocol.ph,kind:protocol.kind,subseries,varied,target});
 const base=protocol.c.slice(), out=[q(base.slice(),'baseline',[])];
 if(ofat)for(let i of ids){
  const lo=Math.max(.001,base[i]/4),hi=Math.min(20,base[i]*4);
  // Create distinct levels around reference without repeating the baseline.
  let candidates=Array.from({length:levels+2},(_,j)=>Math.exp(Math.log(lo)+(Math.log(hi)-Math.log(lo))*j/(levels+1))).filter(v=>Math.abs(v/base[i]-1)>1e-8);
  let picked=Array.from({length:levels},(_,j)=>candidates[Math.round(j*(candidates.length-1)/Math.max(1,levels-1))]);
  for(let v of picked){let a=base.slice();a[i]=v;out.push(q(a,'ofat',[i]));}
 }
 if(joint&&ids.length>=2)for(let j=0;j<jointN;j++){
  const a=base.slice();for(let i of ids){const lo=Math.max(.001,base[i]/4),hi=Math.min(20,base[i]*4);a[i]=Math.exp(Math.log(lo)+r()*Math.log(hi/lo));}
  out.push(q(a,'joint',ids.slice()));
 }
 return out;
}
// Quality control and integration; raw records never mutated.
function integrateData(raw,options){
 const report={raw:raw.length,excludedSeries:0,unstable:0,smallGroups:0,missing:0,flagged:0,removedOutliers:0,remaining:0,initialSamples:0};
 let eligible=raw.filter(v=>!['cal','pre'].includes(v.kind)&&v.series!=='repeatability'&&(options.includeConfigurations||v.series!=='configuration')&&(options.includeInterference||v.series!=='interferent'));
 report.excludedSeries=raw.length-eligible.length;report.initialSamples=new Set(eligible.map(v=>v.id)).size;
 if(options.stableOnly){let n=eligible.length;eligible=eligible.filter(v=>v.stable);report.unstable=n-eligible.length;}
 const map=new Map();eligible.forEach(v=>{if(!map.has(v.id))map.set(v.id,[]);map.get(v.id).push(v)});
 const agg=(a,mode)=>{const vals=a.filter(Number.isFinite);return vals.length?(mode==='median'?quant(vals,.5):mode==='max'?Math.max(...vals):mean(vals)):null};
 const data=[];
 for(const g of map.values()){
  if(g.length<options.minRep){report.smallGroups++;continue;}
  const v=g[0],ts=g.map(r=>r.x[9]).filter(Number.isFinite);
  data.push({id:v.id,kind:v.kind,series:v.series||v.kind,subseries:v.subseries||'',varied:v.interferent||'',target:v.testTarget||'',seed:v.seed,source:v.source||'',exp:v.exp,mask:v.protocol?.mask.map(Number).join('')||'',block:v.block||'',planId:v.planId||'',c:v.c.slice(),x:features.map((_,i)=>agg(g.map(r=>r.x[i]),i===9?options.timeAgg:options.agg)),n:g.length,stable:g.every(v=>v.stable),nStable:g.filter(v=>v.stable).length,durationMean:agg(g.map(v=>v.duration),'mean'),tMin:ts.length?Math.min(...ts):null,tMax:ts.length?Math.max(...ts):null,tSD:ts.length>1?sd(ts):null,nTimed:ts.length,outlier:false,outlierFeatures:[]});
 }
 report.afterAgg=data.length;
 report.missingCounts=features.map((_,i)=>data.filter(v=>!Number.isFinite(v.x[i])).length);
 const required=options.required.map((on,i)=>on?i:-1).filter(i=>i>=0);
 let rows=data;
 if(options.missingMode==='drop'&&required.length){rows=rows.filter(v=>required.every(i=>Number.isFinite(v.x[i])));report.missing=data.length-rows.length;}
 if(options.outlierMethod!=='none'&&required.length){
  // Separate matrices to avoid treating another water type as an outlier. Only X, never labels.
  for(const kind of new Set(rows.map(v=>v.kind+'|'+v.mask))){
   const group=rows.filter(v=>v.kind+'|'+v.mask===kind);
   for(let i of required){let vals=group.map(v=>v.x[i]).filter(Number.isFinite);if(vals.length<8)continue;
    let lo,hi;if(options.outlierMethod==='iqr'){let q1=quant(vals,.25),q3=quant(vals,.75),d=q3-q1;if(d<=1e-10)continue;lo=q1-1.5*d;hi=q3+1.5*d;}
    else{let m=mean(vals),s=sd(vals);if(s<=1e-10)continue;lo=m-3*s;hi=m+3*s;}
    for(const v of group)if(Number.isFinite(v.x[i])&&(v.x[i]<lo||v.x[i]>hi)){v.outlier=true;v.outlierFeatures.push(features[i]);}
   }
  }
  report.flagged=rows.filter(v=>v.outlier).length;report.flaggedRows=rows.filter(v=>v.outlier).map(v=>({id:v.id,features:v.outlierFeatures}));
  if(options.outlierAction==='remove'){rows=rows.filter(v=>!v.outlier);report.removedOutliers=report.flagged;}
 }else report.flaggedRows=[];
 report.remaining=rows.length;
 return {rows,report};
}
function campaignSeed(seed,batch){return (seed+Math.imul(batch,2654435761))>>>0}
function corr(a,b){const p=a.map((x,i)=>[x,b[i]]).filter(v=>v.every(Number.isFinite));if(p.length<3)return NaN;let x=p.map(v=>v[0]),y=p.map(v=>v[1]),mx=mean(x),my=mean(y),d=Math.sqrt(x.reduce((s,v)=>s+(v-mx)**2,0)*y.reduce((s,v)=>s+(v-my)**2,0));return d?x.reduce((s,v,i)=>s+(v-mx)*(y[i]-my),0)/d:NaN}
function solve(A,b){let M=A.map((row,i)=>[...row,b[i]]),n=b.length;for(let i=0;i<n;i++){let p=i;for(let j=i+1;j<n;j++)if(Math.abs(M[j][i])>Math.abs(M[p][i]))p=j;[M[i],M[p]]=[M[p],M[i]];let d=M[i][i];if(Math.abs(d)<1e-12)d=1e-12;for(let j=i;j<=n;j++)M[i][j]/=d;for(let q=0;q<n;q++)if(q!==i){let f=M[q][i];for(let j=i;j<=n;j++)M[q][j]-=f*M[i][j]}}return M.map(r=>r[n])}
function ridge(X,y,reg){const n=X[0].length+1,A=Array.from({length:n},()=>Array(n).fill(0)),B=Array(n).fill(0);X.forEach((v,i)=>{let a=[1,...v];for(let j=0;j<n;j++){B[j]+=a[j]*y[i];for(let k=0;k<n;k++)A[j][k]+=a[j]*a[k]}});for(let j=1;j<n;j++)A[j][j]+=reg+1e-7;let w=solve(A,B);return x=>w[0]+x.reduce((s,v,i)=>s+v*w[i+1],0)}
function knn(X,y,n){return x=>mean(X.map((v,i)=>[v.reduce((s,a,j)=>s+(a-x[j])**2,0),y[i]]).sort((a,b)=>a[0]-b[0]).slice(0,n).map(p=>p[1]))}
function tree(X,y,ids,maxDepth,r,rf){
 const gain=Array(X[0].length).fill(0);
 function build(ids,d){let values=ids.map(i=>y[i]),avg=mean(values),parent=values.reduce((s,v)=>s+(v-avg)**2,0);if(d>=maxDepth||ids.length<8||parent<1e-12)return {avg};
 let fs=X[0].map((_,i)=>i);
 if(rf)fs=fs.map(v=>[r(),v]).sort((a,b)=>a[0]-b[0]).slice(0,Math.max(1,Math.ceil(Math.sqrt(fs.length)))).map(v=>v[1]);
 let best=null,loss=Infinity;
 for(let f of fs){let sorted=ids.slice().sort((a,b)=>X[a][f]-X[b][f]),sum=values.reduce((s,v)=>s+v,0),sq=values.reduce((s,v)=>s+v*v,0),a=0,aa=0;
 for(let j=0;j<sorted.length-1;j++){let v=y[sorted[j]];a+=v;aa+=v*v;let l=j+1,rr=sorted.length-l;if(l<3||rr<3||X[sorted[j]][f]===X[sorted[j+1]][f])continue;let err=aa-a*a/l+sq-aa-(sum-a)**2/rr;if(err<loss){loss=err;best={f,t:(X[sorted[j]][f]+X[sorted[j+1]][f])/2}}}}
 if(!best||parent-loss<1e-12)return {avg};let left=ids.filter(i=>X[i][best.f]<=best.t),right=ids.filter(i=>X[i][best.f]>best.t);if(!left.length||!right.length)return {avg};gain[best.f]+=Math.max(0,parent-loss);return {...best,left:build(left,d+1),right:build(right,d+1)}}
 const root=build(ids,0),f=x=>{let n=root;while(n.left)n=x[n.f]<=n.t?n.left:n.right;return n.avg};let total=gain.reduce((s,v)=>s+v,0)||1;f.importance=gain.map(v=>v/total);return f;
}
function mlp(X,y,opts,seed){
 const random=rng(seed),ym=mean(y),ys=sd(y)||1,yn=y.map(v=>(v-ym)/ys),dims=[X[0].length,...(opts.unitsByLayer?opts.unitsByLayer.slice(0,opts.layers):Array(opts.layers||1).fill(opts.units||16)),1];
 const act=opts.activation==='relu'?v=>Math.max(0,v):Math.tanh, deriv=opts.activation==='relu'?v=>v>0?1:0:v=>1-Math.tanh(v)**2;
 let W=[],B=[],MW=[],VW=[],MB=[],VB=[];
 for(let l=0;l<dims.length-1;l++){let n=dims[l+1],m=dims[l],scale=Math.sqrt(2/(n+m));W.push(Array.from({length:n},()=>Array.from({length:m},()=>normal(random)*scale)));B.push(Array(n).fill(0));MW.push(W[l].map(row=>row.map(()=>0)));VW.push(W[l].map(row=>row.map(()=>0)));MB.push(B[l].map(()=>0));VB.push(B[l].map(()=>0))}
 const forward=x=>{let a=[x],zz=[];for(let l=0;l<W.length;l++){let z=W[l].map((row,j)=>row.reduce((s,w,k)=>s+w*a[l][k],B[l][j]));zz.push(z);a.push(l===W.length-1?z:z.map(act))}return {a,zz,out:a.at(-1)[0]}};
 const loss=[],lr=opts.lr||.005,alpha=opts.alpha??.001,epochs=opts.epochs||150,bs=16;let step=0;
 for(let ep=0;ep<epochs;ep++){const ids=X.map((_,i)=>[random(),i]).sort((a,b)=>a[0]-b[0]).map(v=>v[1]);
 for(let start=0;start<ids.length;start+=bs){let batch=ids.slice(start,start+bs),gW=W.map(rows=>rows.map(row=>row.map(()=>0))),gB=B.map(row=>row.map(()=>0));step++;
 for(let i of batch){let {a,zz,out}=forward(X[i]),d=[2*(out-yn[i])];for(let l=W.length-1;l>=0;l--){for(let j=0;j<d.length;j++){gB[l][j]+=d[j];for(let k=0;k<a[l].length;k++)gW[l][j][k]+=d[j]*a[l][k]}if(l>0)d=a[l].map((_,k)=>d.reduce((s,v,j)=>s+v*W[l][j][k],0)*deriv(zz[l-1][k]))}}
 const b1=1-.9**step,b2=1-.999**step,delta=(g,m,v)=>{m=.9*m+.1*g;v=.999*v+.001*g*g;return [m,v,lr*(m/b1)/(Math.sqrt(v/b2)+1e-8)]};
 for(let l=0;l<W.length;l++)for(let j=0;j<W[l].length;j++){let d=delta(gB[l][j]/batch.length,MB[l][j],VB[l][j]);MB[l][j]=d[0];VB[l][j]=d[1];B[l][j]-=d[2];for(let k=0;k<W[l][j].length;k++){let d=delta(gW[l][j][k]/batch.length+alpha*W[l][j][k],MW[l][j][k],VW[l][j][k]);MW[l][j][k]=d[0];VW[l][j][k]=d[1];W[l][j][k]-=d[2]}}
 }
 loss.push(mean(X.map((v,i)=>(forward(v).out-yn[i])**2)));
 }
 const f=x=>forward(x).out*ys+ym;f.loss=loss;return f;
}
// Educational exact-split implementation of regularized Newton tree boosting,
// squared-error loss (Hessian = 1). Follows Chen & Guestrin (2016).
function xgboost(X,y,o,seed){
 const random=rng(seed),eta=o.boostEta??.1,lambda=o.boostLambda??1,gamma=o.boostGamma??0,depth=o.boostDepth??3,min=o.boostMin??3,rounds=o.boostTrees??50;
 const base=mean(y),p=y.map(()=>base),models=[],loss=[],gain=Array(X[0].length).fill(0);
 function predictTree(n,x){while(n.left)n=x[n.f]<=n.t?n.left:n.right;return n.w}
 for(let k=0;k<rounds;k++){
  const g=p.map((v,i)=>v-y[i]); // derivative of half squared error
  const rows=X.map((_,i)=>i).map(i=>[random(),i]).sort((a,b)=>a[0]-b[0]).slice(0,Math.max(1,Math.ceil(X.length*(o.boostSub??1)))).map(v=>v[1]);
  const fs=X[0].map((_,i)=>i).map(i=>[random(),i]).sort((a,b)=>a[0]-b[0]).slice(0,Math.max(1,Math.ceil(X[0].length*(o.boostCols??1)))).map(v=>v[1]);
  function build(ids,d){
   const H=ids.length,G=ids.reduce((s,i)=>s+g[i],0),w=-G/(H+lambda);
   if(d>=depth||H<2*min)return {w};
   let best=null,bestGain=0;
   for(const f of fs){const sorted=ids.slice().sort((i,j)=>X[i][f]-X[j][f]);let GL=0;
    for(let j=0;j<sorted.length-1;j++){GL+=g[sorted[j]];const HL=j+1,HR=H-HL,GR=G-GL;
     if(HL<min||HR<min||X[sorted[j]][f]===X[sorted[j+1]][f])continue;
     const v=.5*(GL*GL/(HL+lambda)+GR*GR/(HR+lambda)-G*G/(H+lambda))-gamma;
     if(v>bestGain+1e-12){bestGain=v;best={f,t:(X[sorted[j]][f]+X[sorted[j+1]][f])/2}}
    }
   }
   if(!best)return {w};
   gain[best.f]+=bestGain;
   return {...best,w,left:build(ids.filter(i=>X[i][best.f]<=best.t),d+1),right:build(ids.filter(i=>X[i][best.f]>best.t),d+1)}
  }
  const root=build(rows,0);models.push(root);
  for(let i=0;i<X.length;i++)p[i]+=eta*predictTree(root,X[i]);
  loss.push(mean(y.map((v,i)=>(p[i]-v)**2)));
 }
 const f=x=>base+eta*models.reduce((s,m)=>s+predictTree(m,x),0),total=gain.reduce((s,v)=>s+v,0)||1;
 f.importance=gain.map(v=>v/total);f.loss=loss;return f;
}
function fit(X,y,opts,seed){if(opts.algorithm==='linear'||opts.algorithm==='ridge')return ridge(X,y,opts.algorithm==='linear'?0:opts.lambda);if(opts.algorithm==='xgb')return xgboost(X,y,opts,seed);if(opts.algorithm==='knn')return knn(X,y,opts.neighbors);if(opts.algorithm==='mlp')return mlp(X,y,opts,seed);const r=rng(seed);if(opts.algorithm==='tree')return tree(X,y,X.map((_,i)=>i),opts.depth,r,false);
 let fs=Array.from({length:opts.trees},()=>tree(X,y,X.map(()=>Math.floor(r()*X.length)),opts.depth,r,true));let f=x=>mean(fs.map(g=>g(x)));f.importance=X[0].map((_,j)=>mean(fs.map(g=>g.importance[j])));return f;}
function scores(a,p){let m=mean(a),errors=a.map((v,i)=>v-p[i]),sse=errors.reduce((s,v)=>s+v*v,0),sst=a.reduce((s,v)=>s+(v-m)**2,0);return {r2:sst?1-sse/sst:NaN,mae:mean(errors.map(Math.abs)),rmse:Math.sqrt(sse/a.length)}}
function fitModel(data,opts){
 opts=JSON.parse(JSON.stringify(opts)); // Freeze configuration for archived predictors.
 const ids=opts.chosen.map((v,i)=>v?i:-1).filter(i=>i>=0);let rows=data.filter(r=>ids.length&&ids.every(i=>Number.isFinite(r.x[i])));
 if(rows.length<20)throw Error('Potrzeba co najmniej 20 próbek o kompletnych wybranych cechach.');
 const random=rng(2026),groups=new Map();
 for(const r of rows){const k=r.kind+'|'+r.c.map(v=>v.toPrecision(14)).join('|');if(!groups.has(k))groups.set(k,[]);groups.get(k).push(r);}
 if(groups.size<20)throw Error('Potrzeba co najmniej 20 różnych składów próbek (tej samej matrycy i składu nie rozdzielamy między trening i walidację).');
 const gs=[...groups.values()].map(g=>[random(),g]).sort((a,b)=>a[0]-b[0]).map(v=>v[1]);
 const n=clamp(Math.round(gs.length*opts.ratio/100),12,gs.length-5),tr=gs.slice(0,n).flat(),te=gs.slice(n).flat();
 const targets=opts.target==='all'?[0,1,2,3,4,5]:[+opts.target];
 if(targets.some(i=>Math.max(...tr.map(r=>r.c[i]))-Math.min(...tr.map(r=>r.c[i]))<1e-10))throw Error('Co najmniej jeden jon docelowy ma stałe stężenie w treningu. Włącz mieszaniny o zmiennym składzie lub wybierz inny jon.');
 const means=ids.map(i=>mean(tr.map(r=>r.x[i]))),stds=ids.map(i=>sd(tr.map(r=>r.x[i]))||1),transform=x=>ids.map((i,j)=>(x[i]-means[j])/stds[j]),X=tr.map(r=>transform(r.x)),outs=opts.target==='all'?[0,1,2,3,4,5]:[+opts.target],algorithms=outs.map(i=>fit(X,tr.map(r=>opts.logY?Math.log(Math.max(1e-8,r.c[i])):r.c[i]),opts,137+i));
 const predict=x=>algorithms.map(f=>Math.max(0,Math.min(100,opts.logY?Math.exp(clamp(f(transform(x)),-20,6)):f(transform(x)))));
 const result=outs.map((ion,j)=>{let y=te.map(r=>r.c[ion]),p=te.map(r=>predict(r.x)[j]);return {ion,y,p,test:scores(y,p),train:scores(tr.map(r=>r.c[ion]),tr.map(r=>predict(r.x)[j]))}});
 let importance=null,loss=null;
 if(opts.algorithm==='forest'||opts.algorithm==='xgb'){
  importance=ids.map((id,k)=>({id,value:mean(algorithms.map(f=>f.importance[k])),sd:null}));
  if(opts.algorithm==='xgb')loss=algorithms[0].loss.map((_,i)=>mean(algorithms.map(f=>f.loss[i])));
 }else if(opts.algorithm==='mlp'){
  const base=mean(result.map(v=>v.test.mae)),pr=rng(713);
  importance=ids.map(id=>{let differences=Array.from({length:8},()=>{let perm=te.map(r=>[pr(),r.x[id]]).sort((a,b)=>a[0]-b[0]).map(v=>v[1]);let errs=te.map((r,j)=>{let x=r.x.slice();x[id]=perm[j];let p=predict(x);return mean(outs.map((i,k)=>Math.abs(r.c[i]-p[k])))});return mean(errs)-base});return {id,value:mean(differences),sd:sd(differences)}});
  loss=algorithms[0].loss.map((_,i)=>mean(algorithms.map(f=>f.loss[i])));
 }
 return {ids,outs,predict,result,ntr:tr.length,nte:te.length,name:opts.algorithm,importance,loss,options:JSON.parse(JSON.stringify(opts))};
}
global.ET={ions,names,colors,z,pair,K,E0,molar,features,rng,normal,clamp,mean,quant,sd,slope,ec,potential,offset,tau,coupling,equilibrium,trace,stable,firstStable,measure,calibration,estimate,composition,campaignSample,interferenceDesign,electrodeCombinations,integrateData,campaignSeed,corr,fitModel,scores};
})(typeof window==='undefined'?globalThis:window);
