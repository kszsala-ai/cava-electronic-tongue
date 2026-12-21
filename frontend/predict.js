/* Inference from JSON parameters learned in Python. No fitting happens here. */
((root)=>{
  "use strict";
  const sum=a=>a.reduce((s,v)=>s+v,0);
  const mean=a=>sum(a)/a.length;
  const dot=(a,b)=>a.reduce((s,v,i)=>s+v*b[i],0);
  function tree(t,x){
    let i=0;
    while(t.left[i]!==-1)i=Math.fround(x[t.feature[i]])<=t.threshold[i]?t.left[i]:t.right[i];
    return t.value[i];
  }
  function xgbTree(t,x){
    while(t.leaf===undefined){
      const j=Number(t.split.replace(/^f/,""));
      const target=Math.fround(x[j])<Math.fround(t.split_condition)?t.yes:t.no;
      t=t.children.find(c=>c.nodeid===target);
    }
    return t.leaf;
  }
  function evaluate(m,x){
    switch(m.type){
      case "linear":return dot(m.coef,x)+m.intercept;
      case "knn":{
        const nearest=m.X.map((v,i)=>[sum(v.map((a,j)=>(a-x[j])**2)),i]).sort((a,b)=>a[0]-b[0]).slice(0,m.k);
        return mean(nearest.map(([,i])=>m.y[i]));
      }
      case "tree":return tree(m.tree,x);
      case "forest":return mean(m.trees.map(t=>tree(t,x)));
      case "xgb":return m.offset+sum(m.trees.map(t=>xgbTree(t,x)));
      case "mlp":{
        let a=x;
        for(let l=0;l<m.coefs.length;l++){
          const w=m.coefs[l],b=m.bias[l];
          a=b.map((v,j)=>v+sum(a.map((q,i)=>q*w[i][j])));
          if(l<m.coefs.length-1)a=a.map(v=>m.activation==="relu"?Math.max(0,v):Math.tanh(v));
        }
        return a[0];
      }
      default:throw Error("Nieznany zapis modelu");
    }
  }
  function hydrate(spec){
    if(!spec||!Array.isArray(spec.estimators))throw Error("Niepoprawna odpowiedź serwera.");
    const predict=x=>{
      const z=spec.ids.map((i,j)=>(x[i]-spec.scaler.mean[j])/spec.scaler.scale[j]);
      return spec.estimators.map(m=>{
        const y=evaluate(m,z),c=spec.options.logY?Math.exp(Math.max(-20,Math.min(6,y))):y;
        return Math.max(0,Math.min(100,c));
      });
    };
    return {...spec,predict};
  }
  root.CAVA_PREDICT={hydrate,evaluate};
})(typeof window==="undefined"?globalThis:window);
