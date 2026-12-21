/* Streamlit component protocol. Local interactions never trigger Python reruns.
   Only an explicit training request passes synthetic training data to the server. */
(() => {
  "use strict";
  let pending = null, ready = false;
  const post = (type, payload={}) => window.parent.postMessage(
    {isStreamlitMessage:true,type,...payload}, "*");
  // Use the iframe's viewport for the original sticky sidebar and header.
  const resize = () => {
    let h = window.innerHeight;
    try { if (window.parent !== window) h = window.parent.innerHeight; } catch (_) {
      h = window.screen.availHeight || Math.max(h,700);
    }
    post("streamlit:setFrameHeight", {height:Math.max(300,Math.round(h))});
  };
  const display = (on) => {
    const overlay=document.getElementById("cava-training-overlay");
    overlay.hidden=!on;
    document.querySelector(".shell").inert=on;
  };
  window.CAVA_BACKEND = {
    get ready(){return ready;},
    train(rows,opts){
      if(!ready)return Promise.reject(new Error("Połączenie z serwerem nie jest jeszcze gotowe."));
      if(pending)return Promise.reject(new Error("Trwa już uczenie modelu."));
      const id=crypto.randomUUID ? crypto.randomUUID() : String(Date.now())+"-"+String(Math.random());
      return new Promise((resolve,reject)=>{
        display(true);
        const timer=setTimeout(()=>{
          if(pending?.id!==id)return;
          pending=null;display(false);
          reject(new Error("Przekroczono czas oczekiwania na serwer. Spróbuj prostszego modelu."));
        },180000);
        pending={id,resolve,reject,timer};
        post("streamlit:setComponentValue",{
          value:{id,action:"train",rows:rows.map(r=>({x:r.x,c:r.c,kind:r.kind})),opts},
          dataType:"json"
        });
      });
    }
  };
  window.addEventListener("message",ev=>{
    if(ev.source!==window.parent || ev.data?.type!=="streamlit:render")return;
    if(document.referrer){
      try { if(ev.origin!==new URL(document.referrer).origin)return; } catch (_) {}
    }
    ready=true;
    document.getElementById("cava-connection").hidden=true;
    document.querySelector(".shell").hidden=false;
    resize();
    const response=ev.data.args?.reply;
    if(!pending || response?.id!==pending.id)return;
    const job=pending;pending=null;clearTimeout(job.timer);display(false);
    if(response.error)job.reject(new Error(response.error));
    else job.resolve(response.result);
  });
  window.addEventListener("resize",resize);
  if(window.parent!==window){
    post("streamlit:componentReady",{apiVersion:1});
    resize();
  } else {
    document.getElementById("cava-connection").textContent="Otwórz laboratorium przez aplikację Streamlit.";
  }
})();
