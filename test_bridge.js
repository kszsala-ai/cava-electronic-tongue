/* Protocol-level test using fake DOM elements; not a visual browser test. */
const assert=require("node:assert/strict");
const fs=require("node:fs"),vm=require("node:vm");
const listeners={},messages=[],els={"cava-training-overlay":{hidden:true},"cava-connection":{hidden:false}},shell={hidden:true,inert:false};
const parent={postMessage:m=>messages.push(m),innerHeight:900};
const w={parent,innerHeight:900,screen:{availHeight:900},addEventListener:(k,fn)=>listeners[k]=fn};
const context=vm.createContext({window:w,document:{referrer:"https://example.streamlit.app/",getElementById:k=>els[k],querySelector:()=>shell},
  crypto:{randomUUID:()=>"test-id"},URL,setTimeout,clearTimeout,console});
vm.runInContext(fs.readFileSync("frontend/bridge.js","utf8"),context);
assert.equal(messages[0].type,"streamlit:componentReady");
assert.equal(shell.hidden,true);
const render=(reply)=>listeners.message({source:parent,origin:"https://example.streamlit.app",data:{type:"streamlit:render",args:{reply}}});
(async()=>{
  render(null);
  assert.equal(shell.hidden,false);
  assert.equal(w.CAVA_BACKEND.ready,true);
  const p=w.CAVA_BACKEND.train([{x:[1],c:[1],kind:"lab"}],{algorithm:"ridge"});
  const msg=messages.find(x=>x.type==="streamlit:setComponentValue");
  assert.equal(msg.value.id,"test-id");
  assert.equal(shell.inert,true);
  render({id:"old-id",result:{wrong:true}});
  assert.equal(shell.inert,true);
  render({id:"test-id",result:{name:"ridge"}});
  assert.equal((await p).name,"ridge");
  assert.equal(shell.inert,false);
  console.log("bridge protocol test passed");
})().catch(err=>{console.error(err);process.exit(1)});
