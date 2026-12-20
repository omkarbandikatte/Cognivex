// Run from frontend after npm run build. Never calls a real workspace.
import assert from "node:assert/strict";
import {spawn} from "node:child_process";
import {readFileSync} from "node:fs";
import {createServer} from "node:http";
import {once} from "node:events";
import {setTimeout as sleep} from "node:timers/promises";
import ts from "typescript";

const operations=JSON.parse(readFileSync("app/operations.json","utf8"));
const source=ts.transpileModule(readFileSync("app/client.ts","utf8").replace(/^\uFEFF/,""),{
  compilerOptions:{module:ts.ModuleKind.ESNext,target:ts.ScriptTarget.ES2022}
}).outputText;
const {execute,stream}=await import("data:text/javascript;base64,"+Buffer.from(source).toString("base64"));
let observed;
const backend=createServer(async(req,res)=>{
  let body="";
  for await(const chunk of req) body+=chunk;
  observed={url:new URL(req.url,"http://localhost"),body,method:req.method,key:req.headers.authorization};
  if(req.url==="/v1/auth/login"){
    res.setHeader("Content-Type","application/json");
    res.end(JSON.stringify({user:{role:"admin"},access_token:"test-token",expires_in:3600}));
  }else if(req.url.endsWith("/stream")){
    res.setHeader("Content-Type","text/event-stream");
    res.write('data: "Hello"\n\nda');
    res.end('ta: " world"\n\nevent: done\ndata: ""\n\n');
  }else if(req.url.endsWith("/synthesize")){
    res.setHeader("Content-Type","audio/wav");
    res.end("RIFF");
  }else if(req.url.endsWith("/reward")){
    res.writeHead(204).end();
  }else{
    res.setHeader("Content-Type","application/json");
    res.end("{}");
  }
});
backend.listen(0,"127.0.0.1");
await once(backend,"listening");
const port=Number(process.env.TEST_PORT || 3299);
const base="http://127.0.0.1:"+port;
const server=spawn(process.execPath,["node_modules/next/dist/bin/next","start","-H","127.0.0.1","-p",String(port)],{
  windowsHide:true,stdio:"inherit",
  env:{...process.env,COGNIVEX_API_URL:"http://127.0.0.1:"+backend.address().port}
});
const nativeFetch=globalThis.fetch;
let cookie="";
globalThis.fetch=(url,options={})=>{
  const headers=new Headers(options.headers);
  if(cookie) headers.set("cookie",cookie);
  return nativeFetch(new URL(url,base),{...options,headers});
};
try{
  for(let i=0;i<60;i++){
    if(server.exitCode!==null) throw Error("Next server exited");
    if(await fetch("/").catch(()=>null)) break;
    await sleep(500);
  }
  assert.match(await (await fetch("/")).text(),/Opening workspace/);
  assert.equal((await fetch("/execute?task=/invalid",{method:"POST",headers:{"X-Cognivex":"1"}})).status,404);
  assert.equal((await fetch("/execute?task=/metrics",{method:"POST",headers:{"X-Cognivex":"1"}})).status,401);
  const login=await fetch("/account?action=login",{method:"POST",headers:{"X-Cognivex":"1"},body:"{}"});
  assert.equal(login.status,200);
  assert.equal((await login.json()).access_token,undefined);
  assert.match(login.headers.get("set-cookie"),/HttpOnly/i);
  cookie=login.headers.get("set-cookie").split(";")[0];
  assert.equal((await fetch("/account?action=logout",{method:"POST"})).status,403);
  for(const op of operations){
    const form=new FormData();
    for(const f of op.fields){
      const value=(f.default===""?"handbook":f.default) ?? f.enum?.[0] ?? ({
        boolean:"false",integer:2,number:0.5,array:f.name==="arms"?"a,b":"0.2,0.3",
        object:'{"jsonrpc":"2.0","id":1,"method":"tools/list"}'
      }[f.type] ?? (f.format==="date"?"2025-11-01":"example"));
      form.set(f.name,f.location==="file"?new File(["upload-content"],"sample.csv"):String(value));
    }
    observed=undefined;
    const response=await execute(op,form,new AbortController().signal);
    assert(response.ok,op.path+" "+response.status);
    assert.equal(observed.method,op.method);
    assert.equal(observed.key,op.role==="public"?undefined:"Bearer test-token");
    assert.equal(observed.url.pathname,op.path.replace(/\{(\w+)\}/g,(_,name)=>form.get(name)));
    for(const f of op.fields){
      if(f.location==="query") assert.equal(observed.url.searchParams.get(f.name),form.get(f.name));
      if(f.location==="file") assert.match(observed.body,/upload-content/);
      if(f.location==="rpc") assert.equal(JSON.parse(observed.body).method,"tools/list");
      if(f.location==="body"){
        const value=JSON.parse(observed.body)[f.name];
        if(f.type==="array") assert.equal(typeof value[0],f.items.type);
        else assert.equal(typeof value,f.type==="integer"?"number":f.type);
      }
    }
    if(op.path.endsWith("/stream")){
      let summary;
      await stream(response,v=>{summary=v});
      assert.equal(summary,"Hello world");
    }else if(op.path.endsWith("/synthesize")) assert.equal(await response.text(),"RIFF");
    else if(op.path.endsWith("/reward")) assert.equal(response.status,204);
    else await response.text();
  }
  console.log("Verified "+operations.length+" operations.");
}finally{
  server.kill();
  backend.close();
}
