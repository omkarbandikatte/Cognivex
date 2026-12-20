import Documents,{addPath,libraryPath} from "./documents";
import {useEffect,useRef,useState} from "react";
import {tasks,type Field,type Task} from "./catalog";
import {execute,stream} from "./client";
import {label,Result} from "./results";
import {expire,type Role} from "./account-client";
import {checkOrders,columns,explain,guidance,importResult,ordersPath,template} from "./guidance";
import "./workspace.css";

const hints:Record<string,string>={
  "/health":"Check whether the API process is running.",
  "/ready":"Test the database connection before loading workspace data.",
  "/v1/ingestion/orders":"Save your table as a UTF-8 CSV up to 5 MB. Put the column names in the first row and one order item on each following row.",
  "/v1/agents/runs/{run_id}/approval":"Inspect the pending action first. A different administrator must review the request.",
  "/v1/audio/synthesize":"Use any sequence of the words yes, no, stop, next and repeat.",
  "/v1/insights/forecast":"Requires at least six months of completed orders.",
  "/v1/rl/experiments":"Use lowercase letters, numbers, hyphens or underscores for names.",
  "/v1/rag/documents":"Choose the lowest role that should have access to this document.",
  "/v1/mlops/registry/{name}/rollback":"Restore the previous production model.",
  "/mcp":"Edit the JSON-RPC request or run the example to list available tools."
};

function OrderGuide(){
  return <section className="panel orderGuide">
    <h2>Order CSV format</h2>
    <p>Use all six required columns. Replace the examples with your own order details.</p>
    {columns.map(([name,example,text])=><div key={name}>
      <strong>{name}</strong><span>{example}</span>
      <p>{text}</p>
    </div>)}
    <small>Orders with a previously imported reference are skipped.</small>
  </section>
}

function Control({field:f,task}:{field:Field;task:Task}){
  const help=guidance(task,f);
  const options=f.enum ?? (f.type==="boolean"?["true","false"]:f.name==="stage"?["staging","production","archived"]:null);
  const props={name:f.name,required:f.required,defaultValue:f.default??""};
  const numeric=["number","integer"].includes(f.type);
  const multiline=["text","question","body","markdown","prompt","goal","request"].includes(f.name);
  const placeholder=f.name==="arms"?"control, variant":f.name==="probs"?"0.3, 0.6":"";
  return <label>
    <span>{f.name==="approved"?"Decision":f.name==="probs"?"Probabilities":label(f.name)}{!f.required && f.default===undefined && " (optional)"}</span>
    {options?<select {...props}>
      {f.default===undefined && <option value="">{f.required?"Choose a value":"Use default"}</option>}
      {options.map(o=><option key={o} value={o}>{o==="true"?"Approve":o==="false"?"Reject":o}</option>)}
    </select>: f.location==="file"?<input type="file" required name={f.name} accept={task.path.includes("/audio/")?".wav":".png,.jpg,.jpeg,.bmp"}/>:
    multiline?<textarea {...props} rows={6} minLength={f.minLength} maxLength={f.maxLength}
      defaultValue={f.location==="rpc"?JSON.stringify({jsonrpc:"2.0",id:1,method:"tools/list"},null,2):""}/>:
    <input {...props} type={numeric?"number":f.format==="date"?"date":"text"} min={f.minimum} max={f.maximum}
      step={f.type==="integer"?1:"any"} minLength={f.minLength} maxLength={f.maxLength} placeholder={placeholder}/>}
    {help && <small>{help}</small>}
  </label>
}

function Action({task}:{task:Task}){
  const orders=task.path===ordersPath;
  const [fileState,setFileState]=useState<"empty"|"checking"|"invalid"|"ready">("empty");
  const selection=useRef(0);
  async function choose(file?:File){
    const version=++selection.current;
    setError("");
    setResult(undefined);
    setFileState(file?"checking":"empty");
    if(!file)return;
    const issue=await checkOrders(file);
    if(version!==selection.current)return;
    setError(issue);
    setFileState(issue?"invalid":"ready");
  }
  const [busy,setBusy]=useState(false);
  const [error,setError]=useState("");
  const [result,setResult]=useState<unknown>();
  const controller=useRef<AbortController|null>(null);
  useEffect(()=>()=>controller.current?.abort(),[]);

  async function run(form:HTMLFormElement){
    if(orders && fileState!=="ready")return;
    const data=new FormData(form);
    const confirmAction=task.method==="POST" && (task.role==="admin" || /orders$|tickets$|runs$|experiments$|assign$|reward$|mcp$/.test(task.path));
    const decision=data.get("approved");
    const message=decision ? (decision==="true"?"Approve":"Reject")+" agent run "+data.get("run_id"):task.title;
    if(confirmAction && !window.confirm(message+" in the connected workspace?")) return;
    setBusy(true);
    setError("");
    setResult(undefined);
    controller.current=new AbortController();
    try {
      const res=await execute(task,data,controller.current.signal);
      const type=res.headers.get("content-type")??"";
      if(res.status===401) return expire();
      if(res.status===429){
        const wait=res.headers.get("Retry-After");
        throw Error(wait?"Please wait "+wait+" seconds before trying again.":"Please wait a moment before trying again.");
      }
      if(!res.ok){
        const problem=await res.json().catch(()=>null);
        throw Error(explain(task,res.status,problem?.detail));
      }
      if(type.includes("event-stream")) await stream(res,setResult);
      else if(type.includes("audio/")) setResult(await res.blob());
      else if(res.status===204 || res.status===202) setResult("Request accepted.");
      else {
        const value=type.includes("json")?await res.json():await res.text();
        setResult(task.path.startsWith("/v1/ingestion/")?importResult(value):value);
      }
    }catch(e){
      setError(controller.current.signal.aborted?"Stopped waiting. The backend may still complete this task.":e instanceof SyntaxError?"Check the JSON format, including quotes and commas.":e instanceof TypeError?"Could not connect. Check your connection and try again.":e instanceof Error?e.message:"Request failed.");
    }finally{setBusy(false)}
  }
  return <div className="task">
    <small>{task.group} / {task.role==="public"?"Public access":label(task.role)+" access or higher"}</small>
    <h1>{task.title}</h1>
    <div className="workgrid">
      <form className="panel" onSubmit={e=>{e.preventDefault();if(!busy) void run(e.currentTarget)}}>
        <h2>Inputs</h2>
        <p>{hints[task.path] || (task.fields.length?"Set the parameters for this task.":"This task uses your workspace data and needs no additional inputs.")}</p>
        {orders?<>
          <a download="orders-template.csv" href={"data:text/csv;charset=utf-8,"+encodeURIComponent(template)}>Download CSV template</a>
          <label>Orders CSV<input name="file" type="file" accept=".csv,text/csv" required disabled={busy}
            onChange={e=>void choose(e.target.files?.[0])}/></label>
          <small role="status">{fileState==="checking"?"Checking column names...":fileState==="ready"?"All six required columns are present.":"Use the exact headers shown in the CSV format guide. Notes are optional."}</small>
        </>:task.fields.map(field=><Control task={task} key={field.name} field={field}/>)}
        {error && <div className="inputError" role="alert">{error}</div>}
        <button type="submit" disabled={busy || (orders && fileState!=="ready")}>{busy?"Running...":task.title}</button>
      </form>
      {orders && !busy && result===undefined?<OrderGuide/>:<section className="panel output" aria-live="polite">
        <h2>Results</h2>
        {busy && <p>Waiting for the API… <button onClick={()=>controller.current?.abort()}>Stop waiting</button></p>}

        {result!==undefined?<Result value={result}/>:!busy && !error && <div className="empty">
          <svg width="44" height="44" viewBox="0 0 44 44" stroke="currentColor" fill="none" strokeWidth="2"><rect x="3" y="3" width="38" height="38" rx="9"/><path d="M12 30V20m10 10V12m10 18v-6"/></svg>
          <p>Run this task to see results here.</p>
        </div>}
      </section>}
    </div>
  </div>
}

export default function Workspace({role,initial}:{role:Role;initial:string|null}){
  const levels=["public","viewer","analyst","admin"];
  const available=tasks.filter(t=>levels.includes(t.role) && levels.indexOf(t.role)<=levels.indexOf(role));
  const [task,setTask]=useState(available.find(t=>t.path===initial)??tasks.find(t=>t.path==="/health")!);
  const [search,setSearch]=useState("");
  const [expanded,setExpanded]=useState(task.group);
  const filtered=available.filter(t=>(t.title+" "+t.group+" "+t.path).toLowerCase().includes(search.trim().toLowerCase()));
  return <div className="studio">
    <aside>
      <h2>Workspace</h2>
      <input type="search" value={search} onChange={e=>setSearch(e.target.value)} placeholder={"Search "+available.length+" tasks"} aria-label="Find a task"/>
      <div className="groups">
      {!filtered.length && <p>No matching tasks</p>}
      {Array.from(new Set(filtered.map(t=>t.group))).map(group=>{
        const open=!!search || expanded===group;
        return <div key={group}>
          <button className="group" aria-expanded={open} onClick={()=>{setSearch("");setExpanded(open && !search?"":group)}}>{group}<span>{open?"−":"+"}</span></button>
          {open && filtered.filter(t=>t.group===group).map(t=><button key={t.path} aria-pressed={task===t}
            onClick={()=>{setTask(t);setSearch("");setExpanded(group)}}>{t.title}</button>)}
        </div>
      })}
      </div>
    </aside>
    {[libraryPath,addPath].includes(task.path)?
      <Documents role={role} editing={task.path===addPath} choose={path=>{
        const next=available.find(t=>t.path===path);
        if(next){setTask(next);setSearch("");setExpanded(next.group)}
      }}/> : <Action key={task.path} task={task}/>}
  </div>
}

