import type {Task,Field} from "./catalog";

function parse(field:Field,value:string) {
  if(field.type==="boolean") return value==="true";
  if(field.type==="integer" || field.type==="number") return Number(value);
  if(field.type==="array"){
    const list = value.split(",").map(v=>v.trim());
    if(list.some(v=>!v) || list.length<(field.minItems??0) || list.length>(field.maxItems??Infinity))
      throw Error("Enter 2 to 10 comma-separated values.");
    if(field.items?.type==="number"){
      if(list.some(v=>!Number.isFinite(Number(v)) || Number(v)<0 || Number(v)>1)) throw Error("Enter each probability as a number from 0 to 1.");
      return list.map(Number);
    }
    return list;
  }
  return value;
}

export function execute(task:Task,data:FormData,signal:AbortSignal){
  const params = new URLSearchParams({task:task.path});
  const headers = new Headers();
  headers.set("X-Cognivex","1");
  const body:Record<string,unknown> = {};
  const files = new FormData();
  let payload:BodyInit|undefined;
  for(const field of task.fields){
    const value = data.get(field.name);
    if(!value) continue;
    if(value instanceof File) files.set(field.name,value);
    else if(field.location==="rpc") payload = JSON.stringify(JSON.parse(value));
    else if(field.location==="body") body[field.name] = parse(field,value);
    else params.set(field.name,value);
  }
  if(task.fields.some(f=>f.location==="body")) payload = JSON.stringify(body);
  if(payload) headers.set("Content-Type","application/json");
  if(files.has("file")) payload = files;
  return fetch("/execute?"+params,{method:"POST",headers,body:payload,signal});
}

export async function stream(response:Response,update:(text:string)=>void){
  const reader = response.body!.pipeThrough(new TextDecoderStream()).getReader();
  let pending="",text="";
  while(true){
    const {done,value} = await reader.read();
    if(done) throw Error("The summary stream ended early.");
    pending+=value;
    const events = pending.split(/\r?\n\r?\n/);
    pending=events.pop()!;
    for(const event of events){
      if(event.startsWith("event: done")) return;
      const chunk = JSON.parse(event.split("data: ")[1]);
      if(event.startsWith("event: error")) throw Error("The summary could not be completed. Try again later.");
      text+=chunk;
      update(text);
    }
  }
}
