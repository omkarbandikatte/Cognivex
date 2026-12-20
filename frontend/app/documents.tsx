import {useEffect,useState} from "react";
import {expire,type Role} from "./account-client";
import {tasks} from "./catalog";
import {execute} from "./client";

export const libraryPath="/v1/rag/library";
export const addPath="/v1/rag/documents";
type Entry={id:number;title:string;created_at:string;min_role:Role};
type Listing={documents:Entry[];has_more:boolean};
const audiences={viewer:"All members",analyst:"Analysts and admins",admin:"Admins only"};

async function request<T>(path:string,fields:Record<string,string>,signal:AbortSignal):Promise<T>{
  const form=new FormData();
  for(const [name,value] of Object.entries(fields))form.set(name,value);
  const task=tasks.find(t=>t.path===path)!;
  const response=await execute(task,form,signal);
  if(response.status===401)expire();
  if(response.status===403)throw Error("Only administrators can add documents.");
  if(response.status===404)throw Error("This document is no longer available.");
  if(response.status===422)throw Error("Check the title and document length, then try again.");
  if(response.status===429)throw Error("Please wait a moment before trying again.");
  if(!response.ok)throw Error("The knowledge base is unavailable. Please try again later.");
  return response.json();
}

function message(error:unknown){
  return error instanceof Error && !(error instanceof TypeError)?error.message:"Check your connection and try again.";
}

function Editor({close}:{close:(saved?:boolean)=>void}){
  const [title,setTitle]=useState("");
  const [content,setContent]=useState("");
  const [error,setError]=useState("");
  const [busy,setBusy]=useState(false);
  async function upload(file:File){
    setError("");
    if(!/\.(txt|md|markdown)$/i.test(file.name))return setError("Choose a Markdown or plain text file, or paste the text below.");
    if(file.size>800003)return setError("Choose a shorter document with up to 200,000 characters.");
    if(content && !window.confirm("Replace the current document text with this file?"))return;
    setBusy(true);
    try{
      const text=new TextDecoder("utf-8",{fatal:true}).decode(await file.arrayBuffer());
      if(!text.trim() || text.includes("\0"))return setError("Choose a file containing readable text.");
      if(text.length>200000)return setError("Split this file into documents of up to 200,000 characters each.");
      setContent(text);
      if(!title.trim())setTitle(file.name.replace(/\.[^.]+$/,"").slice(0,200));
    }catch{setError("Save your file as UTF-8 text and select it again.")}
    finally{setBusy(false)}
  }
  async function save(event:React.FormEvent<HTMLFormElement>){
    event.preventDefault();
    if(busy)return;
    if(!title.trim() || !content.trim())return setError("Enter a title and some document text.");
    const min_role=String(new FormData(event.currentTarget).get("min_role"));
    setError("");
    setBusy(true);
    try{
      await request(addPath,{title:title.trim(),markdown:content,min_role},new AbortController().signal);
      close(true);
    }catch(e){setError(message(e));setBusy(false)}
  }
  return <form className="panel account docEditor" onSubmit={save}>
    <label>Upload a file (optional)
      <input disabled={busy} type="file" accept=".md,.markdown,.txt" onChange={e=>{
        const file=e.target.files?.[0];
        e.target.value="";
        if(file)void upload(file);
      }}/>
      <small>Choose a UTF-8 Markdown or text file, or paste content below. Review the text before saving.</small>
    </label>
    <label>Document title<input required maxLength={200} disabled={busy} value={title} onChange={e=>setTitle(e.target.value)} placeholder="Returns policy"/></label>
    <label>Document text<textarea rows={10} required disabled={busy} maxLength={200000} value={content}
      onChange={e=>setContent(e.target.value)} placeholder="Paste plain text or Markdown here"/>
      <small>{content.length.toLocaleString("en-US")} / 200,000 characters</small>
    </label>
    <label>Who can read this document?
      <select name="min_role" disabled={busy}>{Object.entries(audiences).map(([value,name])=><option key={value} value={value}>{name}</option>)}</select>
    </label>
    {error && <div role="alert" className="inputError">{error}</div>}
    <div className="actions"><button type="button" disabled={busy} onClick={()=>close()}>Cancel</button>
      <button type="submit" disabled={busy}>{busy?"Working…":"Add document"}</button></div>
  </form>
}

function Reader({id,back}:{id:number;back:()=>void}){
  const [doc,setDoc]=useState<Entry & {content:string}>();
  const [error,setError]=useState("");
  useEffect(()=>{
    const controller=new AbortController();
    request<Entry & {content:string}>(libraryPath,{document_id:String(id)},controller.signal)
      .then(setDoc).catch(e=>{if(!controller.signal.aborted)setError(message(e))});
    return ()=>controller.abort();
  },[id]);
  return <article className="panel docReader">
    <button onClick={back}>← All documents</button>
    {doc?<><h2>{doc.title}</h2><small>{audiences[doc.min_role]}</small><pre>{doc.content}</pre></>:<p>{error||"Opening document…"}</p>}
  </article>
}

function ListingPanel({query,offset,move,open}:{query:string;offset:number;move:(n:number)=>void;open:(id:number)=>void}){
  const [list,setList]=useState<Listing>();
  const [error,setError]=useState("");
  useEffect(()=>{
    const controller=new AbortController();
    const timer=setTimeout(()=>{
      request<Listing>(libraryPath,{title:query,offset:String(offset)},controller.signal)
      .then(setList).catch(e=>{if(!controller.signal.aborted)setError(message(e))});
    },query?300:0);
    return ()=>{clearTimeout(timer);controller.abort()};
  },[query,offset]);
  if(!list)return <p role="status">{error||"Loading documents…"}</p>;
  if(!list.documents.length)return <p>{query?"No matching titles. Try a different search.":"No documents are available to you yet."}</p>;
  return <>
    {list.documents.map(doc=><button className="docRow" key={doc.id} onClick={()=>open(doc.id)}>
      <strong>{doc.title}</strong><small>{audiences[doc.min_role]} · {doc.created_at.slice(0,10)}</small><span>→</span>
    </button>)}
    {(offset>0||list.has_more) && <div className="pager">
      <button disabled={!offset} onClick={()=>move(offset-10)}>Previous</button>
      Page {offset/10+1}
      <button disabled={!list.has_more} onClick={()=>move(offset+10)}>Next</button>
    </div>}
  </>;
}

export default function Documents({role,editing,choose}:{role:Role;editing:boolean;choose:(path:string)=>void}){
  const [query,setQuery]=useState("");
  const [offset,setOffset]=useState(0);
  const [id,setId]=useState<number>();
  const [saved,setSaved]=useState(false);
  function close(added=false){
    setSaved(added);
    setId(undefined);
    if(added){setQuery("");setOffset(0)}
    choose(libraryPath);
  }
  return <div className="task library">
    <small>Knowledge base</small>
    <div className="docHead"><h1>{editing?"Add a document":"Documents"}</h1>
      {!editing && role==="admin" && <button className="primary" onClick={()=>choose(addPath)}>+ Add document</button>}
    </div>
    {editing?<Editor close={close}/>:id?<Reader id={id} back={()=>setId(undefined)}/>:
      <section className="panel">
        {saved && <div role="status">Document added. You can now search its contents or ask a question.</div>}
        <input type="search" aria-label="Filter documents by title" placeholder="Filter by title" maxLength={200} value={query} onChange={e=>{setOffset(0);setQuery(e.target.value);setSaved(false)}}/>
        <ListingPanel key={JSON.stringify([offset,query])} query={query} offset={offset} move={setOffset} open={setId}/>
      </section>}
  </div>
}
