import {useEffect,useState} from "react";

function Speech({blob}:{blob:Blob}){
  const [url,setUrl]=useState("");
  useEffect(()=>{
    const object=URL.createObjectURL(blob);
    queueMicrotask(()=>setUrl(object));
    return ()=>URL.revokeObjectURL(object);
  },[blob]);
  return url && <><audio controls src={url}/><a href={url} download="speech.wav">Download WAV</a></>;
}

export function label(name:string){
  const title=name.replaceAll("_"," ");
  return title.charAt(0).toUpperCase()+title.slice(1).replace(/\bid\b/g,"ID");
}

function cell(value:unknown){
  return value==null?"—":typeof value==="object"?JSON.stringify(value):String(value);
}

function Rows({rows}:{rows:Record<string,unknown>[]}){
  const [page,setPage]=useState(0);
  const columns=Array.from(new Set(rows.flatMap(row=>Object.keys(row))));
  return <>
    <div className="sheet"><table>
      <thead><tr>{columns.map(c=><th key={c}>{label(c)}</th>)}</tr></thead>
      <tbody>{rows.slice(page*15,page*15+15).map((row,i)=>
        <tr key={i}>{columns.map(c=><td key={c}>{cell(row[c])}</td>)}</tr>)}</tbody>
    </table></div>
    {rows.length>15 && <div className="pager">
      <button disabled={!page} onClick={()=>setPage(page-1)}>Previous</button>
      {page+1} / {Math.ceil(rows.length/15)}
      <button disabled={(page+1)*15>=rows.length} onClick={()=>setPage(page+1)}>Next</button>
    </div>}
  </>;
}

function Value({value,depth=0}:{value:unknown;depth?:number}):React.ReactNode {
  if(Array.isArray(value)){
    if(!value.length) return "No records found.";
    if(value.every(row=>row && typeof row==="object" && !Array.isArray(row))) return <Rows rows={value}/>;
    return <pre>{value.map(cell).join("\n")}</pre>;
  }
  if(value && typeof value==="object"){
    const entries=Object.entries(value);
    if(depth>2 || entries.length>30) return <pre>{JSON.stringify(value,null,2)}</pre>;
    return <dl>{entries.map(([name,v])=><div key={name}><dt>{label(name)}</dt><dd><Value value={v} depth={depth+1}/></dd></div>)}</dl>;
  }
  return <span>{cell(value)}</span>;
}

export function Result({value}:{value:unknown}){
  if(value instanceof Blob) return <Speech blob={value}/>;
  if(typeof value==="string") return <pre>{value}</pre>;
  return <><Value value={value}/><details><summary>View JSON</summary><pre>{JSON.stringify(value,null,2)}</pre></details></>;
}

