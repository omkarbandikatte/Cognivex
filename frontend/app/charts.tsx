import {useState} from "react";
import {Dashboard, Month, date, format, metrics, labels} from "./data";

export function Trend({rows, metric}: {rows: Month[]; metric: number}) {
  const [hover,setHover] = useState<number|null>(null);
  const values = rows.map(r=>metrics([r])[metric]);
  const step = Math.max(1,10**(Math.floor(Math.log10(Math.max(1,...values)))-1));
  const max = Math.ceil(Math.max(1,...values)/(4*step))*4*step;
  const points = values.map((v,i)=>[values.length===1 ? 500 : i*1000/(values.length-1),200-200*v/max]);
  const line = points.map(([x,y],i)=>{
    if(!i) return "M"+x+" "+y;
    const [px,py] = points[i-1];
    const mid = (x+px)/2;
    return `C${mid} ${py} ${mid} ${y} ${x} ${y}`;
  }).join(" ");
  return <section className="panel trend">
    <h2>{["Revenue","Order volume","Order value"][metric]} trend</h2>
    <p>{date(rows[0].month)} – {date(rows[rows.length-1].month)}</p>
    <div className="plot" onMouseLeave={()=>setHover(null)}>
      {[4,3,2,1,0].map(n=><div className="gridline" key={n}>
        <span>{metric!==1 && "$"}{(max*n/4).toLocaleString("en-US",{notation:"compact",maximumFractionDigits:2})}</span>
      </div>)}
      <svg viewBox="0 0 1000 200" preserveAspectRatio="none" aria-hidden="true">
        <defs><linearGradient id="fill" x2="0" y2="1">
          <stop stopColor="#496aff" stopOpacity=".23"/><stop offset="1" stopColor="#496aff" stopOpacity=".01"/>
        </linearGradient></defs>
        {rows.length>1 && <path d={line+" L1000 200 H0 Z"} fill="url(#fill)"/>}
        <path d={line} stroke="var(--blue)" fill="none" strokeWidth="3" vectorEffect="non-scaling-stroke"/>
      </svg>
      {points.map(([x,y],i)=><button key={rows[i].month} className="point"
        aria-label={date(rows[i].month)+" "+labels[metric]+" "+format(values[i],metric)}
        style={{left:x/10+"%",top:y/2+"%"}} onFocus={()=>setHover(i)} onBlur={()=>setHover(null)}
        onMouseEnter={()=>setHover(i)} onClick={()=>setHover(i)}>
        {hover===i && <strong style={{left:x>800?"-40px":"50%"}}>{format(values[i],metric)}</strong>}
      </button>)}
      <div className="ticks">{rows.map((r,i)=><span key={r.month} style={{left:points[i][0]/10+"%"}}>{date(r.month).slice(0,3)}</span>)}</div>
    </div>
  </section>
}

const colors = ["#405ff3","#8a9ffe","#53c3ad","#ffc477"];
export function Segments({segments}: Pick<Dashboard,"segments">) {
  const total = segments.reduce((sum,s)=>sum+s.customers,0);
  const stops = segments.map((s,i)=>{
    const end = segments.slice(0,i+1).reduce((sum,r)=>sum+r.customers,0)*100/total;
    return colors[i]+" 0 "+(end-.45)+"%, white 0 "+end+"%";
  });
  return <section className="panel segments"><h2>Customer segments</h2>
    <p>All customers with orders</p>
    {total ? <>
      <div className="ring" style={{background:"conic-gradient("+stops.join(",")+")"}}>
        <div><b>{format(total,1)}</b>Customers</div>
      </div>
      {segments.map(({segment,customers},i)=><div className="key" key={segment}>
        <i style={{background:colors[i]}}/>{segment.replace("_"," ")}
        <b>{format(customers,1)}</b><span>{(customers*100/total).toFixed(0)}%</span>
      </div>)}
    </> : <p>Customer groups appear when there are enough customers with orders to compare.</p>}
  </section>
}
