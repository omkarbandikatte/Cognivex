import Link from "next/link";
import {useRouter} from "next/navigation";
import {useState,useEffect} from "react";
import {expire,requestHeaders,type User} from "./account-client";
import {date,format,labels,metrics,type Dashboard,type Month} from "./data";
import {calendar,csv,daily,type Detail,type Day} from "./report-data";
import {Segments,Trend} from "./charts";
import "./reports.css";

function useReport<T>(query:string){
  const [data,setData]=useState<T>();
  const [error,setError]=useState("");
  useEffect(()=>{
    const controller=new AbortController();
    fetch("/dashboard"+query,{method:"POST",headers:requestHeaders,signal:controller.signal})
      .then(async response=>{
        if(response.status===401)return expire();
        if(!response.ok)throw Error(response.status===429?"Please wait a moment before refreshing.":"We couldn’t load this report. Try refreshing the page.");
        const value=await response.json();
        if(!controller.signal.aborted)setData(value);
      }).catch(e=>{if(!controller.signal.aborted)setError(e instanceof TypeError?"Check your connection and try again.":e.message)});
    return ()=>controller.abort();
  },[query]);
  return {data,error};
}

function Loading({error}:{error:string}){
  return <div className="panel reportLoading" role="status">{error||"Loading report…"}
    {error && <button onClick={()=>location.reload()}>Try again</button>}</div>
}

const destinations=[
  ["Customers","/v1/features/customers"],["Products","/v1/insights/recommendations/{customer_id}"],
  ["Tickets","/v1/text/topics"],["Documents","/v1/rag/library"]
];

function Summary({counts}:{counts:Dashboard["counts"]}){
  if(!counts)return null;
  return <section className="panel summary">
    {destinations.map(([name,path])=><Link key={name} href={"/workspace?task="+encodeURIComponent(path)}>
      <span>{name}</span><strong>{format(counts[name.toLowerCase()],1)}</strong><span aria-hidden>↗</span>
    </Link>)}
  </section>
}

function Empty({counts}:{counts:Dashboard["counts"]}){
  const needsSetup=counts && (!counts.customers || !counts.products);
  return <>
    <section className="panel setup">
      <div><small>Completed orders</small><h2>No sales to report yet</h2>
        <p>Revenue, order volume and average order value will appear here after the first import.</p>
        <Link className="primary" href="/workspace?task=/v1/ingestion/orders">Open order import →</Link>
      </div>
      <div>
        <h2>Prepare your first report</h2>
        <p>1. {needsSetup?"Ask your administrator to load customer and product records first.":"Match customer names and product codes to your organization’s records."}</p>
        <p>2. Download the CSV template from the order import screen.</p>
        <p>3. Add one row per item, upload the file and review the import results.</p>
      </div>
    </section>
    <Summary counts={counts}/>
  </>;
}

function Change({value,base}:{value:number;base:number}){
  if(!base)return <>—</>;
  const delta=(value/base-1)*100;
  return <em className={delta<0?"down":delta===0?"flat":""}>{delta>0?"+":""}{delta.toFixed(1)}%</em>
}

function Cards({rows,previous,active,onSelect}:{rows:Month[];previous:Month[];active?:number;onSelect?:(i:number)=>void}){
  const prior=metrics(previous);
  const compare=previous.length===rows.length;
  return <div className="cards">{metrics(rows).map((value,i)=>{
    const content=<><span><b className="symbol">{["$","#","÷"][i]}</b>{labels[i]}</span>
      <b>{i===2&&!rows.some(r=>r.orders)?"—":format(value,i)}</b>
      <small>{compare && prior[i]?<><Change value={value} base={prior[i]}/> vs {previous.length===1?date(previous[0].month):"prior "+previous.length+" months"}</>:"No prior comparison"}</small></>;
    return onSelect?<button className="panel card" key={i} aria-pressed={active===i} onClick={()=>onSelect(i)}>{content}</button>:
      <div className="panel card" key={i}>{content}</div>
  })}</div>
}

function Download({rows,month}:{rows:(Month|Day)[];month?:string}){
  return <a download={"cognivex-"+(month||"overview")+".csv"} href={"data:text/csv;charset=utf-8,"+encodeURIComponent(csv(rows,!!month))}>↓ Export CSV</a>
}

function Overview({months,live}:{months:Month[];live:Dashboard}){
  const [period,setPeriod]=useState(12);
  const [metric,setMetric]=useState(0);
  const rows=months.slice(-period);
  const end=rows[rows.length-1];
  return <>
    <div className="toolbar">
      <p>{date(rows[0].month)} – {date(end.month)} · Completed orders</p>
      <div className="actions"><label>
        <select aria-label="Reporting period" value={period} onChange={e=>setPeriod(Number(e.target.value))}>
          {[3,6,12].map(n=><option key={n} value={n}>Last {n} months</option>)}
        </select>
      </label><Download rows={rows}/></div>
    </div>
    <Cards rows={rows} previous={months.slice(-2*period,-period)} active={metric} onSelect={setMetric}/>
    <div className="charts"><Trend rows={rows} metric={metric}/><Segments segments={live.segments}/></div>
    <div className="sectionTitle"><h2>Workspace</h2><small>All time</small></div>
    <Summary counts={live.counts}/>
    <section className="panel records">
      <div><h2>Monthly performance</h2><Link href="/monthly-report">Monthly report →</Link></div>
      <table><thead><tr><th>Month</th><th>Revenue</th><th>Monthly change</th><th>Orders</th><th>Avg. order value</th></tr></thead>
        <tbody>{rows.slice().reverse().map((row,i)=><tr key={row.month}>
          <td><Link href={"/monthly-report?month="+row.month}>{date(row.month)}</Link></td>
          <td>{format(row.revenue,0)}</td><td><Change value={row.revenue} base={months[months.length-i-2]?.revenue}/></td>
          <td>{format(row.orders,1)}</td><td>{row.orders?format(row.revenue/row.orders,2):"—"}</td>
        </tr>)}</tbody>
      </table>
    </section>
  </>
}

function DailyChart({rows}:{rows:Day[]}){
  const [day,setDay]=useState<Day>();
  const max=Math.max(...rows.map(r=>r.revenue),1);
  const best=rows.reduce((a,b)=>a.revenue>b.revenue?a:b);
  const selected=day??best;
  return <section className="panel trend">
    <h2>Daily revenue</h2>
    <p aria-live="polite">{day?"":"Best day · "}{selected.day} · {format(selected.revenue,0)} · {selected.orders} orders</p>
    <div className="bars" onMouseLeave={()=>setDay(undefined)}>
      {rows.map((row,i)=><button key={row.day} aria-label={row.day+" "+format(row.revenue,0)} aria-pressed={selected===row}
        onClick={()=>setDay(row)} onFocus={()=>setDay(row)} onBlur={()=>setDay(undefined)} onMouseEnter={()=>setDay(row)}>
        <span style={{height:row.revenue?Math.max(1,100*row.revenue/max)+"%":"0%"}}/>
        {i%5===0 && <small>{i+1}</small>}
      </button>)}
    </div>
  </section>
}

function Monthly({current,prior}:{current:Month;prior?:Month}){
  const {data,error}=useReport<Detail>("?month="+current.month);
  if(!data)return <Loading error={error}/>;
  const rows=daily(current.month,data.days);
  const units=rows.reduce((sum,r)=>sum+r.units,0);
  const partial=current.month===new Date().toISOString().slice(0,7);
  return <>
    <div className="toolbar">
      <p>{partial?"Month to date":"Completed orders"} · {format(units,1)} units sold · {data.days.length} days with sales</p>
      <div className="actions"><button className="print" onClick={()=>window.print()}>Print / PDF</button><Download rows={rows} month={current.month}/></div>
    </div>
    <Cards rows={[current]} previous={prior?[prior]:[]}/>
    {partial && <p className="notice">This month is still in progress. Comparisons use the full previous month.</p>}
    {!data.days.length?<section className="panel">No completed orders for {date(current.month)}.</section>:<>
      <div className="charts">
        <DailyChart rows={rows}/>
        <section className="panel products"><h2>Top products</h2><p>Ranked by revenue</p>
          {data.products.map((product,i)=><div key={i}>
            <div><strong>{product.name}</strong><small>{product.sku} · {product.units} units</small></div>
            <b>{format(product.revenue,0)}</b>
          </div>)}
        </section>
      </div>
      <section className="panel records">
        <div><h2>Daily breakdown</h2><small>Days with sales</small></div>
        <table><thead><tr><th>Date</th><th>Orders</th><th>Units</th><th>Revenue</th><th>Avg. order value</th></tr></thead>
          <tbody>{data.days.map(row=><tr key={row.day}><td>{row.day}</td><td>{row.orders}</td><td>{row.units}</td><td>{format(row.revenue,0)}</td><td>{format(row.revenue/row.orders,2)}</td></tr>)}</tbody>
          <tfoot><tr><td>Total</td><td>{current.orders}</td><td>{units}</td><td>{format(current.revenue,0)}</td><td>{format(current.revenue/current.orders,2)}</td></tr></tfoot>
        </table>
      </section>
    </>}
  </>
}

export default function Reports({user,monthly,month}:{user:User;monthly:boolean;month:string|null}){
  const router=useRouter();
  const {data,error}=useReport<Dashboard>(monthly?"?history=1":"");
  const months=calendar(data?.months??[]);
  const index=month?months.findIndex(r=>r.month===month):-1;
  const selected=index<0?months.length-1:index;
  const current=months[selected];
  return <div className="reports">
    <div className="heading">
      <div><small>{user.organization}</small><h1>{monthly?"Monthly report":"Business overview"}</h1></div>
      {monthly && current?<label><select aria-label="Report month" value={current.month} onChange={e=>router.push("/monthly-report?month="+e.target.value)}>
        {months.slice().reverse().map(r=><option key={r.month} value={r.month}>{date(r.month)}</option>)}
      </select></label>:null}
      {!monthly && <Link className="importLink" href="/workspace?task=/v1/ingestion/orders">+ Import orders</Link>}
    </div>
    {!data?<Loading error={error}/>:!current?<Empty counts={data.counts}/>:monthly?
      <Monthly key={current.month} current={current} prior={months[selected-1]}/>:
      <Overview months={months} live={data}/>}
  </div>
}
