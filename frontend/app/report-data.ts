import type {Month} from "./data";

export type Day={day:string;revenue:number;orders:number;units:number};
export type Detail={days:Day[];products:{name:string;sku:string;units:number;revenue:number}[]};

export function shift(month:string,count:number){
  const d=new Date(month+"-01T00:00Z");
  d.setUTCMonth(d.getUTCMonth()+count);
  return d.toISOString().slice(0,7);
}

export function calendar(months:Month[]){
  const index=new Map(months.map(row=>[row.month,row]));
  const result:Month[]=[];
  const end=months.at(-1)?.month;
  if(end)for(let month=months[0].month;month<=end;month=shift(month,1)){
    result.push(index.get(month)??{month,revenue:0,orders:0});
    if(month===end)break;
  }
  return result;
}

export function daily(month:string,days:Day[]){
  const count=new Date(shift(month,1)+"-01T00:00Z");
  count.setUTCDate(0);
  const today=new Date().toISOString().slice(0,10);
  const byDate=new Map(days.map(row=>[row.day,row]));
  return Array.from({length:count.getUTCDate()},(_,i)=>{
    const day=month+"-"+String(i+1).padStart(2,"0");
    return byDate.get(day)??{day,revenue:0,units:0,orders:0};
  }).filter(r=>r.day<=today || byDate.has(r.day));
}

export function csv(rows:(Month|Day)[],monthly:boolean){
  const lines=rows.map(row=>[
    "month" in row?row.month:row.day,row.revenue.toFixed(2),row.orders,
    row.orders?(row.revenue/row.orders).toFixed(2):"",...("units" in row?[row.units]:[])
  ].join(","));
  return [(monthly?"Date":"Month")+",Revenue,Orders,Average order value"+(monthly?",Units":""),...lines].join("\r\n");
}
