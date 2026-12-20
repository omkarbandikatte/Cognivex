import {NextRequest} from "next/server";
import {allowed,backend,credentials,responseHeaders} from "../session";

export async function POST(request:NextRequest){
  if(!allowed(request)) return new Response(null,{status:403});
  const headers=credentials(request);
  if(!headers.has("Authorization")) return new Response(null,{status:401});
  const get=(path:string)=>fetch(backend+"/v1/"+path,{
    headers,cache:"no-store",redirect:"error",signal:AbortSignal.timeout(20000)
  });
  const query=request.nextUrl.searchParams;
  try{
    const month=query.get("month");
    if(month){
      const response=await get("reporting/monthly?month="+encodeURIComponent(month));
      return new Response(response.body,{status:response.status,headers:responseHeaders(response)});
    }
    const trend=await get("insights/revenue-trend");
    if(!trend.ok)return new Response(null,{status:trend.status,headers:responseHeaders(trend)});
    const {months}=await trend.json();
    const overview=!query.has("history");
    const [counts,segments]=await Promise.all([
      overview || !months.length ? get("reporting/overview").then(r=>r.ok?r.json():undefined).catch(()=>undefined):undefined,
      overview && months.length ? get("insights/segments").then(async r=>r.ok?(await r.json()).segments:[]).catch(()=>[]):[]
    ]);
    return Response.json({months,counts,segments},{headers:{"Cache-Control":"no-store"}});
  }catch{
    return new Response(null,{status:502});
  }
}
