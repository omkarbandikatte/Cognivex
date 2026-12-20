import {NextRequest} from "next/server";
import {allowed,credentials,responseHeaders} from "../session";
import {operations} from "../catalog";

export async function POST(request:NextRequest) {
  if(!allowed(request)) return new Response(null,{status:403});
  const input = new URL(request.url).searchParams;
  const operation = operations.find(o=>o.path===input.get("task"));
  if(!operation) return new Response(null,{status:404});
  const headers = operation.role==="public"?new Headers():credentials(request);
  if(operation.role!=="public" && !headers.has("Authorization")) return new Response(null,{status:401});
  let path = operation.path;
  const query = new URLSearchParams();
  for(const field of operation.fields){
    const value = input.get(field.name);
    if(field.location==="path"){
      if(!value || /[\\/]/.test(value) || [".",".."].includes(value) ||
        (field.name==="version" && value==="rollback")) {
        return Response.json({detail:"Invalid "+field.name},{status:400});
      }
      path = path.replace("{"+field.name+"}",()=>encodeURIComponent(value));
    }
    if(field.location==="query" && value!==null) query.set(field.name,value);
  }
  const target = new URL(path,process.env.COGNIVEX_API_URL || "http://127.0.0.1:8000");
  target.search = query.toString();
  const type = request.headers.get("content-type");
  if(type) headers.set("Content-Type",type);
  try {
    const upstream = await fetch(target,{
      method:operation.method, headers, cache:"no-store",redirect:"error",
      body:operation.method==="POST" && type ? await request.arrayBuffer() : undefined,
      signal:request.signal
    });
    return new Response(upstream.body,{status:upstream.status,headers:responseHeaders(upstream)});
  } catch {
    return Response.json({detail:"Cannot reach the Cognivex API. Check the backend address and service."},{status:502});
  }
}
