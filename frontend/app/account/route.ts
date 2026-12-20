import {NextRequest,NextResponse} from "next/server";
import {allowed,backend,cookieName,credentials,responseHeaders} from "../session";

export async function POST(request:NextRequest){
  if(!allowed(request)) return new Response(null,{status:403});
  const action=request.nextUrl.searchParams.get("action") || "";
  const login=["register","login"].includes(action);
  const read=["me","members"].includes(action);
  const edit=action==="organization" || /^members\/[1-9]\d{0,9}$/.test(action);
  if(!login && !read && !edit && !["logout","invitations"].includes(action))
    return new Response(null,{status:404});
  const headers=login?new Headers():credentials(request);
  headers.set("Content-Type","application/json");
  try{
    const upstream=await fetch(backend+"/v1/auth/"+action,{
      method:read?"GET":edit?"PATCH":"POST",headers,cache:"no-store",redirect:"error",
      body:read?undefined:await request.text(),signal:AbortSignal.timeout(20000)
    });
    const init={status:upstream.status,headers:responseHeaders(upstream)};
    if(login && upstream.ok){
      const {user,access_token,expires_in}=await upstream.json();
      const response=NextResponse.json(user,init);
      const local=/^(localhost|127\.0\.0\.1|\[::1\])(:\d+)?$/.test(request.headers.get("host")??"");
      response.cookies.set(cookieName,access_token,{httpOnly:true,sameSite:"strict",path:"/",
        secure:!local || request.nextUrl.protocol==="https:",maxAge:expires_in});
      return response;
    }
    const response=new NextResponse(upstream.body,init);
    if(action==="logout" && (upstream.ok || upstream.status===401)) response.cookies.delete(cookieName);
    return response;
  }catch{
    return NextResponse.json({detail:"Account service unavailable. Try again."},{status:502});
  }
}
