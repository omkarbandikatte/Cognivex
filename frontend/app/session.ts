import {NextRequest} from "next/server";

export const cookieName="cvx_session";
export const backend=process.env.COGNIVEX_API_URL || "http://127.0.0.1:8000";

export function allowed(request:NextRequest){
  const origin=request.headers.get("origin");
  return request.headers.get("X-Cognivex")==="1" &&
    (!origin || origin===(process.env.COGNIVEX_FRONTEND_ORIGIN || request.nextUrl.protocol+"//"+request.headers.get("host")));
}

export function credentials(request:NextRequest){
  const token=request.cookies.get(cookieName)?.value;
  const headers=new Headers();
  if(token) headers.set("Authorization","Bearer "+token);
  return headers;
}

export function responseHeaders(source:Response){
  const headers=new Headers({"Cache-Control":"no-store","X-Content-Type-Options":"nosniff"});
  for(const name of ["Content-Type","Retry-After","WWW-Authenticate"]){
    const value=source.headers.get(name);
    if(value) headers.set(name,value);
  }
  return headers;
}
