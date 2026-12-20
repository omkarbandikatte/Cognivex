export type Role="viewer"|"analyst"|"admin";
export type User={id:number;email:string;organization:string;role:Role};
export const requestHeaders={"X-Cognivex":"1"};

export function expire(){
  window.location.replace("/login");
}

export async function account<T>(action:string,body?:object):Promise<T>{
  const response=await fetch("/account?action="+encodeURIComponent(action),{
    method:"POST",headers:{...requestHeaders,"Content-Type":"application/json"},body:JSON.stringify(body??{})
  }).catch(()=>{throw Error("Could not connect. Check your connection and try again.")});
  if(response.status===401 && action==="logout") return undefined as T;
  if(response.status===401 && action!=="login") expire();
  if(response.status===204) return undefined as T;
  const data=await response.json().catch(()=>null);
  if(!response.ok){
    const wait=response.headers.get("Retry-After");
    const help:Record<string,string>={
      email:"Enter a valid email address, such as name@example.com.",
      password:action==="register"?"Use a password with 12 to 256 characters.":"Enter your password.",
      organization:"Enter an organization name of up to 200 characters.",
      invitation:"Enter the invitation code you received from your administrator.",
      role:"Choose a role for this member."
    };
    const message=Array.isArray(data?.detail)
      ?data.detail.map((e:{loc:string[]})=>help[e.loc.at(-1)??""] || "Check the form and try again.").join(" ")
      :typeof data?.detail==="string" && response.status<500?data.detail:"The account service is unavailable. Please try again.";
    throw Error(message+(wait?" Retry in "+wait+" seconds.":""));
  }
  return data;
}
