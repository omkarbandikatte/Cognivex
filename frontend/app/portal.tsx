"use client";

import Link from "next/link";
import {useSearchParams} from "next/navigation";
import {account,type User} from "./account-client";
import Team from "./team";
import {useEffect,useState} from "react";
import Reports from "./reports";
import Workspace from "./workspace";


export default function Home({section}:{section:number}){
  const [user,setUser]=useState<User>();
  const [error,setError]=useState("");
  useEffect(()=>{
    let current=true;
    function check(){
      account<User>("me").then(u=>{
        if(current) {setUser(u);setError("")}
      }).catch(e=>{if(current) setError(e.message)});
    }
    check();
    const timer=setInterval(check,60000);
    window.addEventListener("focus",check);
    return ()=>{current=false;clearInterval(timer);window.removeEventListener("focus",check)};
  },[]);
  if(!user) return <main className="access">{error?<div role="alert">{error} <button onClick={()=>location.reload()}>Retry</button></div>:"Opening workspace..."}</main>;
  return <Portal section={section} key={user.id+user.role} user={user}/>;
}

function Portal({user,section}:{user:User;section:number}){
  const params=useSearchParams();
  const view=user.role==="viewer" || (section===3 && user.role!=="admin") ? 2 : section;
  const routes=["/overview","/monthly-report","/workspace","/organization"];
  const [error,setError]=useState("");
  async function logout(){
    try{await account("logout");window.location.replace("/login")}
    catch(err){setError((err as Error).message)}
  }
  return <>
    <header><div className="wrap">
      <div className="brand"><svg width="32" height="32" viewBox="0 0 32 32" fill="var(--blue)">
        <path d="M16 0 31 8 16 16 1 8Z M1 12l15 8 15-8v6l-15 8-15-8Z"/>
        <path d="M1 21l15 8 15-8-15 11Z"/>
      </svg>Cognivex</div>
      <nav>{["Overview","Monthly report","Workspace","Organization"].map((name,i)=>
        (i===2 || (i<2 && user.role!=="viewer") || (i===3 && user.role==="admin")) &&
        <Link key={name} aria-current={view===i?"page":undefined} href={routes[i]}>{name}</Link>)}</nav>
      <div className="source"><span title={user.email}>{user.role}</span><button onClick={logout}>Sign out</button></div>
    </div></header>
    <main className="wrap">
      {error && <p role="alert">{error}</p>}
      {view===2?<Workspace key={params.get("task")} initial={params.get("task")} role={user.role}/>:
        view===3?<Team user={user}/>:<Reports user={user} monthly={view===1} month={params.get("month")}/>}
    </main>
  </>
}
