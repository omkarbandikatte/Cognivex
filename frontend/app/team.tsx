"use client";
import {useEffect,useState} from "react";
import {account,type User,type Role} from "./account-client";

type Member=Pick<User,"email"|"role"|"id">&{active:boolean;revision:number};

function Roles({role="viewer"}:{role?:Role}){
  return <select name="role" aria-label="Role" defaultValue={role}>
    <option value="viewer">Viewer</option><option value="analyst">Analyst</option><option value="admin">Admin</option>
  </select>
}

export default function Team({user}:{user:User}){
  const [members,setMembers]=useState<Member[]>([]);
  const [message,setMessage]=useState("");
  const [code,setCode]=useState("");
  const [busy,setBusy]=useState(false);
  useEffect(()=>{
    let active=true;
    account<Member[]>("members").then(rows=>{if(active)setMembers(rows)}).catch(e=>setMessage(e.message));
    return ()=>{active=false};
  },[]);
  async function submit(e:React.FormEvent<HTMLFormElement>,action:string,member?:Member){
    e.preventDefault();
    if(busy)return;
    const data=Object.fromEntries(new FormData(e.currentTarget));
    setBusy(true);
    setMessage("");
    try{
      if(member){
        await account(action,{role:data.role,active:data.active==="yes",revision:member.revision});
        setMembers(await account<Member[]>("members"));
        setMessage("Access updated. This member must sign in again.");
      }else if(action==="organization"){
        await account(action,{...data,previous:user.organization});
        location.reload();
      }else{
        setCode("");
        const res=await account<{invitation:string}>(action,data);
        setCode(res.invitation);
      }
    }catch(err){setMessage((err as Error).message)}
    finally{setBusy(false)}
  }
  return <section className="team">
    <h1>Organization</h1>
    <p>Signed in as {user.email}</p>
    {message && <p role="status">{message}</p>}
    <div className="settings">
      <form className="panel account" onSubmit={e=>submit(e,"organization")}>
        <h2>Organization details</h2>
        <label>Name<input name="organization" required defaultValue={user.organization} maxLength={200}/></label>
        <button disabled={busy}>Save name</button>
      </form>
      <form className="panel account" onSubmit={e=>submit(e,"invitations")}>
        <h2>Invite a member</h2>
        <label>Email address<input type="email" name="email" required/></label>
        <Roles/>
        {code && <div><p>Share this single-use code privately. It expires in 24 hours.</p><code>{code}</code></div>}
        <button disabled={busy}>Create invitation code</button>
      </form>
    </div>
    <div className="panel"><h2>Members</h2>
      {members.map(m=><form className="member" key={m.id+"-"+m.revision} onSubmit={e=>submit(e,"members/"+m.id,m)}>
        <span>{m.email}</span>
        {m.id===user.id?<small>Admin · You</small>:<>
          <Roles role={m.role}/>
          <select name="active" aria-label="Status" defaultValue={m.active?"yes":"no"}>
            <option value="yes">Active</option><option value="no">Suspended</option>
          </select>
          <button disabled={busy}>Save access</button>
        </>}
      </form>)}
    </div>
  </section>
}
