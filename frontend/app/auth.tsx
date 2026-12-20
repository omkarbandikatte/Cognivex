
"use client";
import Link from "next/link";
import {useState} from "react";
import {account} from "./account-client";

export default function Auth({register=false}:{register?:boolean}){
  const [join,setJoin]=useState(false);
  const [error,setError]=useState("");
  const [busy,setBusy]=useState(false);
  const [showPassword,setShowPassword]=useState(false);
  const title=register?"Create account":"Sign in";
  return <main className="access">
    <form className="panel account" onSubmit={async e=>{
      e.preventDefault();
      if(busy) return;
      setBusy(true);
      setError("");
      try{
        await account(register?"register":"login",Object.fromEntries(new FormData(e.currentTarget)));
        window.location.replace("/");
      }catch(err){setError((err as Error).message);setBusy(false)}
    }}>
      <strong className="brand">Cognivex</strong>
      <h1>{title}</h1>
      {register && <div className="switch">{["New organization","Join with code"].map((text,i)=>
        <button type="button" key={text} aria-pressed={join===!!i} onClick={()=>setJoin(!!i)}>{text}</button>)}</div>}
      {register && (join?<label>Invitation code<input name="invitation" required autoComplete="off"/></label>:
        <label>Organization name<input name="organization" required maxLength={200}/></label>)}
      <label>Email address<input name="email" type="email" autoComplete="username" required maxLength={254}/></label>
      <label>Password
        <div className="password-field">
          <input name="password" required type={showPassword?"text":"password"} autoComplete={register?"new-password":"current-password"} minLength={register?12:1} maxLength={256}/>
          <button type="button" className="password-toggle" onClick={()=>setShowPassword(!showPassword)} aria-label={showPassword?"Hide password":"Show password"}>
            {showPassword ? (
              <svg xmlns="http://www.w3.org/2000/svg" width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
                <path d="M2 12s3.6-7 10-7 10 7 10 7-3.6 7-10 7-10-7-10-7Z"/>
                <circle cx="12" cy="12" r="3"/>
              </svg>
            ) : (
              <svg xmlns="http://www.w3.org/2000/svg" width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
                <path d="M9.88 9.88a3 3 0 1 0 4.24 4.24"/>
                <path d="M10.73 5.08A10.43 10.43 0 0 1 12 5c5 0 9 7 9 7a13.16 13.16 0 0 1-3 3.5"/>
                <path d="M6.61 6.61C3.5 8.5 2 12 2 12s4 7 10 7a9.9 9.9 0 0 0 4-.83"/>
                <path d="m2 2 20 20"/>
              </svg>
            )}
          </button>
        </div>
        {register && <small>Use at least 12 characters.</small>}
      </label>
      {error && <p role="alert">{error}</p>}
      <button className="primary" disabled={busy}>{busy?"Please wait…":title}</button>
      <Link href={register?"/login":"/register"}>{register?"Already registered? Sign in":"Create an account"}</Link>
    </form>
  </main>
}
