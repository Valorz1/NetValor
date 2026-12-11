"use client";

import { useState, type FormEvent } from "react";

const API = process.env.NEXT_PUBLIC_API_URL ?? "";

export default function LogInPage() {
  const [username, setUsername] = useState("");
  const [password, setPassword] = useState("");
  const [show, setShow] = useState(false);
  const [error, setError] = useState("");
  const [status, setStatus] = useState<"idle" | "submitting" | "done">("idle");

  async function onSubmit(e: FormEvent) {
    e.preventDefault();
    if (status === "submitting") return;
    if (!username || !password) {
      setError("Enter your username and password.");
      return;
    }
    setError("");
    setStatus("submitting");
    try {
      const res = await fetch(`${API}/api/auth/login`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ user_id: username, password }),
      });
      if (res.ok) {
        const body = await res.json();
        // shortcut: token kept in sessionStorage (readable by page scripts), no app page to send users to yet; move to an httpOnly cookie and redirect once the app exists
        sessionStorage.setItem("netvalor_token", body.access_token);
        setPassword("");
        setStatus("done");
        return;
      }
      if (res.status === 401) setError("Incorrect username or password.");
      else if (res.status === 429) setError("Too many attempts. Please wait a minute and try again.");
      else setError("Something went wrong. Please try again.");
    } catch {
      setError("Can't reach NetValor right now. Check your connection and try again.");
    }
    setStatus("idle");
  }

  return (
    <div className="page">
      <header className="top">
        <a className="logo" href="/">
          <img src="/logo.png" alt="NetValor" width={207} height={48} />
        </a>
      </header>

      <main className="main" style={{ gridTemplateColumns: "minmax(0, 430px)", gridTemplateAreas: '"form"' }}>
        <section className="form-col">
          {status === "done" ? (
            <div role="status">
              <h2>You’re logged in</h2>
              <p className="sub">Welcome back, {username}. Lessons are on their way.</p>
            </div>
          ) : (
            <>
              <h2>Log in</h2>
              <p className="sub">Welcome back.</p>
              <form onSubmit={onSubmit} noValidate>
                <div className="field">
                  <label htmlFor="username">Username</label>
                  <input
                    id="username"
                    type="text"
                    autoComplete="username"
                    autoCapitalize="none"
                    spellCheck={false}
                    maxLength={64}
                    value={username}
                    onChange={(e) => setUsername(e.target.value.toLowerCase())}
                  />
                </div>
                <div className="field">
                  <label htmlFor="password">Password</label>
                  <span className="pw">
                    <input
                      id="password"
                      type={show ? "text" : "password"}
                      autoComplete="current-password"
                      maxLength={128}
                      value={password}
                      onChange={(e) => setPassword(e.target.value)}
                    />
                    <button type="button" onClick={() => setShow(!show)}>
                      {show ? "Hide" : "Show"}
                    </button>
                  </span>
                </div>
                {error && <p className="form-error" role="alert">{error}</p>}
                <button className="cta" type="submit" disabled={status === "submitting"}>
                  {status === "submitting" ? "Logging in…" : "Log in"}
                </button>
              </form>
              <p className="login">
                New here? <a href="/sign-up">Create an account</a>
              </p>
            </>
          )}
        </section>
      </main>
    </div>
  );
}
