"use client";

import { useState, type FormEvent } from "react";
import { MAX_PASSWORD, MIN_PASSWORD, validate, type Errors } from "../../lib/validate";

const API = process.env.NEXT_PUBLIC_API_URL ?? "http://127.0.0.1:8000";

export default function SignUpPage() {
  const [username, setUsername] = useState("");
  const [password, setPassword] = useState("");
  const [show, setShow] = useState(false);
  const [errors, setErrors] = useState<Errors>({});
  const [formError, setFormError] = useState("");
  const [status, setStatus] = useState<"idle" | "submitting" | "done">("idle");
  const length = [...password].length;

  async function onSubmit(e: FormEvent) {
    e.preventDefault();
    if (status === "submitting") return;
    const found = validate(username, password);
    setErrors(found);
    setFormError("");
    const firstBad = found.username ? "username" : found.password ? "password" : null;
    if (firstBad) {
      document.getElementById(firstBad)?.focus();
      return;
    }
    setStatus("submitting");
    try {
      const res = await fetch(`${API}/api/auth/register`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ user_id: username, password }),
      });
      if (res.ok) {
        setPassword("");
        setStatus("done");
        return;
      }
      const body = await res.json().catch(() => null);
      if (res.status === 409) {
        setErrors({ username: "That username is taken. Try another." });
        document.getElementById("username")?.focus();
      } else if (res.status === 429) {
        setFormError("Too many attempts. Please wait a minute and try again.");
      } else {
        setFormError(typeof body?.detail === "string" ? body.detail : "The server rejected those details. Check the username and password rules above and try again.");
      }
    } catch {
      setFormError("Can't reach NetValor right now. Check your connection and try again.");
    }
    setStatus("idle");
  }

  return (
    <div className="page">
      <header className="top">
        <a className="logo" href="/">
          <img src="/logo.png" alt="NetValor" width={207} height={48} />
        </a>
        <p className="tagline">Short lessons. A co-pilot for your money questions.</p>
      </header>

      <main className="main">
        <div className="pitch">
          <h1>
            Money, explained
            <br />
            in plain English.
          </h1>
          <p className="lede">
            Most of us were never taught this. NetValor is free and has nothing to sell.
          </p>
        </div>

        <section className="form-col">
          {status === "done" ? (
            // shortcut: no auto log-in or redirect yet, there is no log-in page; link it here once it exists
            <div role="status">
              <h2>Your account is ready</h2>
              <p className="sub">
                Welcome, {username}. Next, log in and pick your first short lesson.
              </p>
            </div>
          ) : (
            <>
              <h2>Create your account</h2>
              <p className="sub">Start with a short lesson or a question.</p>

              <form onSubmit={onSubmit} noValidate>
                <div className="field">
                  <label htmlFor="username">Username</label>
                  <input
                    id="username"
                    name="username"
                    type="text"
                    placeholder="e.g. alex"
                    autoComplete="username"
                    autoCapitalize="none"
                    spellCheck={false}
                    maxLength={32}
                    required
                    value={username}
                    onChange={(e) => {
                      setUsername(e.target.value.toLowerCase());
                      setErrors((prev) => ({ ...prev, username: undefined }));
                    }}
                    aria-invalid={!!errors.username}
                    aria-describedby={errors.username ? "username-error username-hint" : "username-hint"}
                  />
                  {errors.username && (
                    <span id="username-error" className="error">{errors.username}</span>
                  )}
                  <span id="username-hint" className="hint">
                    You’ll use this to log in. It doesn’t need to be your real name.
                  </span>
                </div>

                <div className="field">
                  <label htmlFor="password">Password</label>
                  <span className="pw">
                    <input
                      id="password"
                      name="password"
                      type={show ? "text" : "password"}
                      autoComplete="new-password"
                      maxLength={MAX_PASSWORD}
                      required
                      value={password}
                      onChange={(e) => {
                        setPassword(e.target.value);
                        setErrors((prev) => ({ ...prev, password: undefined }));
                      }}
                      aria-invalid={!!errors.password}
                      aria-describedby={errors.password ? "password-error pw-hint" : "pw-hint"}
                    />
                    <button type="button" onClick={() => setShow(!show)}>
                      {show ? "Hide" : "Show"}
                    </button>
                  </span>
                  {errors.password && (
                    <span id="password-error" className="error">{errors.password}</span>
                  )}
                  <span id="pw-hint" className="hint">
                    {length >= MIN_PASSWORD ? (
                      <span className="ok">
                        <span aria-hidden="true">✓ </span>Long enough.{" "}
                      </span>
                    ) : (
                      `${length} of ${MIN_PASSWORD} characters. `
                    )}
                    Avoid repeating a few characters or using your username.
                  </span>
                </div>

                {formError && <p className="form-error" role="alert">{formError}</p>}
                <button className="cta" type="submit" disabled={status === "submitting"}>
                  {status === "submitting" ? "Creating…" : "Create my free account"}
                </button>
              </form>

              <p className="login">
                Already have an account? Log-in is coming soon.
              </p>
              <p className="privacy">
                Your details stay private.
              </p>
            </>
          )}
        </section>

        <div className="chat" role="region" aria-label="Example conversation">
          <div className="chat-head">
            <strong>Your co-pilot</strong>
            <span>An example, not a live chat</span>
          </div>
          <div className="bubble">
            <small>You</small>
            <p>Should I put my extra £120 toward my credit card, or keep saving?</p>
          </div>
          <div className="reply">
            <small>NetValor</small>
            <p>
              You can do both. Keep your £3,200 safety net where it is, and put the extra £120
              towards your credit card at 24.9% APR. You’ll keep a buffer while paying less
              interest.
            </p>
          </div>
          <span className="pill">Debt-free about 2 months sooner · about £55 less interest</span>
          <span className="source">From the lesson: How credit card interest works</span>
        </div>
      </main>
    </div>
  );
}
