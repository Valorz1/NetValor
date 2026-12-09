"use client";

import { useState } from "react";

export default function SignUpPage() {
  const [show, setShow] = useState(false);

  return (
    <div className="page">
      <header className="top">
        <a className="logo" href="/">
          <img src="/logo.png" alt="NetValor" width={207} height={48} />
        </a>
        <p className="tagline">Short lessons. A co-pilot for your money questions.</p>
      </header>

      <main className="main">
        <section className="intro">
          <h1>
            Money, explained
            <br />
            in plain English.
          </h1>
          <p className="lede">
            Most of us were never taught this. NetValor is free and has nothing to sell.
          </p>

          <div className="chat" aria-label="Example conversation">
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
        </section>

        <section className="form-col">
          <h2>Create your account</h2>
          <p className="sub">Start with a short lesson or a question.</p>

          {/* shortcut: not wired to the API; /api/auth/register takes user_id + password, no name or email yet */}
          <form onSubmit={(e) => e.preventDefault()}>
            <label>
              First name
              <input name="firstName" type="text" placeholder="e.g. Alex" autoComplete="given-name" required />
            </label>
            <label>
              Email
              <input name="email" type="email" placeholder="you@example.com" autoComplete="email" required />
            </label>
            <label>
              Password
              <span className="pw">
                <input
                  name="password"
                  type={show ? "text" : "password"}
                  autoComplete="new-password"
                  minLength={12}
                  aria-describedby="pw-hint"
                  required
                />
                <button type="button" onClick={() => setShow(!show)} aria-pressed={show}>
                  {show ? "Hide" : "Show"}
                </button>
              </span>
              <span id="pw-hint" className="hint">At least 12 characters.</span>
            </label>
            <button className="cta" type="submit">Create my free account</button>
          </form>

          <p className="login">
            Already have an account? <a href="/log-in">Log in</a>
          </p>
          <p className="privacy">
            Your details stay private. Read our <a href="/privacy">Privacy notice</a>.
          </p>
        </section>
      </main>
    </div>
  );
}
