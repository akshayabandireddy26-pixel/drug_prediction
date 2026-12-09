import React, { useState } from 'react';
import axios from 'axios';
import { Dna, Eye, EyeOff, FlaskConical, ShieldCheck } from 'lucide-react';

const API = import.meta.env.VITE_API_URL || (import.meta.env.DEV ? 'http://127.0.0.1:8000' : '');

export default function AuthScreen({ onAuthenticated }) {
  const [mode, setMode] = useState('login');
  const [fullName, setFullName] = useState('');
  const [email, setEmail] = useState('');
  const [password, setPassword] = useState('');
  const [showPassword, setShowPassword] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');

  async function submit(e) {
    e.preventDefault();
    setError('');

    if (mode === 'register' && fullName.trim().length < 2) {
      setError('Please enter your full name.');
      return;
    }
    if (password.length < (mode === 'register' ? 10 : 1)) {
      setError('For a new account, password must contain at least 10 characters.');
      return;
    }

    setBusy(true);
    try {
      const endpoint = mode === 'register' ? '/api/auth/register' : '/api/auth/login';
      const payload = mode === 'register'
        ? { full_name: fullName.trim(), email: email.trim(), password }
        : { email: email.trim(), password };

      const response = await axios.post(API + endpoint, payload);
      onAuthenticated(response.data);
    } catch (err) {
      setError(err.response?.data?.detail || 'Unable to connect. Please try again.');
    } finally {
      setBusy(false);
    }
  }

  return (
    <div className="login">
      <section className="login-box">
        <div className="logo">
          <span className="logo-icon"><Dna size={24}/></span>
          <span>Path<span>DSP</span></span>
        </div>

        <span className="kicker">
          {mode === 'login' ? 'RESEARCH WORKSPACE ACCESS' : 'JOIN THE RESEARCH WORKSPACE'}
        </span>

        <h1>{mode === 'login' ? 'Welcome back.' : 'Create your account.'}</h1>
        <p className="sub">
          {mode === 'login'
            ? 'Sign in to explore drug sensitivity prediction, cancer pathways and explainable AI.'
            : 'Register to access your own secure PathDSP research workspace.'}
        </p>

        <form onSubmit={submit}>
          {mode === 'register' && (
            <>
              <label htmlFor="auth-name">Full name</label>
              <input
                id="auth-name"
                value={fullName}
                onChange={e => setFullName(e.target.value)}
                placeholder="Enter your full name"
                autoComplete="name"
                required
              />
            </>
          )}

          <label htmlFor="auth-email">Email address</label>
          <input
            id="auth-email"
            type="email"
            value={email}
            onChange={e => setEmail(e.target.value)}
            placeholder="you@example.com"
            autoComplete="email"
            required
          />

          <label htmlFor="auth-password">Password</label>
          <div style={{position:'relative'}}>
            <input
              id="auth-password"
              type={showPassword ? 'text' : 'password'}
              value={password}
              onChange={e => setPassword(e.target.value)}
              placeholder={mode === 'register' ? 'At least 10 characters' : 'Enter your password'}
              autoComplete={mode === 'register' ? 'new-password' : 'current-password'}
              minLength={mode === 'register' ? 10 : undefined}
              required
              style={{width:'100%', paddingRight:48}}
            />
            <button
              type="button"
              onClick={() => setShowPassword(!showPassword)}
              aria-label={showPassword ? 'Hide password' : 'Show password'}
              style={{position:'absolute',right:10,top:9,border:0,background:'transparent',color:'#8d83a4',padding:5}}
            >
              {showPassword ? <EyeOff size={19}/> : <Eye size={19}/>}
            </button>
          </div>

          {error && <div className="error-banner">{error}</div>}

          <button className="btn-primary" type="submit" disabled={busy}>
            {busy ? 'Please wait…' : mode === 'login' ? 'Sign in to PathDSP' : 'Create account'}
          </button>
        </form>

        <p style={{fontSize:12,color:'#8986a2',textAlign:'center',marginTop:22}}>
          {mode === 'login' ? "New to PathDSP? " : 'Already registered? '}
          <button
            type="button"
            onClick={() => {setMode(mode === 'login' ? 'register' : 'login');setError('');}}
            style={{border:0,background:'transparent',color:'#8068bd',fontWeight:800}}
          >
            {mode === 'login' ? 'Create an account' : 'Sign in'}
          </button>
        </p>

        <div className="demo"><ShieldCheck size={16}/> Secure account access · Research use only</div>
      </section>

      <section className="login-art">
        <div className="art-orb"/>
        <div className="art-copy">
          <span className="kicker">CANCER PHARMACOGENOMICS</span>
          <h2>Understand the<br/>pathways behind<br/>drug response.</h2>
          <p>Explore multi-omics data, deep learning predictions and explainable AI in one research workspace.</p>
          <div className="pills">
            {['CHEM','DG-Net','EXP','MUT-Net','CNV-Net'].map(x => <span key={x}>{x}</span>)}
          </div>
          <small><FlaskConical size={14} style={{verticalAlign:'middle',marginRight:7}}/> PathDSP · Research prototype</small>
        </div>
      </section>
    </div>
  );
}
