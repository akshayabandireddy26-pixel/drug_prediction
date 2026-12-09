import React, { useEffect, useState } from 'react';
import axios from 'axios';
import {
  LayoutDashboard, Pill, ChartNoAxesCombined, Sparkles, Database,
  Info, Dna, LogOut, Menu, X, FlaskConical, Network, Activity
} from 'lucide-react';
import {
  ResponsiveContainer, BarChart, Bar, XAxis, YAxis, Tooltip, CartesianGrid
} from 'recharts';
import About from './pages/About.jsx';
import PredictionHistory from './pages/PredictionHistory.jsx';
import AuthScreen from './pages/AuthScreen.jsx';
import ResearchCatalogs from './pages/ResearchCatalogs.jsx';
import { getDrugInfo, getCellLineInfo } from './data/entityMetadata.js';
import './style.css';

const API = import.meta.env.VITE_API_URL || (import.meta.env.DEV ? 'http://127.0.0.1:8000' : '');
const savedToken = sessionStorage.getItem('pathdsp_token');
if (savedToken) {
  axios.defaults.headers.common.Authorization = `Bearer ${savedToken}`;
}

const navigation = [
  ['Dashboard', LayoutDashboard],
  ['Drug Prediction', Pill],
  ['Drug Database', FlaskConical],
  ['Cancer Cell Lines', Dna],
  ['Drug–Cancer Comparison', Network],
  ['Pathway Analysis', Activity],
  ['SHAP Explainability', Sparkles],
  ['Prediction History', Database],
  ['Model Performance', ChartNoAxesCombined],
  ['Dataset Management', Database],
  ['About PathDSP', Info]
];

function Stat({ label, value, note }) {
  return <article className="stat-card"><span>{label}</span><strong>{value ?? '—'}</strong><small>{note}</small></article>;
}

export default function App() {
  const [token, setToken] = useState(savedToken);
  const [user, setUser] = useState(() => {
    try { return JSON.parse(sessionStorage.getItem('pathdsp_user') || 'null'); }
    catch { return null; }
  });
  const [page, setPage] = useState('Dashboard');
  const [data, setData] = useState(null);
  const [options, setOptions] = useState({ drugs: [], cell_lines: [] });
  const [drug, setDrug] = useState('');
  const [cell, setCell] = useState('');
  const [compareCell, setCompareCell] = useState('');
  const [comparison, setComparison] = useState(null);
  const [compareBusy, setCompareBusy] = useState(false);
  const [compareError, setCompareError] = useState('');
  const [prediction, setPrediction] = useState(null);
  const [error, setError] = useState('');
  const [busy, setBusy] = useState(false);
  const [mobileOpen, setMobileOpen] = useState(false);

  useEffect(() => {
    if (!token) return;
    axios.defaults.headers.common.Authorization = `Bearer ${token}`;
    Promise.all([
      axios.get(API + '/api/dashboard'),
      axios.get(API + '/api/options')
    ]).then(([d, o]) => {
      setData(d.data);
      setOptions(o.data);
      setDrug(o.data.drugs[0] || '');
      setCell(o.data.cell_lines[0] || '');
      setCompareCell(o.data.cell_lines[0] || '');
    }).catch(() => setError('Cannot connect to backend. Please start FastAPI.'));
  }, [token]);

  function handleAuthenticated(response) {
    sessionStorage.setItem('pathdsp_token', response.access_token);
    sessionStorage.setItem('pathdsp_user', JSON.stringify(response.user));
    axios.defaults.headers.common.Authorization = `Bearer ${response.access_token}`;
    setToken(response.access_token);
    setUser(response.user);
    setError('');
  }

  function handleLogout() {
    sessionStorage.removeItem('pathdsp_token');
    sessionStorage.removeItem('pathdsp_user');
    delete axios.defaults.headers.common.Authorization;
    setToken(null);
    setUser(null);
    setData(null);
    setOptions({ drugs: [], cell_lines: [] });
    setPrediction(null);
    setPage('Dashboard');
  }

  async function runPrediction() {
    setBusy(true);
    setError('');
    setPrediction(null);
    try {
      const r = await axios.post(API + '/api/predict', { drug, cell_line: cell });
      setPrediction(r.data);
    } catch (e) {
      setError(e.response?.data?.detail || 'Prediction failed.');
    } finally {
      setBusy(false);
    }
  }

  async function runComparison() {
    setCompareBusy(true);
    setCompareError('');
    setComparison(null);
    try {
      const response = await axios.get(API + '/api/compare', {
        params: { cell_line: compareCell }
      });
      setComparison(response.data);
    } catch (e) {
      setCompareError(e.response?.data?.detail || 'Drug comparison failed.');
    } finally {
      setCompareBusy(false);
    }
  }

  const metrics = data?.metrics || {};
  const validation = data?.validation || [];

  const shap = data?.shap || [];
  const predictedDrugInfo = prediction ? getDrugInfo(prediction.drug) : null;
  const predictedCellInfo = prediction ? getCellLineInfo(prediction.cell_line) : null;


  const dashboardPage = <div className="page-content">
    <div className="welcome-banner">
      <div><span className="eyebrow">PATHWAY-BASED DEEP LEARNING</span>
        <h2>Research the biology<br/>behind drug response.</h2>
        <p>Explore cancer drug sensitivity through multi-omics features and explainable AI.</p>
        <div className="feature-pills">{['CHEM','DG-Net','EXP','MUT-Net','CNV-Net'].map(x=><span key={x}>{x}</span>)}</div>
      </div>
      <div className="welcome-art"><Dna size={105}/><Sparkles size={25}/></div>
    </div>
    <div className="stats-grid">
      <Stat label="Training records" value={data?.records?.toLocaleString()} note="Drug–cell pairs"/>
      <Stat label="Drugs" value={data?.drug_count} note="Prepared cohort"/>
      <Stat label="Cell lines" value={data?.cell_line_count} note="Prepared cohort"/>
      <Stat label="Model features" value={data?.feature_count} note="Five feature groups"/>
    </div>
    <div className="section-title"><div><span className="eyebrow">QUICK ACCESS</span><h3>Research workspace</h3></div></div>
    <div className="quick-grid">
      {navigation.slice(1).map(([name, Icon])=><button className="quick-card" key={name} onClick={()=>setPage(name)}><Icon/><b>{name}</b><span>Open section →</span></button>)}
    </div>
  </div>;

  const predictionPage = <div className="page-content">
    <div className="page-heading"><span className="eyebrow">MODEL INFERENCE</span><h2>Drug sensitivity prediction</h2><p>Choose a drug and cell line from the prepared research cohort.</p></div>
    <div className="panel prediction-panel">
      <div className="form-field"><label>Drug</label><select value={drug} onChange={e=>{setDrug(e.target.value);setPrediction(null)}}>{options.drugs.map(x=><option key={x}>{x}</option>)}</select></div>
      <div className="form-field"><label>Cancer cell line</label><select value={cell} onChange={e=>{setCell(e.target.value);setPrediction(null)}}>{options.cell_lines.map(x=><option key={x}>{x}</option>)}</select></div>
      <button className="primary-button" disabled={busy || !drug || !cell} onClick={runPrediction}>{busy?'Predicting…':'Predict drug response'}</button>
      {prediction && <div className="prediction-result">
        <span>Predicted LN_IC50</span>
        <strong>{Number(prediction.predicted_log_ic50).toFixed(4)}</strong>
        <p>Observed dataset LN_IC50: {prediction.actual_log_ic50 == null ? 'Not available' : Number(prediction.actual_log_ic50).toFixed(4)}</p>
        <small>{prediction.interpretation}</small>

        <div className="entity-info-grid">
          <section className="entity-info-card">
            <span className="eyebrow">DRUG INFORMATION</span>
            <h3>{predictedDrugInfo.name}</h3>
            {predictedDrugInfo.fullName && <p><b>Chemical name:</b> {predictedDrugInfo.fullName}</p>}
            {predictedDrugInfo.category && <p><b>Category:</b> {predictedDrugInfo.category}</p>}
            {predictedDrugInfo.targets && <p><b>Molecular targets:</b> {predictedDrugInfo.targets}</p>}
            {predictedDrugInfo.mechanism && <p><b>Mechanism:</b> {predictedDrugInfo.mechanism}</p>}
            {predictedDrugInfo.purpose && <p><b>Research purpose:</b> {predictedDrugInfo.purpose}</p>}
            <p className="entity-status">{predictedDrugInfo.status}</p>
            <p><b>Interview explanation:</b> {predictedDrugInfo.name} is the compound code used in this study. Its detailed information is shown above where verified.</p>
          </section>

          <section className="entity-info-card">
            <span className="eyebrow">CANCER CELL-LINE INFORMATION</span>
            <h3>{predictedCellInfo.name}</h3>
            {predictedCellInfo.aliases && <p><b>Other names:</b> {predictedCellInfo.aliases}</p>}
            {predictedCellInfo.tissue && <p><b>Tissue:</b> {predictedCellInfo.tissue}</p>}
            {predictedCellInfo.cancerType && <p><b>Cancer type:</b> {predictedCellInfo.cancerType}</p>}
            {predictedCellInfo.detail && <p><b>Detailed type:</b> {predictedCellInfo.detail}</p>}
            {predictedCellInfo.cosmicId && <p><b>COSMIC ID:</b> {predictedCellInfo.cosmicId}</p>}
            {predictedCellInfo.ccleId && <p><b>CCLE ID:</b> {predictedCellInfo.ccleId}</p>}
            {predictedCellInfo.species && <p><b>Species:</b> {predictedCellInfo.species}</p>}
            {predictedCellInfo.msi && <p><b>MSI status:</b> {predictedCellInfo.msi}</p>}
            {predictedCellInfo.note && <p className="entity-status">{predictedCellInfo.note}</p>}
            {predictedCellInfo.status && <p className="entity-status">{predictedCellInfo.status}</p>}
            <p><b>Interview explanation:</b> {predictedCellInfo.name} is the cell-line name; {prediction.cell_line} is its unique dataset identifier.</p>
          </section>
        </div>
      </div>}
      <p className="disclaimer">Research use only. Selected pairs may have been included in model training. Not for clinical decisions.</p>
    </div>
  </div>;

  const comparisonPage = <div className="page-content">
    <div className="page-heading">
      <span className="eyebrow">RESEARCH DRUG RANKING</span>
      <h2>Drug–Cancer Comparison</h2>
      <p>Compare the model's predicted drug responses for one prepared cancer cell line.</p>
    </div>
    <div className="panel prediction-panel">
      <div className="form-field">
        <label>Cancer cell line</label>
        <select value={compareCell} onChange={e => {
          setCompareCell(e.target.value);
          setComparison(null);
          setCompareError('');
        }}>
          {options.cell_lines.map(x => <option key={x} value={x}>{x}</option>)}
        </select>
      </div>
      <button className="primary-button" disabled={compareBusy || !compareCell}
        onClick={runComparison}>
        {compareBusy ? 'Comparing…' : 'Compare drugs'}
      </button>
      {compareError && <p className="error-banner">{compareError}</p>}
      {comparison && <>
        <h3>Ranked drug results for {comparison.cell_line}</h3>
        <p className="disclaimer">{comparison.interpretation}</p>
        <div style={{overflowX:'auto'}}>
          <table style={{width:'100%',borderCollapse:'collapse',textAlign:'left'}}>
            <thead><tr>
              <th style={{padding:12}}>Rank</th>
              <th style={{padding:12}}>Drug ID</th>
              <th style={{padding:12}}>Predicted LN_IC50</th>
              <th style={{padding:12}}>Measured LN_IC50</th>
            </tr></thead>
            <tbody>
              {comparison.results.map(item => <tr key={item.drug}>
                <td style={{padding:12}}>{item.rank}</td>
                <td style={{padding:12,fontWeight:600}}>{item.drug}</td>
                <td style={{padding:12}}>{item.predicted_ln_ic50.toFixed(4)}</td>
                <td style={{padding:12}}>{item.measured_ln_ic50.toFixed(4)}</td>
              </tr>)}
            </tbody>
          </table>
        </div>
        <p className="disclaimer">{comparison.warning}</p>
      </>}
    </div>
  </div>;

  const performancePage = <div className="page-content">
    <div className="page-heading"><span className="eyebrow">MODEL EVALUATION</span><h2>Model performance</h2><p>Measured results from your trained model and group-held-out validation.</p></div>
    <h3 className="subheading">Random drug–cell pair test</h3>
    <div className="stats-grid">
      <Stat label="MAE" value={metrics.test_MAE?.toFixed(3)} note="Mean absolute error"/>
      <Stat label="RMSE" value={metrics.test_RMSE?.toFixed(3)} note="Root mean squared error"/>
      <Stat label="R²" value={metrics.test_R2?.toFixed(3)} note="Coefficient of determination"/>
      <Stat label="Pearson" value={metrics.test_Pearson_correlation?.toFixed(3)} note="Correlation"/>
    </div>
    <div className="panel"><h3>Independent group validation</h3>
      {validation.map(v=><div className="result-row" key={v.validation}><b>{v.validation==='unseen_drugs'?'Unseen drugs':'Unseen cell lines'}</b><span>MAE: {v.test_MAE.toFixed(3)}</span><span>RMSE: {v.test_RMSE.toFixed(3)}</span><span>R²: {v.test_R2.toFixed(3)}</span><span>Pearson: {v.test_Pearson.toFixed(3)}</span></div>)}
      <p className="disclaimer">Unseen-drug performance is weak. Unseen-cell-line performance is stronger. These are separate group-held-out tests.</p>
    </div>
  </div>;

  const shapPage = <div className="page-content">
    <div className="page-heading"><span className="eyebrow">EXPLAINABLE ARTIFICIAL INTELLIGENCE</span><h2>SHAP explainability</h2><p>Actual feature importance calculated from 100 explained samples.</p></div>
    <div className="panel chart-panel"><h3>Top 20 influential features</h3><ResponsiveContainer width="100%" height={560}><BarChart data={shap} layout="vertical" margin={{left:15,right:25}}><CartesianGrid strokeDasharray="3 3" horizontal={false}/><XAxis type="number"/><YAxis type="category" dataKey="feature" width={270} tick={{fontSize:10}}/><Tooltip/><Bar dataKey="mean_absolute_shap" fill="#a58bd4" radius={[0,5,5,0]}/></BarChart></ResponsiveContainer><p className="disclaimer">Mean absolute SHAP indicates model influence, not biological causation.</p></div>
  </div>;

  const datasetPage = <div className="page-content">
    <div className="page-heading"><span className="eyebrow">DATA OVERVIEW</span><h2>Dataset management</h2><p>Summary of the prepared model input cohort.</p></div>
    <div className="stats-grid"><Stat label="Drug–cell records" value={data?.records?.toLocaleString()} note="Complete training matrix"/><Stat label="Drugs" value={data?.drug_count} note="Verified chemical coverage"/><Stat label="Cell lines" value={data?.cell_line_count} note="Matched cohort"/><Stat label="Features" value={data?.feature_count} note="Numerical model inputs"/></div>
    <div className="panel"><h3>Feature groups</h3>{[['CHEM','Chemical fingerprints'],['DG-Net','Drug target pathway network'],['EXP','Gene expression pathways'],['MUT-Net','Mutation pathway network'],['CNV-Net','Copy-number pathway network']].map(x=><div className="result-row" key={x[0]}><b>{x[0]}</b><span>{x[1]}</span><span>Included in training matrix</span></div>)}</div>
  </div>;

  let content = dashboardPage;
  if (page==='Drug Prediction') content=predictionPage;
  if (page==='Drug Database') content=<ResearchCatalogs page="Drug Database"/>;
  if (page==='Cancer Cell Lines') content=<ResearchCatalogs page="Cancer Cell Lines"/>;
  if (page==='Drug–Cancer Comparison') content=comparisonPage;
  if (page==='Pathway Analysis') content=<ResearchCatalogs page="Pathway Analysis"/>;
  if (page==='Prediction History') content=<PredictionHistory/>;
  if (page==='Model Performance') content=performancePage;
  if (page==='SHAP Explainability') content=shapPage;
  if (page==='Dataset Management') content=datasetPage;
  if (page==='About PathDSP') content=<About/>;

  if (!token) return <AuthScreen onAuthenticated={handleAuthenticated} />;

  return <div className="dashboard-layout">
    <aside className={'sidebar '+(mobileOpen?'sidebar-open':'')}>
      <div className="brand"><span className="brand-icon"><Dna/></span><div><b>PathDSP</b><small>RESEARCH PLATFORM</small></div></div>
      <div className="nav-caption">WORKSPACE</div>
      <nav className="side-nav">{navigation.map(([name, Icon])=><button key={name} className={page===name?'active':''} onClick={()=>{setPage(name);setMobileOpen(false)}}><Icon size={18}/><span>{name}</span></button>)}</nav>
      <div className="sidebar-bottom"><div className="api-status"><i/> {data?'Model API connected':'Connecting to API'}</div><small>PathDSP Research Prototype</small></div>
    </aside>
    {mobileOpen && <button className="mobile-backdrop" onClick={()=>setMobileOpen(false)} aria-label="Close navigation"/>}
    <main className="main-area">
      <header className="top-header"><button className="mobile-menu" onClick={()=>setMobileOpen(!mobileOpen)}>{mobileOpen?<X/>:<Menu/>}</button><div><span className="eyebrow">CANCER PHARMACOGENOMICS</span><h1>{page}</h1></div><div className="header-mark"><Activity size={17}/> {user?.full_name || 'Research workspace'} <button onClick={handleLogout} title="Sign out" style={{marginLeft:12,border:'1px solid #e8e1ef',background:'#fff',borderRadius:9,padding:'8px 10px',color:'#8069b5',cursor:'pointer',display:'inline-flex',alignItems:'center',gap:6}}><LogOut size={15}/> Logout</button></div></header>
      {error && <div className="error-banner">{error}</div>}
      {content}
      <footer className="app-footer">PathDSP · Tang &amp; Gottlieb (2021) inspired · Research prototype · Not for clinical use</footer>
    </main>
  </div>;
}
