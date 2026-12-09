import React, { useEffect, useState } from 'react';
import axios from 'axios';

const API = import.meta.env.VITE_API_URL || (import.meta.env.DEV ? 'http://127.0.0.1:8000' : '');

export default function PredictionHistory() {
  const [records, setRecords] = useState([]);
  const [search, setSearch] = useState('');
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState('');
  const [exporting, setExporting] = useState(false);

  async function loadHistory(term = '') {
    setLoading(true);
    setError('');
    try {
      const response = await axios.get(API + '/api/history', {
        params: { search: term }
      });
      setRecords(response.data.history || []);
    } catch {
      setError('Could not load prediction history. Check the backend.');
    } finally {
      setLoading(false);
    }
  }

  async function exportHistory() {
    setExporting(true);
    setError('');
    try {
      const response = await axios.get(API + '/api/history/export.csv', {
        responseType: 'blob'
      });
      const url = URL.createObjectURL(response.data);
      const link = document.createElement('a');
      link.href = url;
      link.download = 'pathdsp_prediction_history.csv';
      document.body.appendChild(link);
      link.click();
      link.remove();
      URL.revokeObjectURL(url);
    } catch (e) {
      setError(e.response?.status === 401
        ? 'Please sign in again to export your history.'
        : 'Could not export prediction history.');
    } finally {
      setExporting(false);
    }
  }

  useEffect(() => {
    loadHistory();
  }, []);

  return (
    <div className="page-content">
      <div className="page-heading">
        <span className="eyebrow">SAVED RESEARCH RESULTS</span>
        <h2>Prediction History</h2>
        <p>Your saved drug–cell-line predictions, retained in the project database.</p>
      </div>

      <div className="panel">
        <div style={{display:'flex', gap:12, flexWrap:'wrap', alignItems:'center', justifyContent:'space-between'}}>
          <div>
            <h3>Saved predictions ({records.length})</h3>
            <p>Search by drug name or cell-line ID.</p>
          </div>
          <button className="primary-button" type="button" onClick={exportHistory} disabled={exporting}>{exporting ? "Exporting…" : "Export CSV ↓"}</button>
        </div>

        <form onSubmit={e => { e.preventDefault(); loadHistory(search); }}
          style={{display:'flex', gap:10, margin:'18px 0'}}>
          <input
            value={search}
            onChange={e => setSearch(e.target.value)}
            placeholder="Search drug or cell line..."
            style={{flex:1, minWidth:180, padding:12, borderRadius:10, border:'1px solid #ddd'}}
          />
          <button className="primary-button" type="submit">Search</button>
          <button className="primary-button" type="button"
            onClick={() => {setSearch(''); loadHistory('');}}>Clear</button>
        </form>

        {loading && <p>Loading saved predictions…</p>}
        {error && <p className="error-banner">{error}</p>}
        {!loading && !error && records.length === 0 && <p>No saved predictions found.</p>}

        {!loading && records.length > 0 && (
          <div style={{overflowX:'auto'}}>
            <table style={{width:'100%', borderCollapse:'collapse', minWidth:760}}>
              <thead>
                <tr>
                  {['Date & time','Drug','Cell line','Predicted LN_IC50','Observed LN_IC50','History ID'].map(x =>
                    <th key={x} style={{textAlign:'left',padding:12,borderBottom:'1px solid #e8e3ef'}}>{x}</th>
                  )}
                </tr>
              </thead>
              <tbody>
                {records.map(item => (
                  <tr key={item.id}>
                    <td style={{padding:12,borderBottom:'1px solid #eee'}}>
                      {new Date(item.created_at).toLocaleString()}
                    </td>
                    <td style={{padding:12,borderBottom:'1px solid #eee'}}><b>{item.drug}</b></td>
                    <td style={{padding:12,borderBottom:'1px solid #eee'}}>{item.cell_line}</td>
                    <td style={{padding:12,borderBottom:'1px solid #eee'}}>{item.predicted_ln_ic50.toFixed(4)}</td>
                    <td style={{padding:12,borderBottom:'1px solid #eee'}}>
                      {item.actual_ln_ic50 == null ? 'Not available' : item.actual_ln_ic50.toFixed(4)}
                    </td>
                    <td style={{padding:12,borderBottom:'1px solid #eee',fontSize:11}}>{item.id}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
        <p className="disclaimer" style={{marginTop:18}}>
          These are research predictions, not clinical treatment recommendations.
          Observed values come from the prepared research dataset; selected pairs may have been used during training.
        </p>
      </div>
    </div>
  );
}
