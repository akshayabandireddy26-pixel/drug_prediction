import React, { useMemo, useState } from 'react';
import drugs from '../data/drugDatabase.json';
import cells from '../data/cellLineDatabase.json';

const groups = [
  { id: 'CHEM', name: 'Chemical fingerprints', detail: '256 Morgan fingerprint features representing chemical structure.' },
  { id: 'DG', name: 'Drug–Gene Network (DG-Net)', detail: '196 pathway features representing drug target and off-target network enrichment.' },
  { id: 'EXP', name: 'Expression pathways (EXP)', detail: '187 pathway features derived from gene-expression enrichment scores.' },
  { id: 'MUT', name: 'Mutation network (MUT-Net)', detail: '196 pathway features derived from mutation network enrichment.' },
  { id: 'CNV', name: 'Copy-number network (CNV-Net)', detail: '196 pathway features derived from copy-number network enrichment.' }
];

function Heading({ eyebrow, title, description }) {
  return <div className="page-heading"><span className="eyebrow">{eyebrow}</span><h2>{title}</h2><p>{description}</p></div>;
}

function SearchBox({ value, onChange, placeholder }) {
  return <input className="catalog-search" value={value} onChange={e => onChange(e.target.value)} placeholder={placeholder} />;
}

export default function ResearchCatalogs({ page }) {
  const [search, setSearch] = useState('');
  const [tissue, setTissue] = useState('All');
  const [selectedDrug, setSelectedDrug] = useState(null);

  const filteredDrugs = useMemo(() => drugs.filter(d =>
    [d.drug_name, d.drug_id, d.putative_target, d.pathway]
      .some(v => String(v).toLowerCase().includes(search.toLowerCase()))
  ), [search]);

  const tissues = useMemo(() => ['All', ...new Set(cells.map(c => c.tissue).filter(x => x && x !== 'Not available'))].sort(), []);

  const filteredCells = useMemo(() => cells.filter(c => {
    const matchesTissue = tissue === 'All' || c.tissue === tissue;
    const matchesSearch = [c.cell_line_id, c.cell_line_name, c.synonyms, c.cancer_type, c.cancer_detail, c.cosmic_id, c.ccle_id]
      .some(v => String(v).toLowerCase().includes(search.toLowerCase()));
    return matchesTissue && matchesSearch;
  }), [search, tissue]);

  if (page === 'Drug Database') return <div className="page-content">
    <Heading eyebrow="VERIFIED GDSC2 CATALOGUE" title="Drug Database" description="Explore the 152 drugs represented in the PathDSP training cohort. Metadata is taken from the GDSC2 dose-response dataset." />
    <div className="stats-grid">
      <article className="stat-card"><span>Drugs in model</span><strong>152</strong><small>Training cohort</small></article>
      <article className="stat-card"><span>GDSC2 catalogue</span><strong>286</strong><small>Unique source drugs</small></article>
      <article className="stat-card"><span>Target coverage</span><strong>249 / 286</strong><small>Source catalogue records</small></article>
      <article className="stat-card"><span>Pathway coverage</span><strong>286 / 286</strong><small>Source catalogue records</small></article>
    </div>
    <div className="panel catalog-panel">
      <SearchBox value={search} onChange={setSearch} placeholder="Search drug name, ID, target or pathway..." />
      <p className="catalog-count">Showing {filteredDrugs.length} of {drugs.length} model drugs</p>
      <div className="catalog-table-wrap"><table className="catalog-table">
        <thead><tr><th>Drug ID</th><th>Drug name</th><th>Putative target</th><th>Pathway</th><th>Details</th></tr></thead>
        <tbody>{filteredDrugs.map(d => <tr key={d.drug_id}>
          <td>{d.drug_id}</td><td><b>{d.drug_name}</b></td><td>{d.putative_target}</td><td>{d.pathway}</td>
          <td><button className="catalog-link" onClick={() => setSelectedDrug(selectedDrug?.drug_id === d.drug_id ? null : d)}>View</button></td>
        </tr>)}</tbody>
      </table></div>
      {selectedDrug && <div className="catalog-detail">
        <button className="catalog-close" onClick={() => setSelectedDrug(null)}>Close ×</button>
        <span className="eyebrow">GDSC2 DRUG RECORD</span><h3>{selectedDrug.drug_name}</h3>
        <p><b>Drug ID:</b> {selectedDrug.drug_id}</p>
        <p><b>Putative target:</b> {selectedDrug.putative_target}</p>
        <p><b>Associated pathway:</b> {selectedDrug.pathway}</p>
        <p className="disclaimer">Putative targets and pathway labels are source annotations, not proof of clinical efficacy or a complete mechanism of action.</p>
      </div>}
    </div>
  </div>;

  if (page === 'Cancer Cell Lines') return <div className="page-content">
    <Heading eyebrow="SANGER MODEL METADATA" title="Cancer Cell Lines" description="Explore the 390 cell lines matched to the prepared PathDSP training matrix." />
    <div className="stats-grid">
      <article className="stat-card"><span>Matched cell lines</span><strong>390</strong><small>Training cohort</small></article>
      <article className="stat-card"><span>Species</span><strong>Human</strong><small>Homo sapiens</small></article>
      <article className="stat-card"><span>Metadata source</span><strong>Sanger</strong><small>Model list release</small></article>
      <article className="stat-card"><span>Identifiers</span><strong>SIDM</strong><small>Unique model IDs</small></article>
    </div>
    <div className="panel catalog-panel">
      <SearchBox value={search} onChange={setSearch} placeholder="Search cell line, SIDM ID, cancer type, COSMIC or CCLE..." />
      <div className="form-field catalog-filter"><label>Filter by tissue</label><select value={tissue} onChange={e => setTissue(e.target.value)}>{tissues.map(t => <option key={t}>{t}</option>)}</select></div>
      <p className="catalog-count">Showing {filteredCells.length} of {cells.length} cell lines</p>
      <div className="catalog-table-wrap"><table className="catalog-table">
        <thead><tr><th>SIDM ID</th><th>Cell line</th><th>Tissue</th><th>Cancer type</th><th>Details</th></tr></thead>
        <tbody>{filteredCells.map(c => <tr key={c.cell_line_id}>
          <td>{c.cell_line_id}</td><td><b>{c.cell_line_name}</b></td><td>{c.tissue}</td><td>{c.cancer_type}</td>
          <td><button className="catalog-link" onClick={() => setSelectedDrug(selectedDrug?.cell_line_id === c.cell_line_id ? null : c)}>View</button></td>
        </tr>)}</tbody>
      </table></div>
      {selectedDrug?.cell_line_id && <div className="catalog-detail">
        <button className="catalog-close" onClick={() => setSelectedDrug(null)}>Close ×</button>
        <span className="eyebrow">CELL-LINE METADATA</span><h3>{selectedDrug.cell_line_name}</h3>
        <p><b>SIDM ID:</b> {selectedDrug.cell_line_id}</p><p><b>Synonyms:</b> {selectedDrug.synonyms}</p>
        <p><b>Tissue:</b> {selectedDrug.tissue}</p><p><b>Cancer type:</b> {selectedDrug.cancer_type}</p>
        <p><b>Detailed type:</b> {selectedDrug.cancer_detail}</p><p><b>Sample site:</b> {selectedDrug.sample_site}</p>
        <p><b>COSMIC ID:</b> {selectedDrug.cosmic_id}</p><p><b>CCLE ID:</b> {selectedDrug.ccle_id}</p>
        <p><b>RRID:</b> {selectedDrug.rrid}</p><p><b>MSI status:</b> {selectedDrug.msi_status}</p>
        <p><b>Species:</b> {selectedDrug.species}</p>
        <p className="disclaimer">Metadata availability varies by cell line. Identifiers are dataset references, not patient identifiers.</p>
      </div>}
    </div>
  </div>;

  if (page === 'Pathway Analysis') return <div className="page-content">
    <Heading eyebrow="MULTI-OMICS PATHWAY FEATURES" title="Pathway Analysis" description="Understand the five feature groups used by the PathDSP model and explore pathway annotations available in the drug catalogue." />
    <div className="stats-grid">
      <article className="stat-card"><span>Total model features</span><strong>1,031</strong><small>Five feature groups</small></article>
      <article className="stat-card"><span>Pathway feature groups</span><strong>4</strong><small>DG, EXP, MUT, CNV</small></article>
      <article className="stat-card"><span>Expression pathways</span><strong>187</strong><small>EXP features</small></article>
      <article className="stat-card"><span>Network pathway features</span><strong>196</strong><small>Each network group</small></article>
    </div>
    <div className="catalog-feature-grid">{groups.map((g, i) => <article className="panel catalog-feature" key={g.id}>
      <span className="catalog-feature-id">{g.id}</span><h3>{g.name}</h3><p>{g.detail}</p>
      <small>{[256,196,187,196,196][i]} features in the prepared matrix</small>
    </article>)}</div>
    <div className="panel catalog-panel">
      <h3>Drug-associated pathway annotations</h3>
      <SearchBox value={search} onChange={setSearch} placeholder="Search pathway or drug..." />
      <div className="catalog-table-wrap"><table className="catalog-table">
        <thead><tr><th>Pathway</th><th>Drug</th><th>Putative target</th></tr></thead>
        <tbody>{drugs.filter(d => [d.pathway,d.drug_name,d.putative_target].some(v => String(v).toLowerCase().includes(search.toLowerCase()))).slice(0,100).map(d => <tr key={d.drug_id}><td>{d.pathway}</td><td>{d.drug_name}</td><td>{d.putative_target}</td></tr>)}</tbody>
      </table></div>
      <p className="disclaimer">These are dataset pathway annotations and feature-group descriptions. This page does not claim that a pathway is activated, inhibited, or causally responsible for a predicted response. Full pathway-level enrichment scores are not displayed here.</p>
    </div>
  </div>;

  return null;
}
