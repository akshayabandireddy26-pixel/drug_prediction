import React from 'react';
import { Dna, BrainCircuit, Network, FlaskConical, ShieldCheck } from 'lucide-react';

export default function About() {
  return <div className="page-content">
    <div className="page-heading">
      <span className="eyebrow">PROJECT INFORMATION</span>
      <h2>About PathDSP</h2>
      <p>A pathway-informed deep learning research platform for cancer drug sensitivity prediction.</p>
    </div>
    <div className="about-hero">
      <Dna size={55}/>
      <div><h2>PathDSP</h2><p>Pathway-based Drug Sensitivity Prediction</p></div>
    </div>
    <div className="about-grid">
      <article className="panel"><BrainCircuit/><h3>Research objective</h3>
        <p>Explore relationships between drug molecular properties, cancer pathways and drug response using a neural network.</p></article>
      <article className="panel"><Network/><h3>Five feature groups</h3>
        <p>CHEM, DG-Net, EXP, MUT-Net and CNV-Net combine chemical fingerprints and pathway-level molecular information.</p></article>
      <article className="panel"><FlaskConical/><h3>Research dataset</h3>
        <p>Prepared research cohort: 152 drugs, 390 cell lines and 52,120 drug–cell-line records with 1,031 input features.</p></article>
      <article className="panel"><ShieldCheck/><h3>Scientific limitations</h3>
        <p>This is a research prototype. Unseen-drug generalisation is currently weak. Predictions must not be used for patient treatment decisions.</p></article>
    </div>
    <article className="panel about-reference">
      <span className="eyebrow">SCIENTIFIC REFERENCE</span>
      <h3>Research foundation</h3>
      <p>Tang &amp; Gottlieb (2021), Explainable drug sensitivity prediction through cancer pathway enrichment, Scientific Reports.</p>
      <p className="muted">This project is an implementation inspired by the published methodology. Dataset and processing differences mean it should not be described as an exact reproduction.</p>
    </article>
  </div>;
}
