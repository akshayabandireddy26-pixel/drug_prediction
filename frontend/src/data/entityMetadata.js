const drugDatabase = {
  'A-366': {
    name: 'A-366',
    fullName: "5′-Methoxy-6′-[3-(1-pyrrolidinyl)propoxy]spiro[cyclobutane-1,3′-indol]-2′-amine",
    category: 'Experimental chemical probe',
    targets: 'EHMT2 (G9a) and EHMT1 (GLP)',
    mechanism: 'Histone methyltransferase inhibitor',
    purpose: 'Used in research to study epigenetic regulation and histone methylation.',
    status: 'Experimental compound — not an approved cancer medicine.'
  }
};

const cellLineDatabase = {
  SIDM00003: {
    name: 'M14',
    aliases: 'M14-MEL; UCLA-SO-M14; UCLA-SO-14',
    tissue: 'Skin',
    cancerType: 'Melanoma',
    detail: 'Amelanotic melanoma',
    cosmicId: '905975',
    ccleId: 'M14_SKIN',
    species: 'Homo sapiens (human)',
    msi: 'MSS',
    note: 'Dataset quality note: MDA-MB-435 and MDA-MB435S have been reported as cross-contaminated with M14.'
  }
};

export function getDrugInfo(code) {
  return drugDatabase[String(code || '').trim()] || {
    name: String(code || 'Unknown drug'),
    category: 'Drug record',
    status: 'Detailed chemical identity and mechanism have not yet been verified for this drug code.'
  };
}

export function getCellLineInfo(code) {
  return cellLineDatabase[String(code || '').trim()] || {
    name: String(code || 'Unknown cell line'),
    status: 'Detailed cell-line identity and cancer information have not yet been verified for this cell-line ID.'
  };
}
