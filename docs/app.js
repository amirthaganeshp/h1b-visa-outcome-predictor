const MODEL_COLORS = ['#38bdf8', '#34d399', '#fbbf24', '#f472b6'];

const themeToggle = document.getElementById('themeToggle');
if (themeToggle) {
  themeToggle.addEventListener('click', () => {
    const cur = document.documentElement.getAttribute('data-theme') === 'light' ? 'dark' : 'light';
    document.documentElement.setAttribute('data-theme', cur);
    try { localStorage.setItem('theme', cur); } catch (e) {}
  });
}

function pct(val) {
  return `${(val * 100).toFixed(1)}%`;
}

function renderKPIs(data) {
  const s = data.summary;
  const top = data.benchmarks[0];
  const cards = [
    { val: s.total_filings.toLocaleString(), lbl: 'FY2019 H-1B Filings' },
    { val: pct(s.certification_rate), lbl: 'Certified Baseline Rate' },
    { val: top.roc_auc.toFixed(4), lbl: `Top ROC-AUC (${top.model.replace('Classifier', '')})` },
    { val: `${data.cv_splits}-Fold`, lbl: 'Leak-Free Stratified CV' },
  ];
  document.getElementById('kpiGrid').innerHTML = cards
    .map((c) => `<div class="kpi-card"><div class="kpi-val">${c.val}</div><div class="kpi-lbl">${c.lbl}</div></div>`)
    .join('');
}

function renderBenchmarks(data, activeIdx, onSelect) {
  const grid = document.getElementById('benchmarkGrid');
  grid.innerHTML = data.benchmarks
    .map((b, idx) => `
      <div class="bench-card ${idx === activeIdx ? 'active' : ''}" data-idx="${idx}">
        <div class="bench-name">
          <span>${b.model}</span>
          ${idx === 0 ? '<span class="badge">Top AUC</span>' : ''}
        </div>
        <div class="bench-metrics">
          <div><span>ROC-AUC</span><strong>${b.roc_auc.toFixed(4)}</strong></div>
          <div><span>PR-AUC</span><strong>${b.pr_auc.toFixed(4)}</strong></div>
          <div><span>F1 Score</span><strong>${b.f1.toFixed(4)}</strong></div>
          <div><span>Accuracy</span><strong>${pct(b.accuracy)}</strong></div>
        </div>
      </div>
    `)
    .join('');

  grid.querySelectorAll('.bench-card').forEach((card) => {
    card.addEventListener('click', () => onSelect(Number(card.dataset.idx)));
  });
}

function renderROC(benchmarks, activeIdx) {
  const w = 440;
  const h = 280;
  const pad = 34;
  const x = (fpr) => pad + fpr * (w - pad * 2);
  const y = (tpr) => h - pad - tpr * (h - pad * 2);

  const paths = benchmarks
    .map((b, idx) => {
      const d = b.roc_curve
        .map((pt, i) => `${i === 0 ? 'M' : 'L'}${x(pt.fpr).toFixed(1)},${y(pt.tpr).toFixed(1)}`)
        .join(' ');
      const opacity = idx === activeIdx ? 1 : 0.45;
      const strokeW = idx === activeIdx ? 3 : 1.75;
      return `<path d="${d}" fill="none" stroke="${MODEL_COLORS[idx % MODEL_COLORS.length]}" stroke-width="${strokeW}" opacity="${opacity}" />`;
    })
    .join('');

  const svg = `
    <svg viewBox="0 0 ${w} ${h}" role="img" aria-label="Out-of-fold ROC Curves">
      <line x1="${pad}" y1="${h - pad}" x2="${w - pad}" y2="${pad}" stroke="rgba(148,163,184,0.35)" stroke-dasharray="4 4" />
      <rect x="${pad}" y="${pad}" width="${w - pad * 2}" height="${h - pad * 2}" fill="none" stroke="rgba(148,163,184,0.28)" />
      ${paths}
      <text x="${w / 2}" y="${h - 8}" text-anchor="middle" fill="#94a3b8" font-size="11">False Positive Rate</text>
      <text x="12" y="${h / 2}" text-anchor="middle" transform="rotate(-90 12 ${h / 2})" fill="#94a3b8" font-size="11">True Positive Rate</text>
    </svg>
  `;

  const legend = benchmarks
    .map((b, idx) => `<span><i class="roc-dot" style="background:${MODEL_COLORS[idx % MODEL_COLORS.length]}"></i>${b.model.replace('Classifier', '')} (${b.roc_auc.toFixed(3)})</span>`)
    .join('');

  document.getElementById('rocChart').innerHTML = `${svg}<div class="roc-legend">${legend}</div>`;
}

function renderConfusionMatrix(bench) {
  const [[tn, fp], [fn, tp]] = bench.confusion_matrix;
  const total = tn + fp + fn + tp;
  document.getElementById('cmTitle').textContent = `2×2 Confusion Matrix — ${bench.model}`;
  document.getElementById('cmSubtitle').textContent = `Precision ${pct(bench.precision)} · Recall ${pct(bench.recall)} · F1 ${bench.f1.toFixed(4)}`;
  document.getElementById('confusionBox').innerHTML = `
    <div class="cm-grid">
      <div></div>
      <div class="cm-head">Pred: Denied (0)</div>
      <div class="cm-head">Pred: Certified (1)</div>

      <div class="cm-row-lbl">Actual: Denied (0)</div>
      <div class="cm-cell cm-good"><strong>${tn.toLocaleString()}</strong><span>True Negative (${pct(tn / total)})</span></div>
      <div class="cm-cell cm-bad"><strong>${fp.toLocaleString()}</strong><span>False Positive (${pct(fp / total)})</span></div>

      <div class="cm-row-lbl">Actual: Certified (1)</div>
      <div class="cm-cell cm-bad"><strong>${fn.toLocaleString()}</strong><span>False Negative (${pct(fn / total)})</span></div>
      <div class="cm-cell cm-good"><strong>${tp.toLocaleString()}</strong><span>True Positive (${pct(tp / total)})</span></div>
    </div>
  `;
}

function renderBarList(elId, rows, labelFn, valueFn, maxVal) {
  document.getElementById(elId).innerHTML = rows
    .map((r) => {
      const val = valueFn(r);
      const width = Math.max(2, Math.min(100, (val / maxVal) * 100));
      return `
        <div>
          <div class="bar-row-top">
            <span>${labelFn(r)}</span>
            <span>${pct(val)}</span>
          </div>
          <div class="bar-track"><div class="bar-fill" style="width:${width.toFixed(1)}%"></div></div>
        </div>
      `;
    })
    .join('');
}

function initSimulator(scorer) {
  const inputs = ['simWage', 'simSoc', 'simRegion', 'simNan', 'simLen', 'simFullTime', 'simAgent', 'simFortune', 'simDependent', 'simViolator'];
  const update = () => {
    const nanVal = Number(document.getElementById('simNan').value);
    const lenVal = Number(document.getElementById('simLen').value);
    document.getElementById('simNanVal').textContent = String(nanVal);
    document.getElementById('simLenVal').textContent = String(lenVal);

    const row = {
      CASE_SUBMITTED: 2,
      SOC_CODE: Number(document.getElementById('simSoc').value),
      FULL_TIME_POSITION: document.getElementById('simFullTime').checked ? 1 : 0,
      TOTAL_WORKER_POSITIONS: 0,
      AGENT_REPRESENTING_EMPLOYER: document.getElementById('simAgent').checked ? 1 : 0,
      'H-1B_DEPENDENT': document.getElementById('simDependent').checked ? 1 : 0,
      WILLFUL_VIOLATOR: document.getElementById('simViolator').checked ? 1 : 0,
      NumOfNaN: nanVal,
      PERIOD_OF_EMPLOYMENT_LENGTH: lenVal,
      Annual_Wage: Number(document.getElementById('simWage').value),
      Fortune: document.getElementById('simFortune').checked ? 1 : 0,
      EMPLOYER_REGION: Number(document.getElementById('simRegion').value),
    };

    let z = scorer.intercept;
    scorer.features.forEach((feat, i) => {
      const scaled = (row[feat] - scorer.means[i]) / (scorer.scales[i] || 1);
      z += scaled * scorer.coefficients[i];
    });
    const prob = 1 / (1 + Math.exp(-z));
    const cls = prob >= 0.7 ? '' : prob >= 0.5 ? 'risk' : 'low';
    const verdict = prob >= 0.5 ? 'Predicted Certified' : 'Predicted Denied';

    document.getElementById('simResult').innerHTML = `
      <div>
        <strong>${verdict}</strong>
        <div style="font-size:12.5px;color:var(--muted)">Logistic pipeline probability estimate for this petition profile</div>
      </div>
      <div class="sim-prob ${cls}">${pct(prob)}</div>
    `;
  };

  inputs.forEach((id) => document.getElementById(id).addEventListener('input', update));
  update();
}

async function boot() {
  const resp = await fetch('data/dashboard.json');
  const data = await resp.json();

  renderKPIs(data);

  let activeIdx = 0;
  const selectModel = (idx) => {
    activeIdx = idx;
    renderBenchmarks(data, activeIdx, selectModel);
    renderROC(data.benchmarks, activeIdx);
    renderConfusionMatrix(data.benchmarks[activeIdx]);
  };
  selectModel(0);

  const maxImp = Math.max(...data.feature_importances.map((f) => f.importance));
  renderBarList('importanceBars', data.feature_importances.slice(0, 8), (f) => f.label, (f) => f.importance, maxImp);

  const segRows = [
    ...data.summary.by_wage_tier.map((r) => ({ ...r, name: `Wage: ${r.label} (${r.total.toLocaleString()})` })),
    ...data.summary.by_fortune.map((r) => ({ ...r, name: `${r.label} (${r.total.toLocaleString()})` })),
    ...data.summary.by_h1b_dependent.map((r) => ({ ...r, name: `${r.label} (${r.total.toLocaleString()})` })),
    ...data.summary.by_agent.map((r) => ({ ...r, name: `${r.label} (${r.total.toLocaleString()})` })),
  ];
  renderBarList('segmentBars', segRows, (r) => r.name, (r) => r.certification_rate, 1);

  renderBarList(
    'socBars',
    data.summary.by_soc,
    (r) => `${r.label} (${r.total.toLocaleString()})`,
    (r) => r.certification_rate,
    1,
  );

  initSimulator(data.logistic_scorer);
}

boot();
