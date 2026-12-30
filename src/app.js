// Page wiring. All numeric work happens in the worker; this file only draws.

const worker = new Worker('./src/worker.js', { type: 'module' });

const $ = (sel, root = document) => root.querySelector(sel);
const $$ = (sel, root = document) => Array.from(root.querySelectorAll(sel));

const state = {
  ready: false,
  params: 0,
  vocab: 0,
  source: 'checkpoint',
  training: false,
  losses: [],
  steps: 0,
  lastAttn: null,
  head: 0,
  batch: 4,
  target: null, // 'hero' | 'panel' — which box the stream goes into
  generating: false,
};

const escapeHtml = (s) => String(s).replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
const fmt = (n, digits = 0) => Number(n).toLocaleString('en-US', { minimumFractionDigits: digits, maximumFractionDigits: digits });

function setStatus(text, warn = false) {
  $('#status').innerHTML = `<span class="dot${warn ? ' warn' : ''}"></span>${text}`;
}

/* ---------- scroll reveal ---------- */

const io = new IntersectionObserver((entries) => {
  for (const e of entries) if (e.isIntersecting) { e.target.classList.add('in'); io.unobserve(e.target); }
}, { rootMargin: '0px 0px -8% 0px' });
$$('.reveal').forEach((el) => io.observe(el));

/* ---------- generation ---------- */

function requestGeneration({ prompt, temp, topK, max, target }) {
  if (!state.ready || state.generating) return;
  state.generating = true;
  state.target = target;
  if (target === 'hero') {
    $('#hero-text').textContent = '';
  } else {
    $('#gen-stream').textContent = '';
    $('#gen-echo').textContent = prompt;
    $('#gen-btn').disabled = true;
    $('#gen-meta').textContent = 'sampling';
  }
  worker.postMessage({ type: 'generate', prompt, temp, topK, max, target });
}

function appendToken(target, ch) {
  if (target === 'hero') {
    const el = $('#hero-text');
    el.textContent += ch;
    const caret = document.createElement('span');
    caret.className = 'caret';
    el.appendChild(caret);
  } else {
    $('#gen-stream').textContent += ch;
  }
}

/* ---------- loss chart ---------- */

function drawLoss() {
  const canvas = $('#loss-chart');
  const dpr = window.devicePixelRatio || 1;
  const w = canvas.clientWidth, h = canvas.clientHeight;
  if (!w || !h) return;
  if (canvas.width !== Math.floor(w * dpr) || canvas.height !== Math.floor(h * dpr)) {
    canvas.width = Math.floor(w * dpr);
    canvas.height = Math.floor(h * dpr);
  }
  const ctx = canvas.getContext('2d');
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, w, h);
  const losses = state.losses;
  const padL = 34, padR = 12, padT = 14, padB = 10;
  const plotW = w - padL - padR, plotH = h - padT - padB;
  const yMax = 5.0, yMin = 1.0;
  ctx.font = '10px "IBM Plex Mono", monospace';
  for (let v = 2; v <= 4; v++) {
    const y = padT + plotH * (1 - (v - yMin) / (yMax - yMin));
    ctx.strokeStyle = 'rgba(25,23,19,0.09)';
    ctx.beginPath(); ctx.moveTo(padL, y); ctx.lineTo(w - padR, y); ctx.stroke();
    ctx.fillStyle = '#857e70';
    ctx.fillText(v.toFixed(0), 10, y + 3);
  }
  if (losses.length < 2) {
    ctx.fillStyle = '#857e70';
    ctx.fillText('no steps yet', padL + 10, padT + plotH / 2);
    return;
  }
  const xOf = (i) => padL + plotW * (i / Math.max(1, losses.length - 1));
  const yOf = (v) => padT + plotH * (1 - (Math.min(yMax, Math.max(yMin, v)) - yMin) / (yMax - yMin));
  const grad = ctx.createLinearGradient(0, padT, 0, padT + plotH);
  grad.addColorStop(0, 'rgba(184,64,26,0.18)');
  grad.addColorStop(1, 'rgba(184,64,26,0.01)');
  ctx.beginPath();
  ctx.moveTo(xOf(0), yOf(losses[0]));
  for (let i = 1; i < losses.length; i++) ctx.lineTo(xOf(i), yOf(losses[i]));
  const lastX = xOf(losses.length - 1);
  ctx.lineTo(lastX, padT + plotH);
  ctx.lineTo(xOf(0), padT + plotH);
  ctx.closePath();
  ctx.fillStyle = grad;
  ctx.fill();
  ctx.beginPath();
  ctx.moveTo(xOf(0), yOf(losses[0]));
  for (let i = 1; i < losses.length; i++) ctx.lineTo(xOf(i), yOf(losses[i]));
  ctx.strokeStyle = '#b8401a';
  ctx.lineWidth = 1.6;
  ctx.stroke();
  ctx.beginPath();
  ctx.arc(lastX, yOf(losses[losses.length - 1]), 2.6, 0, Math.PI * 2);
  ctx.fillStyle = '#b8401a';
  ctx.fill();
  $('#axis-end').textContent = `step ${fmt(losses.length)}`;
}

function setMetric(id, value, sub = '') {
  document.getElementById(id).innerHTML = `${value}${sub ? `<small>${sub}</small>` : ''}`;
}

/* ---------- attention ---------- */

function drawAttention() {
  const attn = state.lastAttn;
  const canvas = $('#attn-canvas');
  if (!attn || !canvas) return;
  const dpr = window.devicePixelRatio || 1;
  const size = Math.max(220, Math.min(canvas.clientWidth, 520));
  canvas.style.height = size + 'px';
  canvas.width = Math.floor(size * dpr);
  canvas.height = Math.floor(size * dpr);
  const ctx = canvas.getContext('2d');
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, size, size);
  const T = attn.T;
  const cell = size / T;
  const head = Math.min(state.head, (attn.nHead || 1) - 1);
  for (let r = 0; r < T; r++) {
    let rowMax = 1e-6;
    for (let c = 0; c <= r; c++) rowMax = Math.max(rowMax, attn.probs[(head * T + r) * T + c] || 0);
    for (let c = 0; c < T; c++) {
      const p = attn.probs[(head * T + r) * T + c] || 0;
      const t = c <= r ? Math.min(1, Math.pow(p / rowMax, 1.35)) : 0;
      const rr = Math.round(244 + (184 - 244) * t);
      const gg = Math.round(239 + (64 - 239) * t);
      const bb = Math.round(229 + (26 - 229) * t);
      ctx.fillStyle = c <= r ? `rgb(${rr},${gg},${bb})` : 'rgba(25,23,19,0.035)';
      ctx.fillRect(c * cell, r * cell, Math.ceil(cell) + 0.4, Math.ceil(cell) + 0.4);
    }
  }
  canvas.dataset.cell = String(cell);
  canvas.dataset.t = String(T);
}

function renderTokens() {
  const attn = state.lastAttn;
  const el = $('#attn-tokens');
  if (!attn) return;
  el.innerHTML = attn.tokens.map((t, i) => {
    const ch = t === '\n\n' ? '¶' : escapeHtml(t);
    return `<b title="position ${i}">${ch}</b>`;
  }).join('');
}

function renderNext() {
  const attn = state.lastAttn;
  const el = $('#next-list');
  if (!attn) return;
  el.innerHTML = attn.next.map(({ ch, p }) => {
    const label = ch === '\n' ? '⏎' : ch === ' ' ? 'space' : escapeHtml(ch);
    return `<div class="next-row"><span class="next-ch">${label}</span><span class="next-bar"><i style="width:${Math.max(1.5, p * 100).toFixed(1)}%"></i></span><span class="next-p">${(p * 100).toFixed(1)}%</span></div>`;
  }).join('');
}

function requestAttention() {
  if (!state.ready) return;
  worker.postMessage({ type: 'attention', text: $('#attn-text').value, head: state.head });
}

/* ---------- training ---------- */

function startTraining() {
  if (!state.ready || state.training) return;
  state.losses = [];
  state.steps = 0;
  state.training = true;
  $('#train-btn').disabled = true;
  $('#stop-btn').disabled = false;
  $('#train-sample').textContent = 'waiting for the first hundred steps…';
  setStatus('training', true);
  worker.postMessage({
    type: 'train',
    cfgName: $('#cfg').value,
    steps: Number($('#steps').value),
    batch: Number($('#batch').value),
    lr: Number($('#lr').value),
  });
}

/* ---------- worker ---------- */

worker.onmessage = (ev) => {
  const msg = ev.data;
  switch (msg.type) {
    case 'ready':
      state.ready = true;
      state.params = msg.params;
      state.vocab = msg.vocab;
      state.source = msg.source;
      setStatus(msg.source === 'checkpoint' ? 'weights loaded' : 'no checkpoint, fresh model', msg.source !== 'checkpoint');
      $('#stat-params').textContent = fmt(msg.params);
      $('#stat-vocab').textContent = String(msg.vocab);
      $('#stat-ctx').textContent = String(msg.config.ctx);
      const tp = document.getElementById('train-params');
      if (tp) tp.textContent = fmt(msg.params);
      const v1 = document.getElementById('train-vocab');
      const v2 = document.getElementById('train-vocab2');
      if (v1) v1.textContent = String(msg.vocab);
      if (v2) v2.textContent = String(msg.vocab);
      $('#gen-btn').disabled = false;
      $('#train-btn').disabled = false;
      if (msg.trainedStep) {
        const caption = document.getElementById('hero-caption');
        if (caption) {
          caption.textContent = `sampled at loss ${Number(msg.trainedLoss).toFixed(2)} after ${fmt(msg.trainedStep)} steps: the grammar and punctuation are Austen's, the meaning drifts after a clause or two. Start a longer run below.`;
        }
        const chars = msg.trainedChars ? `${fmt(msg.trainedChars)}-character` : '';
        $('#trained-note').textContent =
          `The shipped weights: ${fmt(msg.trainedStep)} steps, final loss ${Number(msg.trainedLoss).toFixed(3)}, trained on this page's ${chars} corpus on one laptop core.`;
      }
      requestGeneration({ prompt: 'It is a truth universally acknowledged', temp: 0.78, topK: 40, max: 96, target: 'hero' });
      requestAttention();
      break;
    case 'token':
      appendToken(msg.target, msg.ch);
      break;
    case 'gen-done':
      state.generating = false;
      if (msg.target === 'panel') {
        $('#gen-btn').disabled = false;
        $('#gen-meta').textContent = `${fmt(msg.tokens)} chars in ${(msg.ms / 1000).toFixed(1)}s`;
      }
      break;
    case 'train-start':
      state.params = msg.params;
      state.config = msg.config;
      state.batch = Number($('#batch').value) || 4;
      $('#stat-params').textContent = fmt(msg.params);
      $('#train-params').textContent = fmt(msg.params);
      break;
    case 'step':
      state.steps = msg.step;
      state.losses.push(msg.loss);
      if (state.losses.length > 4000) state.losses.shift();
      setMetric('m-step', fmt(msg.step));
      setMetric('m-loss', msg.loss.toFixed(3));
      setMetric('m-speed', fmt(msg.msPerStep, 0), 'ms');
      // forward + backward is about 6 FLOPs per parameter per token
      const tokens = state.batch * (state.config ? state.config.ctx : 48);
      setMetric('m-tps', fmt((6 * state.params * tokens) / (msg.msPerStep / 1000) / 1e6, 0), 'MFLOP/s');
      drawLoss();
      break;
    case 'sample':
      $('#train-sample').textContent = msg.text;
      requestAttention();
      break;
    case 'train-done':
      state.training = false;
      $('#train-btn').disabled = false;
      $('#stop-btn').disabled = true;
      setStatus('idle', false);
      requestAttention();
      break;
    case 'attn': {
      state.lastAttn = msg;
      $('#head-count').textContent = String(msg.nHead);
      const sel = $('#head');
      if (sel.options.length !== msg.nHead) {
        sel.innerHTML = Array.from({ length: msg.nHead }, (_, i) => `<option value="${i}">head ${i}</option>`).join('');
        sel.value = String(state.head);
      }
      drawAttention();
      renderTokens();
      renderNext();
      break;
    }
    case 'error':
      setStatus('worker error', true);
      console.error(msg.message);
      break;
    default:
      break;
  }
};

/* ---------- events ---------- */

window.addEventListener('load', () => {
  $('#gen-btn').addEventListener('click', () => {
    requestGeneration({
      prompt: $('#gen-prompt').value,
      temp: Number($('#temp').value),
      topK: Number($('#topk').value),
      max: 220,
      target: 'panel',
    });
  });
  $('#gen-prompt').addEventListener('keydown', (e) => { if (e.key === 'Enter') $('#gen-btn').click(); });
  $('#temp').addEventListener('input', (e) => { $('#temp-val').textContent = Number(e.target.value).toFixed(2); });
  $('#topk').addEventListener('input', (e) => { $('#topk-val').textContent = e.target.value; });
  $('#train-btn').addEventListener('click', startTraining);
  $('#stop-btn').addEventListener('click', () => worker.postMessage({ type: 'stop' }));
  $('#attn-text').addEventListener('change', requestAttention);
  $('#head').addEventListener('change', (e) => { state.head = Number(e.target.value); requestAttention(); });
  window.addEventListener('resize', () => { drawLoss(); drawAttention(); });
  drawLoss();
  worker.postMessage({ type: 'init' });
});
