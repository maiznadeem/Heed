// Distracted driver detector page. Everything on screen comes from the server's messages:
// hello (model, source, crop, last 60 s, last events), status, and per frame [state JSON + that frame's JPEG].
//
// Render mode (index.html?render): no WebSocket. `python -m ddd.render` drives the page through window.__render,
// handing it the recorded hello and, per output frame, the session frames due by then. Time is virtual: every timer
// below goes through `clock`, and all CSS transitions/animations are paused and set to the virtual time before each
// screenshot (syncAnimations). The drawing code is the same in both modes.
'use strict';

const PARAMS = new URLSearchParams(location.search);
const RENDER = PARAMS.has('render');
const DEBUG = PARAMS.has('debug') && PARAMS.get('debug') !== '0';   // ?debug=1 shows the model name and processing rate

/* ---------------- clock: real timers live, a virtual clock in render mode ---------------- */
const clock = RENDER ? (() => {
  let now = 0, seq = 0, queue = [];
  const add = (at, fn) => { queue.push({at, seq: seq++, fn}); };
  return {
    get now() { return now; },
    after: (ms, fn) => add(now + ms, fn),
    nextFrame: fn => add(now + 1e-6, fn),          // the next output frame
    advance(t) {                                   // run every timer due by t, in time order
      now = t;
      for (;;) {
        const due = queue.filter(q => q.at <= now).sort((a, b) => a.at - b.at || a.seq - b.seq)[0];
        if (!due) break;
        queue = queue.filter(q => q !== due);
        due.fn();
      }
    },
  };
})() : {after: (ms, fn) => setTimeout(fn, ms), nextFrame: fn => requestAnimationFrame(fn)};

// The class list (labels, short names, tones) comes from the server's hello. A tone picks the colour; the n-th "warn"
// class takes the n-th warn colour, so the State Farm ten keep their own colours.
const TONE = {ok: 'var(--safe)', phone: 'var(--phone)', idle: 'var(--idle)'};
const WARN = ['var(--radio)', 'var(--drink)', 'var(--reach)', 'var(--hair-c)', 'var(--passenger)'];
const tonesToColors = tones => { let w = 0; return tones.map(t => TONE[t] || WARN[w++ % WARN.length]); };
// State -1 is "Not sure". An alert-mode model (model JSON has alert_threshold) sits there whenever no alert is due, so
// there it reads "Watching"; only the words differ, the recorded state is -1 either way.
const NOT_SURE = -1, UNSURE_COLOR = 'var(--unsure)';
const unsureLabel = model => model && model.alert_threshold != null ? 'Watching' : 'Not sure';
const AGE_OPACITY = [1, .8, .62, .46, .32, .2];

const $ = id => document.getElementById(id);
const fmt = s => { s = Math.max(0, Math.floor(s)); return String(Math.floor(s / 60)).padStart(2, '0') + ':' + String(s % 60).padStart(2, '0'); };
// Every confidence on the page goes through here: two decimals, and never 1.00 (that would read as certainty).
const f2 = p => Math.min(p, .99).toFixed(2);

let labels = [], shorts = [], colors = [], windowSec = 60, logMax = 6, UNSURE_LABEL = 'Not sure';
const color = i => i === NOT_SURE ? UNSURE_COLOR : colors[i];
const label = i => i === NOT_SURE ? UNSURE_LABEL : labels[i];
const short = i => i === NOT_SURE ? UNSURE_LABEL : shorts[i];
// What is shown: with FUSE on (the state has a "fuse" block) FUSE's decision, its class (-1 = no alert) and where its alert
// came from, tagged by FUSE_TAG; without it the smoother's shown class, untagged, as before. ddd.core.display_alert is the
// same rule in Python, and ddd.render checks every drawn frame against it.
const FUSE_TAG = {app: 'app', student: 'temporal', yawn: 'yawn'};
const displayed = s => s.fuse ? {cls: s.fuse.name, tag: FUSE_TAG[s.fuse.source] || ''} : {cls: s.shown, tag: ''};

/* ---------------- class stack ---------------- */
function buildStack() {
  const st = $('stack'); st.textContent = '';
  st.style.setProperty('--rows', labels.length);
  labels.forEach((name, k) => {
    const d = document.createElement('div'); d.className = 'cls'; d.style.setProperty('--c', colors[k]);
    d.innerHTML = `<span class="n"></span><span class="p mono">0.00</span><div class="b"><i style="width:.5%"></i></div>`;
    d.querySelector('.n').textContent = name;
    st.appendChild(d);
  });
}

/* ---------------- footage canvas ---------------- */
const canvas = $('frame'), ctx = canvas.getContext('2d');
if (RENDER) { canvas.width = 1920 * devicePixelRatio; canvas.height = 1080 * devicePixelRatio; }
let sourceKey = null, needFade = true;
let cropFrac = null;   // the model's field of view as [left, right] fractions of the frame width; null = whole frame
function crossFadeFromCurrent() {
  const old = document.createElement('canvas'); old.width = canvas.width; old.height = canvas.height; old.className = 'old';
  old.getContext('2d').drawImage(canvas, 0, 0);
  $('footage').appendChild(old);
  clock.nextFrame(() => clock.nextFrame(() => { old.style.opacity = 0; }));
  clock.after(320, () => old.remove());
}
// Placement of a bw x bh picture on the W x H canvas -> {x, y, w, h, wide}. 16:9 or wider: cover fit (fills the frame,
// trims the sides). Narrower (square, portrait): contained at full height and centred, so nothing of the driver is cut
// off or blown up; the sides get a blurred backdrop (drawBackdrop).
function placement(bw, bh, W, H) {
  const wide = bw / bh >= 16 / 9 - 1e-3, s = wide ? Math.max(W / bw, H / bh) : H / bh;
  const w = bw * s, h = bh * s;
  return {x: (W - w) / 2, y: (H - h) / 2, w, h, wide};
}
const blurCanvas = document.createElement('canvas'); blurCanvas.width = 96; blurCanvas.height = 54;
const blurCtx = blurCanvas.getContext('2d');
function drawBackdrop(bmp, W, H) {   // the same frame, cover-fit, blurred and darkened: cheap (blur at 96 x 54, then upscale)
  const s = Math.max(96 / bmp.width, 54 / bmp.height) * 1.15, w = bmp.width * s, h = bmp.height * s;
  blurCtx.filter = 'blur(2.5px)';
  blurCtx.drawImage(bmp, (96 - w) / 2, (54 - h) / 2, w, h);
  ctx.imageSmoothingEnabled = true; ctx.imageSmoothingQuality = 'high';
  ctx.drawImage(blurCanvas, 0, 0, W, H);
  ctx.fillStyle = 'rgba(5,10,16,.42)'; ctx.fillRect(0, 0, W, H);
}
function drawFrame(bmp) {
  if (needFade) { crossFadeFromCurrent(); needFade = false; }
  const W = canvas.width, H = canvas.height, {x, y, w, h, wide} = placement(bmp.width, bmp.height, W, H);
  if (wide) ctx.drawImage(bmp, x, y, w, h);
  else {   // the picture floats on its backdrop with a soft shadow, not a hard pillarbox edge
    drawBackdrop(bmp, W, H);
    ctx.save(); ctx.shadowColor = 'rgba(0,0,0,.6)'; ctx.shadowBlur = 48 * W / 1920;
    ctx.drawImage(bmp, x, y, w, h);
    ctx.restore();
  }
  if (cropFrac) {   // quietly dim what the model does not see; a hairline marks the edge of its view
    const l = Math.max(0, x), r = Math.min(W, x + w), a = x + cropFrac[0] * w, b = x + cropFrac[1] * w, px = W / 1920;
    const top = Math.max(0, y), ht = Math.min(H, y + h) - top;
    ctx.fillStyle = 'rgba(0,0,0,.12)';
    if (a > l) ctx.fillRect(l, top, a - l, ht);
    if (b < r) ctx.fillRect(b, top, r - b, ht);
    ctx.fillStyle = 'rgba(255,255,255,.14)';
    if (a > l) ctx.fillRect(Math.round(a), top, px, ht);
    if (b < r) ctx.fillRect(Math.round(b) - px, top, px, ht);
  }
}

/* ---------------- hero ---------------- */
function swapText(container, text) {
  const old = container.querySelector('.item:not(.out)');
  const n = document.createElement('div'); n.className = 'item' + (old ? ' in' : ''); n.textContent = text; container.appendChild(n);
  if (old) { old.classList.add('out'); clock.after(210, () => old.remove()); }
}

/* ---------------- log ---------------- */
let events = [];   // newest first, at most logMax
function logRow(ev, animate) {
  const r = document.createElement('div');
  r.className = 'row glass' + ('source' in ev ? ' fuse' : '') + (animate ? ' enter' : '');
  r.addEventListener('animationend', () => r.classList.remove('enter'));
  r.innerHTML = `<span class="mono"></span><span class="dot"></span><span></span><span class="mono r"></span>`;
  r.children[0].textContent = fmt(ev.t);
  r.children[1].style.setProperty('--c', color(ev.class));
  r.children[2].textContent = label(ev.class);
  // a FUSE change carries its source's tag; records made before "p" existed only have conf
  r.children[3].textContent = 'source' in ev ? FUSE_TAG[ev.source] || '' : f2(ev.p ?? ev.conf);
  return r;
}
function ageLog() {   // brightness strictly follows age; only the newest row may still be entering
  [...$('log').children].forEach((r, k) => {
    r.style.opacity = AGE_OPACITY[k] ?? 0;
    if (k > 0) r.classList.remove('enter');
  });
}
function rebuildLog() {
  const log = $('log'); log.textContent = '';
  events.forEach(ev => log.appendChild(logRow(ev, false)));
  ageLog();
}
function pushEvent(ev) {
  events.unshift(ev); events.length = Math.min(events.length, logMax);
  const log = $('log'); log.prepend(logRow(ev, true));
  while (log.children.length > logMax) log.lastElementChild.remove();
  ageLog();
}

/* ---------------- ribbon (timeline) ---------------- */
const ribbon = $('ribbon'), ticks = $('ticks');
let history = [];   // [{t0, cls}] built only from server messages
let segEls = new Map(), tickEls = new Map();
function resetRibbon() { ribbon.textContent = ''; ticks.textContent = ''; segEls = new Map(); tickEls = new Map(); }
function drawRibbon(now) {
  const W = ribbon.clientWidth, pps = W / windowSec, from = now - windowSec;
  history.forEach((s, k) => {
    const end = k < history.length - 1 ? history[k + 1].t0 : now;
    let el = segEls.get(s);
    if (end < from) { if (el) { el.remove(); segEls.delete(s); } return; }
    if (!el) {
      el = document.createElement('div'); el.className = 'seg' + (s.cls === NOT_SURE ? ' unsure' : '');
      el.style.setProperty('--c', color(s.cls)); el.innerHTML = '<span></span>'; ribbon.appendChild(el); segEls.set(s, el);
    }
    const x0 = (s.t0 - from) * pps, x1 = (end - from) * pps;
    el.style.left = x0 + 'px'; el.style.width = Math.max(0, x1 - x0) + 'px';
    const vis = x1 - Math.max(0, x0), full = label(s.cls), sh = short(s.cls);
    const txt = vis > full.length * 7.6 + 24 ? full : vis > sh.length * 7.6 + 24 ? sh : '';
    if (el.firstChild.textContent !== txt) el.firstChild.textContent = txt;
    el.firstChild.style.marginLeft = Math.max(0, -x0) + 'px';
  });
  while (history.length > 2 && history[1].t0 < from - 5) { const s = history.shift(); const el = segEls.get(s); if (el) { el.remove(); segEls.delete(s); } }
  const seen = new Set();
  const step = windowSec <= 30 ? 5 : 10;   // a short strip gets a mark every 5 s
  for (let t = Math.ceil(from / step) * step; t <= now; t += step) {
    if (t < 0) continue;
    seen.add(t);
    let e = tickEls.get(t);
    if (!e) {
      const i = document.createElement('i'), s = document.createElement('span'); s.className = 'mono'; s.textContent = fmt(t);
      ticks.append(i, s); e = [i, s]; tickEls.set(t, e);
    }
    const x = (t - from) * pps; e[0].style.left = x + 'px'; e[1].style.left = x + 'px';
    e[1].style.opacity = (x < 24 || x > W - 40) ? 0 : 1;
  }
  tickEls.forEach((e, t) => { if (!seen.has(t)) { e.forEach(n => n.remove()); tickEls.delete(t); } });
}

/* ---------------- one frame's state -> screen ---------------- */
let shownCls = null, live = false, status = 'running', fpsText = '';
const stackEls = () => [...$('stack').children];
function applyState(s) {
  const {cls: i, tag} = displayed(s), fuse = s.fuse;
  if (fuse) {   // FUSE's changes make the log and the strip (as ddd.server.Hub.track keeps them); the smoother's are the app's alone
    pendingEvents.length = 0;
    if (history.length && history[history.length - 1].cls !== i) {
      history.push({t0: s.t, cls: i});
      if (!(events.length && s.t <= events[0].t)) pushEvent({t: s.t, class: i, source: fuse.source});
    }
  } else for (const ev of pendingEvents.splice(0)) {
    if (events.length && ev.t <= events[0].t) continue;   // already in the hello snapshot
    if (!history.length || history[history.length - 1].cls !== ev.class) history.push({t0: ev.t, cls: ev.class});
    pushEvent(ev);
  }
  if (!history.length) history.push({t0: fuse ? s.t : s.since_t, cls: i});

  fpsText = s.fps.toFixed(1) + ' fps';
  renderPill();
  $('clock').textContent = fmt(s.t);

  const c = color(i);
  if ($('tag').textContent !== tag) { $('tag').textContent = tag; $('tag').hidden = !tag; }
  if (shownCls !== i) {
    shownCls = i;
    swapText($('name'), label(i));
    $('sinceDot').style.setProperty('--c', c);
    $('fill').style.setProperty('--c', c);
    stackEls().forEach((el, k) => el.classList.toggle('on', k === i));
  }
  $('since').textContent = fmt(fuse ? history[history.length - 1].t0 : s.since_t);
  // The big number is the shown class's own probability, the same value as its row in the list. (shown_conf, the
  // share that set the state in alert mode, stays in the record.) A FUSE alert raised by the temporal student alone shows
  // the student's score s instead, the number that raised it.
  // While watching (not sure yet) no number is shown: a confident-looking value under "Watching" reads as a contradiction.
  const big = i === NOT_SURE ? null : fuse && fuse.source === 'student' ? fuse.s : s.probs[i];
  $('num').textContent = big === null ? '–' : f2(big);
  $('fill').style.width = (big === null ? 0 : big * 100) + '%';
  stackEls().forEach((el, k) => {
    el.querySelector('i').style.width = Math.max(.5, s.probs[k] * 100) + '%';
    el.querySelector('.p').textContent = f2(s.probs[k]);
  });
  drawRibbon(s.t);

  // for verification: the state of the frame that is on the canvas right now
  const st = $('stage').dataset; st.i = s.i; st.t = s.t; st.srcFrame = s.src_frame; st.shown = s.shown; st.shownConf = s.shown_conf;
  window.__ddd = {drawn: s, shownText: $('num').textContent, cls: i, tag};
}

// The header says "Heed | <file>"; a word appears only when the feed is not running. The model and the processing rate
// are not on screen (?debug=1 shows them); they stay in the pill's tooltip.
let modelText = '';
function renderPill() {
  const word = !live ? 'Disconnected' : status === 'paused' ? 'Paused' : status === 'ended' ? 'Ended' : status === 'error' ? 'Error' : '';
  $('word').textContent = word;
  $('word').hidden = $('wordSep').hidden = !word;
  $('fps').textContent = fpsText;
  $('pill').title = [modelText, fpsText && 'processing ' + fpsText].filter(Boolean).join(' · ');
  $('pill').classList.toggle('idle', !live || status !== 'running');
  $('stage').classList.toggle('stale', !live);
}

/* ---------------- transport ---------------- */
let ws = null, pending = null, busy = false, retry = 500;
const pendingEvents = [];

function onHello(h) {
  labels = h.labels; shorts = h.short; colors = tonesToColors(h.tones); logMax = h.config.log_events;
  // ?window=20 shortens the strip, so a short film clip starts on a full strip; the label always says what it holds
  windowSec = Number(new URLSearchParams(location.search).get('window')) || h.config.timeline_seconds;
  $('stripLabel').textContent = `Last ${windowSec} seconds`;
  const key = h.source.name + '|' + h.model.model;
  if (key !== sourceKey) { needFade = !(RENDER && sourceKey === null); sourceKey = key; }   // a film starts on the picture
  // ?label=Live (or any word) shows that word in place of the source file name, for film recordings
  $('src').textContent = new URLSearchParams(location.search).get('label') || h.source.name;
  modelText = h.model.display_name ? `${h.model.display_name} (${h.model.model})` : h.model.model;
  $('model').textContent = modelText;
  $('debug').hidden = !DEBUG;
  $('standin').hidden = !h.standin;
  UNSURE_LABEL = unsureLabel(h.model);
  const c = h.crop;
  cropFrac = c && c.cropped ? [c.rect[0] / c.source_size[0], (c.rect[0] + c.rect[2]) / c.source_size[0]] : null;
  status = h.status;
  buildStack(); shownCls = null;
  history = h.timeline.map(([t0, cls]) => ({t0, cls}));
  resetRibbon();
  events = h.events.slice(-logMax).reverse();
  rebuildLog();
  pendingEvents.length = 0; pending = null;
  fpsText = '';
  renderPill();
  if (h.last_t != null) { $('clock').textContent = fmt(h.last_t); drawRibbon(h.last_t); }
}

async function pump() {
  if (busy) return;
  busy = true;
  try {
    while (pending) {
      const p = pending; pending = null;
      const bmp = await createImageBitmap(p.blob);
      await new Promise(r => clock.nextFrame(r));
      drawFrame(bmp); applyState(p.state);   // the picture and its numbers land in the same paint
      bmp.close();
    }
  } finally { busy = false; }
}

function onFrame(buf) {
  const n = new DataView(buf).getUint32(0);
  const state = JSON.parse(new TextDecoder().decode(new Uint8Array(buf, 4, n)));
  if (state.event) pendingEvents.push(state.event);   // never lost even if this picture is skipped for a newer one
  pending = {state, blob: new Blob([new Uint8Array(buf, 4 + n)], {type: 'image/jpeg'})};
  pump();
}

function connect() {
  ws = new WebSocket(`ws://${location.host}/ws`);
  ws.binaryType = 'arraybuffer';
  ws.onopen = () => { live = true; retry = 500; };
  ws.onmessage = m => {
    if (typeof m.data !== 'string') return onFrame(m.data);
    const msg = JSON.parse(m.data);
    if (msg.type === 'hello') onHello(msg);
    else if (msg.type === 'status') { status = msg.status; renderPill(); }
  };
  ws.onclose = () => {
    live = false; pending = null; renderPill();
    setTimeout(connect, retry); retry = Math.min(retry * 2, 4000);
  };
}

/* ---------------- stage, keys ---------------- */
function fit() { const k = Math.min(innerWidth / 1920, innerHeight / 1080); $('stage').style.transform = `translate(-50%,-50%) scale(${k})`; }
addEventListener('resize', fit); fit();
addEventListener('keydown', e => {
  if (e.code === 'Space') { e.preventDefault(); if (ws && ws.readyState === 1) ws.send(JSON.stringify({cmd: 'pause'})); }
  else if (e.code === 'KeyF') { document.fullscreenElement ? document.exitFullscreen() : document.documentElement.requestFullscreen(); }
});
renderPill();
if (!RENDER) connect();

/* ---------------- render mode: driven by python -m ddd.render over the DevTools protocol ---------------- */
if (RENDER) {
  document.body.classList.add('render');
  const started = new WeakMap();   // Animation -> virtual time it began
  function syncAnimations() {
    for (const a of document.getAnimations()) {
      if (!started.has(a)) started.set(a, clock.now);
      const el = clock.now - started.get(a), end = a.effect.getComputedTiming().endTime;
      a.pause();
      if (el >= end) a.finish(); else a.currentTime = el;
    }
  }
  window.__render = {
    init(hello) { live = true; onHello(hello); syncAnimations(); return true; },
    // t: virtual ms of this output frame; states: session frames due since the last step, oldest first;
    // jpeg: base64 picture of the newest of them (null when none is due)
    async step(t, states, jpeg) {
      clock.advance(t);
      for (const s of states) if (s.event) pendingEvents.push(s.event);
      if (states.length) {
        const bytes = Uint8Array.from(atob(jpeg), ch => ch.charCodeAt(0));
        const bmp = await createImageBitmap(new Blob([bytes], {type: 'image/jpeg'}));
        drawFrame(bmp); applyState(states[states.length - 1]);
        bmp.close();
      }
      syncAnimations();
      const d = window.__ddd && window.__ddd.drawn;
      const out = {i: d ? d.i : null, src_frame: d ? d.src_frame : null, t: d ? d.t : null, shown: d ? d.shown : null,
                   shown_conf: d ? d.shown_conf : null, num: $('num').textContent,
                   name: ($('name').querySelector('.item:not(.out)') || {}).textContent || null, animations: document.getAnimations().length};
      // with FUSE: the class drawn and the tag on screen (empty when hidden), for ddd.render to check against display_alert
      if (d && d.fuse) out.fuse = {cls: window.__ddd.cls, tag: $('tag').hidden ? '' : $('tag').textContent};
      return out;
    },
  };
}
