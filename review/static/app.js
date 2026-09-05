"use strict";

const ANNOTATOR_KEY = "negation_review_annotator";
const PALETTE = ["#2563eb", "#dc2626", "#16a34a", "#d97706", "#9333ea", "#0d9488"];

const $ = (sel) => document.querySelector(sel);

async function api(path, options) {
  const res = await fetch(path, options);
  const body = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(body.error || `request failed (${res.status})`);
  return body;
}

// ---------- login ----------

function annotatorName() {
  return localStorage.getItem(ANNOTATOR_KEY) || "";
}

// Who's on which track — fetched once at boot, used both for the login
// buttons and to hide/route around tracks a given person doesn't do at all
// (e.g. a transcript-only annotator has nothing in the sentences queue).
let ROLES = { all: [], negation: [], transcript: [] };

async function boot() {
  ROLES = await api("/api/annotators");
  const name = annotatorName();
  if (name) {
    showMain(name);
    return;
  }
  const box = $("#annotator-buttons");
  box.innerHTML = "";
  for (const n of ROLES.all) {
    const b = document.createElement("button");
    b.textContent = n;
    b.onclick = () => {
      localStorage.setItem(ANNOTATOR_KEY, n);
      showMain(n);
    };
    box.appendChild(b);
  }
}

function showMain(name) {
  $("#login").classList.add("hidden");
  $("#main").classList.remove("hidden");
  $("#whoami").textContent = `Signed in as ${name}`;

  const doesNegation = ROLES.negation.includes(name);
  const doesTranscript = ROLES.transcript.includes(name);
  $('header nav button[data-view="sentences"]').classList.toggle("hidden", !doesNegation);
  $('header nav button[data-view="transcript"]').classList.toggle("hidden", !doesTranscript);

  const startView = doesNegation ? "sentences" : "transcript";
  for (const b of document.querySelectorAll("header nav button[data-view]")) {
    b.classList.toggle("active", b.dataset.view === startView);
  }
  $("#view-sentences").classList.toggle("hidden", startView !== "sentences");
  $("#view-transcript").classList.toggle("hidden", startView !== "transcript");
  $("#view-progress").classList.add("hidden");

  if (startView === "sentences") loadNextSentence();
  else loadDocList();
}

$("#switch-user").onclick = () => {
  localStorage.removeItem(ANNOTATOR_KEY);
  location.reload();
};

// ---------- nav ----------

for (const btn of document.querySelectorAll("header nav button[data-view]")) {
  btn.onclick = () => {
    for (const b of document.querySelectorAll("header nav button[data-view]")) {
      b.classList.toggle("active", b === btn);
    }
    const view = btn.dataset.view;
    $("#view-sentences").classList.toggle("hidden", view !== "sentences");
    $("#view-transcript").classList.toggle("hidden", view !== "transcript");
    $("#view-progress").classList.toggle("hidden", view !== "progress");
    if (view === "transcript") loadDocList();
    if (view === "progress") loadProgress();
  };
}

// ================= sentences: negation cue/scope, text only =================
//
// Click a word for the active negation's cue, click another for its scope —
// an arrow is drawn from cue to scope. `pickMode` governs what the *next*
// click assigns; it auto-advances cue -> scope after the first cue word (the
// common case), but stays manually switchable so a multi-word cue or a
// second scope word is just another click. Scope membership is NOT
// exclusive: the same word can be scope of several groups at once (e.g. two
// coordinated cues sharing one scope) — only cue membership is exclusive.
//
// A plain click marks the *whole* word. Dragging across part of a word (like
// selecting text) marks just that character range instead, so a cue/scope
// can be a sub-word span (e.g. just the "un-" prefix). Each group's cue/scope
// is therefore Map<wordIndex, {start, end}> (character offsets into that
// word's text), not a plain Set — a whole-word mark is just {start: 0, end:
// word.text.length}.

let current = null;      // the sentence payload currently shown
let groups = [];         // [{cue: Map<int,{start,end}>, scope: Map<int,{start,end}>}]
let activeGroup = 0;
let pickMode = "cue";    // "cue" | "scope" — what the next word click/selection assigns
let skipped = [];        // sentence ids skipped this session

async function loadNextSentence() {
  skipped = [];
  const data = await api(`/api/queue?annotator=${encodeURIComponent(annotatorName())}&skip=`);
  renderSentence(data);
}

async function skipCurrent() {
  if (current) skipped.push(current.id);
  const data = await api(`/api/queue?annotator=${encodeURIComponent(annotatorName())}&skip=${skipped.join(",")}`);
  renderSentence(data);
}

function renderSentence(data) {
  const { done, summary, remaining, sentence } = data;

  if (done) {
    current = null;
    $("#done-banner").textContent = `Nothing left in your queue (${summary.done} / ${summary.assigned} done). 🎉`;
    $("#done-banner").classList.remove("hidden");
    $("#sentence-panel").classList.add("hidden");
    return;
  }
  $("#done-banner").classList.add("hidden");
  $("#sentence-panel").classList.remove("hidden");

  current = sentence;
  groups = (sentence.groups.length ? sentence.groups : [{ cue: [], scope: [] }]).map((g) => ({
    cue: new Map((g.cue || []).map((e) => [e.i, { start: e.start, end: e.end }])),
    scope: new Map((g.scope || []).map((e) => [e.i, { start: e.start, end: e.end }])),
  }));
  activeGroup = 0;
  pickMode = "cue";

  $("#sent-title").textContent = `${sentence.role} — sentence ${sentence.sent_idx}`;
  $("#sent-progress").textContent = `${summary.done} / ${summary.assigned} done — ${remaining} left`;

  $("#garbled").checked = sentence.garbled;
  $("#note").value = sentence.note || "";

  renderWords();
  renderTabs();
  renderPickMode();
}

function ensureActiveGroup() {
  if (groups.length === 0) {
    groups.push({ cue: new Map(), scope: new Map() });
    activeGroup = 0;
  }
  return groups[activeGroup];
}

// A plain click (no drag) toggles the WHOLE word: present (any range) -> gone,
// absent -> the full word. Cue is exclusive (stealing from other groups);
// scope is not.
function applyWholeWordToggle(w) {
  const g = ensureActiveGroup();
  const full = { start: 0, end: w.text.length };
  if (pickMode === "cue") {
    const wasActiveCue = g.cue.has(w.i);
    for (const og of groups) og.cue.delete(w.i);
    if (!wasActiveCue) {
      g.cue.set(w.i, full);
      pickMode = "scope"; // first cue word picked -> next click assigns scope
    }
  } else {
    if (g.cue.has(w.i)) return; // can't be both cue and scope of its own group
    if (g.scope.has(w.i)) g.scope.delete(w.i);
    else g.scope.set(w.i, full);
  }
}

// A drag-selected sub-range always SETS (adds or replaces) that exact range
// for the active group — dragging is "I mean precisely this", not a toggle.
function applyWordRange(w, range) {
  const g = ensureActiveGroup();
  if (pickMode === "cue") {
    const hadCue = g.cue.size > 0;
    for (const og of groups) og.cue.delete(w.i);
    g.cue.set(w.i, range);
    if (!hadCue) pickMode = "scope";
  } else {
    if (g.cue.has(w.i)) return;
    g.scope.set(w.i, range);
  }
}

// Sums text-node lengths inside `container` up to `node`+`offset`, so a
// Range's start/end resolves to a character offset within the word's full
// text regardless of how many sub-spans it's currently split into.
function textOffsetWithinContainer(container, node, offset) {
  const walker = document.createTreeWalker(container, NodeFilter.SHOW_TEXT);
  let total = 0, n;
  while ((n = walker.nextNode())) {
    if (n === node) return total + offset;
    total += n.textContent.length;
  }
  return total;
}

function handleWordMouseUp(w, outer) {
  const sel = window.getSelection();
  let subRange = null;

  if (sel && !sel.isCollapsed && sel.toString().length > 0) {
    const anchorWord = sel.anchorNode && sel.anchorNode.parentElement && sel.anchorNode.parentElement.closest(".word");
    const focusWord = sel.focusNode && sel.focusNode.parentElement && sel.focusNode.parentElement.closest(".word");
    if (anchorWord === outer && focusWord === outer) {
      const range = sel.getRangeAt(0);
      let start = textOffsetWithinContainer(outer, range.startContainer, range.startOffset);
      let end = textOffsetWithinContainer(outer, range.endContainer, range.endOffset);
      if (start > end) [start, end] = [end, start];
      start = Math.max(0, Math.min(start, w.text.length));
      end = Math.max(start, Math.min(end, w.text.length));
      if (end > start) subRange = { start, end };
    }
    sel.removeAllRanges();
  }

  if (subRange) applyWordRange(w, subRange);
  else applyWholeWordToggle(w);

  renderWords();
  renderTabs();
  renderPickMode();
}

function wordRanges(wi) {
  let cue = null;
  for (let gi = 0; gi < groups.length; gi++) {
    const r = groups[gi].cue.get(wi);
    if (r) { cue = { gi, ...r }; break; }
  }
  const scopes = [];
  groups.forEach((g, gi) => {
    const r = g.scope.get(wi);
    if (r) scopes.push({ gi, ...r });
  });
  return { cue, scopes };
}

function renderWords() {
  const box = $("#words");
  box.innerHTML = "";
  for (const w of current.words) {
    box.appendChild(renderWordSpan(w));
  }
  renderArrows();
}

function renderWordSpan(w) {
  const outer = document.createElement("span");
  outer.className = "word";
  outer.dataset.i = String(w.i);

  const { cue, scopes } = wordRanges(w.i);
  const text = w.text;
  let range = null, colorIdxs = [];
  if (cue) {
    range = [cue.start, cue.end];
    colorIdxs = [cue.gi];
  } else if (scopes.length) {
    range = [Math.min(...scopes.map((s) => s.start)), Math.max(...scopes.map((s) => s.end))];
    colorIdxs = scopes.map((s) => s.gi);
  }

  if (range) {
    const [s, e] = range;
    if (s > 0) outer.appendChild(document.createTextNode(text.slice(0, s)));
    const mark = document.createElement("span");
    mark.className = cue ? "wmark role-cue" : "wmark role-scope";
    mark.textContent = text.slice(s, e);
    mark.style.setProperty("--word-color", PALETTE[colorIdxs[0] % PALETTE.length]);
    if (!cue) {
      mark.style.boxShadow = colorIdxs
        .map((gi, idx) => `0 ${2 + idx * 3}px 0 ${PALETTE[gi % PALETTE.length]}`)
        .join(", ");
    }
    outer.appendChild(mark);
    if (e < text.length) outer.appendChild(document.createTextNode(text.slice(e)));
  } else {
    outer.appendChild(document.createTextNode(text));
  }
  outer.appendChild(document.createTextNode(" "));

  outer.addEventListener("mouseup", () => handleWordMouseUp(w, outer));
  return outer;
}

function renderTabs() {
  const box = $("#group-tabs");
  box.innerHTML = "";
  groups.forEach((g, gi) => {
    const tab = document.createElement("span");
    tab.className = "group-tab" + (gi === activeGroup ? " active" : "");
    tab.style.setProperty("--tab-color", PALETTE[gi % PALETTE.length]);
    tab.textContent = `Neg ${gi + 1} (${g.cue.size}c/${g.scope.size}s)`;
    tab.onclick = () => {
      activeGroup = gi;
      pickMode = g.cue.size > 0 ? "scope" : "cue";
      renderTabs();
      renderPickMode();
    };
    if (groups.length > 1) {
      const del = document.createElement("span");
      del.className = "del";
      del.textContent = " ×";
      del.onclick = (e) => {
        e.stopPropagation();
        groups.splice(gi, 1);
        if (activeGroup >= groups.length) activeGroup = groups.length - 1;
        renderWords();
        renderTabs();
        renderPickMode();
      };
      tab.appendChild(del);
    }
    box.appendChild(tab);
  });
}

function renderPickMode() {
  for (const btn of document.querySelectorAll(".mode-btn")) {
    btn.classList.toggle("active", btn.dataset.mode === pickMode);
  }
}
for (const btn of document.querySelectorAll(".mode-btn")) {
  btn.onclick = () => {
    pickMode = btn.dataset.mode;
    renderPickMode();
  };
}

$("#add-group").onclick = () => {
  groups.push({ cue: new Map(), scope: new Map() });
  activeGroup = groups.length - 1;
  pickMode = "cue";
  renderTabs();
  renderPickMode();
};

// ---- cue -> scope arrows, drawn as arcs over an SVG overlay on #words-wrap ----

function centerOf(i, wrapRect) {
  const el = document.querySelector(`#words .word[data-i="${i}"]`);
  if (!el) return null;
  const r = el.getBoundingClientRect();
  return { x: r.left + r.width / 2 - wrapRect.left, y: r.top - wrapRect.top };
}

function addArrowMarkers(svg) {
  const defs = document.createElementNS("http://www.w3.org/2000/svg", "defs");
  PALETTE.forEach((color, idx) => {
    const marker = document.createElementNS("http://www.w3.org/2000/svg", "marker");
    marker.setAttribute("id", `arrowhead-${idx}`);
    marker.setAttribute("viewBox", "0 0 10 10");
    marker.setAttribute("refX", "8");
    marker.setAttribute("refY", "5");
    marker.setAttribute("markerWidth", "6");
    marker.setAttribute("markerHeight", "6");
    marker.setAttribute("orient", "auto-start-reverse");
    const path = document.createElementNS("http://www.w3.org/2000/svg", "path");
    path.setAttribute("d", "M 0 0 L 10 5 L 0 10 z");
    path.setAttribute("fill", color);
    marker.appendChild(path);
    defs.appendChild(marker);
  });
  svg.appendChild(defs);
}

function drawArc(svg, x1, y1, x2, y2, colorIdx) {
  const arcHeight = Math.min(60, 16 + Math.abs(x2 - x1) * 0.18);
  const midX = (x1 + x2) / 2;
  const topY = Math.min(y1, y2) - arcHeight;
  const path = document.createElementNS("http://www.w3.org/2000/svg", "path");
  path.setAttribute("d", `M ${x1} ${y1} Q ${midX} ${topY} ${x2} ${y2}`);
  path.setAttribute("stroke", PALETTE[colorIdx % PALETTE.length]);
  path.setAttribute("stroke-width", "2");
  path.setAttribute("fill", "none");
  path.setAttribute("marker-end", `url(#arrowhead-${colorIdx % PALETTE.length})`);
  svg.appendChild(path);
}

function renderArrows() {
  const svg = $("#cue-arrows");
  const wrap = $("#words-wrap");
  if (!svg || !wrap) return;
  svg.innerHTML = "";
  addArrowMarkers(svg);
  const wrapRect = wrap.getBoundingClientRect();

  groups.forEach((g, gi) => {
    if (g.cue.size === 0 || g.scope.size === 0) return;
    const cuePts = [...g.cue.keys()].map((i) => centerOf(i, wrapRect)).filter(Boolean);
    if (!cuePts.length) return;
    const cx = cuePts.reduce((a, p) => a + p.x, 0) / cuePts.length;
    const cy = cuePts.reduce((a, p) => a + p.y, 0) / cuePts.length;
    for (const si of g.scope.keys()) {
      const sp = centerOf(si, wrapRect);
      if (sp) drawArc(svg, cx, cy, sp.x, sp.y, gi);
    }
  });
}

window.addEventListener("resize", () => {
  if (current) renderArrows();
});

$("#submit-btn").onclick = async () => {
  const incomplete = groups.find((g) => g.scope.size > 0 && g.cue.size === 0);
  if (incomplete) {
    alert("A negation group has scope words but no cue — add a cue word or remove it.");
    return;
  }

  const mapToEntries = (m) =>
    [...m.entries()].map(([i, r]) => ({ i, start: r.start, end: r.end })).sort((a, b) => a.i - b.i);
  // A sentence with no negation is just an empty groups list — no separate flag needed.
  const cleanGroups = groups
    .filter((g) => g.cue.size > 0)
    .map((g) => ({ cue: mapToEntries(g.cue), scope: mapToEntries(g.scope) }));

  try {
    await api("/api/submit", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        sentence_id: current.id,
        annotator: annotatorName(),
        groups: cleanGroups,
        garbled: $("#garbled").checked,
        note: $("#note").value,
      }),
    });
    await loadNextSentence();
  } catch (err) {
    alert(err.message);
  }
};

$("#skip-btn").onclick = () => skipCurrent();

// ================= transcript: one audio file, correct the reference transcript =================

let currentDoc = null;
let docLines = [];       // [{start?, end?, text}] — start/end only on reference lines
let waveformObjectUrl = null;
let waveformRafId = null;
let highlightedLineEl = null;

async function loadDocList() {
  const docs = await api(`/api/documents?annotator=${encodeURIComponent(annotatorName())}`);
  const t = $("#doc-table");
  t.innerHTML =
    "<tr><th>Experiment</th><th>Role</th><th>Words</th><th>Status</th></tr>" +
    docs
      .map(
        (d) =>
          `<tr class="doc-row" data-id="${d.id}"><td>${d.eid}</td><td>${d.role}</td>` +
          `<td>${d.n_words}</td><td><span class="status status-${d.status.replace(" ", "-")}">${d.status}</span></td></tr>`
      )
      .join("");
  for (const row of t.querySelectorAll(".doc-row")) {
    row.onclick = () => openDoc(row.dataset.id);
  }
  $("#doc-list-panel").classList.remove("hidden");
  $("#doc-editor-panel").classList.add("hidden");
}

async function openDoc(docId) {
  stopWaveform();
  const data = await api(`/api/document/${docId}?annotator=${encodeURIComponent(annotatorName())}`);
  currentDoc = data;
  docLines = data.lines.map((l) => ({ ...l }));

  $("#doc-title").textContent = `Experiment ${data.eid} — ${data.role}`;
  $("#doc-progress").textContent = data.done ? "marked fully reviewed" : "in progress";
  $("#doc-note").value = data.note || "";
  $("#doc-done").checked = data.done;

  renderDocLines();
  $("#doc-list-panel").classList.add("hidden");
  $("#doc-editor-panel").classList.remove("hidden");

  loadWaveform(data.audio_url);
}

// ---- waveform: fetched once, decoded client-side (Web Audio API), reused as the
// <audio> source too — no separate library, no second download of the file.

async function loadWaveform(audioUrl) {
  const statusEl = $("#doc-waveform-status");
  statusEl.textContent = "Loading waveform…";
  try {
    const resp = await fetch(audioUrl);
    const raw = await resp.arrayBuffer();

    const audioCtx = new (window.AudioContext || window.webkitAudioContext)();
    const decoded = await audioCtx.decodeAudioData(raw.slice(0));
    audioCtx.close();
    drawWaveformBars(decoded.getChannelData(0));

    waveformObjectUrl = URL.createObjectURL(new Blob([raw], { type: "audio/wav" }));
    $("#doc-player").src = waveformObjectUrl;
    statusEl.textContent = "";
  } catch (err) {
    // Waveform is a navigation aid, not required — fall back to plain playback.
    console.error("waveform failed", err);
    statusEl.textContent = "Waveform unavailable — playback still works below.";
    $("#doc-player").src = audioUrl;
  }

  const overlay = $("#doc-waveform-overlay");
  overlay.onclick = (evt) => {
    const rect = overlay.getBoundingClientRect();
    const player = $("#doc-player");
    if (!player.duration) return;
    const frac = Math.min(1, Math.max(0, (evt.clientX - rect.left) / rect.width));
    player.currentTime = frac * player.duration;
    player.play().catch(() => {});
  };

  const player = $("#doc-player");
  player.onplay = () => runPlayheadLoop();
  player.onpause = () => drawPlayhead();
  player.onseeked = () => drawPlayhead();
  player.ontimeupdate = () => highlightLineAt(player.currentTime);
}

function drawWaveformBars(channel) {
  const canvas = $("#doc-waveform");
  const dpr = window.devicePixelRatio || 1;
  const width = canvas.clientWidth || 900;
  const height = canvas.clientHeight || 120;
  canvas.width = width * dpr;
  canvas.height = height * dpr;
  const ctx = canvas.getContext("2d");
  ctx.scale(dpr, dpr);
  ctx.clearRect(0, 0, width, height);
  ctx.fillStyle = "#93c5fd";

  const mid = height / 2;
  const samplesPerPixel = Math.max(1, Math.floor(channel.length / width));
  for (let x = 0; x < width; x++) {
    const start = x * samplesPerPixel;
    const end = Math.min(channel.length, start + samplesPerPixel);
    let min = 0, max = 0;
    for (let i = start; i < end; i++) {
      const v = channel[i];
      if (v < min) min = v;
      if (v > max) max = v;
    }
    const y1 = mid + min * mid;
    const y2 = mid + max * mid;
    ctx.fillRect(x, y1, 1, Math.max(1, y2 - y1));
  }
}

function drawPlayhead() {
  const canvas = $("#doc-waveform-overlay");
  const dpr = window.devicePixelRatio || 1;
  const width = canvas.clientWidth || 900;
  const height = canvas.clientHeight || 120;
  canvas.width = width * dpr;
  canvas.height = height * dpr;
  const ctx = canvas.getContext("2d");
  ctx.scale(dpr, dpr);
  ctx.clearRect(0, 0, width, height);

  const player = $("#doc-player");
  if (!player.duration) return;
  const x = (player.currentTime / player.duration) * width;
  ctx.strokeStyle = "#dc2626";
  ctx.lineWidth = 2;
  ctx.beginPath();
  ctx.moveTo(x, 0);
  ctx.lineTo(x, height);
  ctx.stroke();
}

function runPlayheadLoop() {
  const player = $("#doc-player");
  if (player.paused || player.ended) return;
  drawPlayhead();
  waveformRafId = requestAnimationFrame(runPlayheadLoop);
}

function stopWaveform() {
  if (waveformRafId) cancelAnimationFrame(waveformRafId);
  waveformRafId = null;
  if (waveformObjectUrl) URL.revokeObjectURL(waveformObjectUrl);
  waveformObjectUrl = null;
  highlightedLineEl = null;
}

function highlightLineAt(t) {
  const idx = docLines.findIndex((l) => l.start !== undefined && l.start <= t && t < l.end);
  if (highlightedLineEl) highlightedLineEl.classList.remove("playing");
  highlightedLineEl = idx >= 0 ? document.querySelector(`.dline[data-idx="${idx}"]`) : null;
  if (highlightedLineEl) {
    highlightedLineEl.classList.add("playing");
    highlightedLineEl.scrollIntoView({ block: "nearest", behavior: "smooth" });
  }
}

// Each entry in docLines is a whole sentence: a reference line
// ({start, end, text} — timestamped, seekable, highlightable) or a line the
// annotator inserted ({text} — no timestamp). Every line is a plain editable
// paragraph — normal text editing, not word-by-word. A permanent "+ add
// line" bar sits before/after every line (including the very top/bottom) to
// insert a whole missing line there.

function renderDocLines() {
  const box = $("#doc-lines");
  box.innerHTML = "";
  box.appendChild(makeLineAdder(0));
  docLines.forEach((line, idx) => {
    box.appendChild(makeLineBlock(line, idx));
    box.appendChild(makeLineAdder(idx + 1));
  });
}

function makeLineBlock(line, idx) {
  const p = document.createElement("p");
  p.className =
    "dline" + (line.text.trim() === "" ? " empty" : "") + (line.start === undefined ? " inserted" : "");
  p.contentEditable = "true";
  p.spellcheck = false;
  p.textContent = line.text;
  p.dataset.idx = String(idx);

  p.addEventListener("click", () => {
    if (line.start !== undefined) seekDocAudio(line.start);
  });
  p.addEventListener("input", () => {
    line.text = p.textContent;
    p.classList.toggle("empty", line.text.trim() === "");
  });
  p.addEventListener("paste", (evt) => {
    evt.preventDefault();
    const text = (evt.clipboardData || window.clipboardData).getData("text/plain");
    document.execCommand("insertText", false, text);
  });
  p.addEventListener("keydown", (evt) => {
    if (evt.key === "Enter") {
      // Commit this line and open a fresh one right after it, so adding a
      // run of missing lines doesn't need reaching for the "+" each time.
      evt.preventDefault();
      insertLineAt(docLines.indexOf(line) + 1);
    } else if (evt.key === "Backspace" && p.textContent.length === 0) {
      // Nothing left to delete character-by-character — a fresh empty
      // "+ add line" or a fully backspaced-out line disappears instead.
      evt.preventDefault();
      const idx2 = docLines.indexOf(line);
      docLines.splice(idx2, 1);
      renderDocLines();
      const blocks = document.querySelectorAll("#doc-lines .dline");
      if (idx2 > 0 && blocks[idx2 - 1]) placeCaretAtEnd(blocks[idx2 - 1]);
      else if (blocks[0]) blocks[0].focus();
    }
  });

  return p;
}

function placeCaretAtEnd(el) {
  el.focus();
  const range = document.createRange();
  range.selectNodeContents(el);
  range.collapse(false);
  const sel = window.getSelection();
  sel.removeAllRanges();
  sel.addRange(range);
}

function makeLineAdder(pos) {
  const btn = document.createElement("button");
  btn.type = "button";
  btn.className = "line-adder";
  btn.textContent = "+ add line";
  btn.title = "Insert a missing line here";
  btn.onclick = () => insertLineAt(pos);
  return btn;
}

function insertLineAt(pos) {
  docLines.splice(pos, 0, { text: "" });
  renderDocLines();
  const blocks = document.querySelectorAll("#doc-lines .dline");
  if (blocks[pos]) blocks[pos].focus();
}

function seekDocAudio(t) {
  const player = $("#doc-player");
  player.currentTime = t;
  player.play().catch(() => {});
  drawPlayhead();
  highlightLineAt(t);
}

$("#doc-save-btn").onclick = async () => {
  // Drop inserted lines nobody typed into — an unused "+" click shouldn't
  // leave a phantom empty line in the saved transcript. An emptied
  // *reference* line is kept: that's how "this sentence wasn't said" is recorded.
  docLines = docLines.filter((l) => l.start !== undefined || l.text.trim() !== "");
  renderDocLines();

  try {
    await api("/api/doc_submit", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        doc_id: currentDoc.id,
        annotator: annotatorName(),
        lines: docLines,
        note: $("#doc-note").value,
        done: $("#doc-done").checked,
      }),
    });
    stopWaveform();
    loadDocList();
  } catch (err) {
    alert(err.message);
  }
};

$("#doc-back").onclick = () => {
  stopWaveform();
  loadDocList();
};

// ================= progress =================

function renderCountTable(table, summary) {
  const hasWords = Object.values(summary).some((s) => s.assigned_words !== undefined);
  table.innerHTML =
    `<tr><th>Annotator</th><th>Done</th><th>Assigned</th>${hasWords ? "<th>Words assigned</th>" : ""}</tr>` +
    Object.entries(summary)
      .map(([name, s]) =>
        `<tr><td>${name}</td><td>${s.done}</td><td>${s.assigned}</td>` +
        (hasWords ? `<td>${s.assigned_words}</td>` : "") + "</tr>")
      .join("");
}

async function loadProgress() {
  const progress = await api("/api/progress");
  renderCountTable($("#progress-table"), progress.sentences);
  renderCountTable($("#doc-progress-table"), progress.documents);

  const agreement = await api("/api/agreement");
  const fmt = (v) => (v === null || v === undefined ? "—" : v.toFixed(2));
  $("#agreement-table").innerHTML =
    "<tr><th>Pair</th><th>Shared sentences</th><th>Cue &kappa;</th><th>Scope &kappa;</th></tr>" +
    agreement
      .map(
        (r) =>
          `<tr><td>${r.pair}</td><td>${r.shared_sentences}</td><td>${fmt(r.cue_kappa)}</td><td>${fmt(r.scope_kappa)}</td></tr>`
      )
      .join("");
}

// ================= keyboard shortcuts =================
// Both sets are ignored while typing (a textarea, or a transcript line's
// contenteditable) so letters/space/arrows type normally there.

function isTypingTarget() {
  const el = document.activeElement;
  if (!el) return false;
  return el.tagName === "TEXTAREA" || el.tagName === "INPUT" || el.isContentEditable;
}

document.addEventListener("keydown", (evt) => {
  if (isTypingTarget()) return;

  if (!$("#view-sentences").classList.contains("hidden") && current) {
    if (evt.key === "Enter") {
      evt.preventDefault();
      $("#submit-btn").click();
    } else if (evt.key === "Escape") {
      evt.preventDefault();
      skipCurrent();
    } else if (evt.key.toLowerCase() === "g") {
      evt.preventDefault();
      $("#add-group").click();
    } else if (/^[1-9]$/.test(evt.key)) {
      const idx = parseInt(evt.key, 10) - 1;
      if (idx < groups.length) {
        activeGroup = idx;
        pickMode = groups[idx].cue.size > 0 ? "scope" : "cue";
        renderTabs();
        renderPickMode();
      }
    }
    return;
  }

  if (!$("#view-transcript").classList.contains("hidden") && !$("#doc-editor-panel").classList.contains("hidden")) {
    const player = $("#doc-player");
    if (evt.code === "Space") {
      evt.preventDefault();
      if (player.paused) player.play().catch(() => {});
      else player.pause();
    } else if (evt.key === "ArrowLeft") {
      evt.preventDefault();
      player.currentTime = Math.max(0, player.currentTime - 1);
      drawPlayhead();
      highlightLineAt(player.currentTime);
    } else if (evt.key === "ArrowRight") {
      evt.preventDefault();
      player.currentTime = Math.min(player.duration || Infinity, player.currentTime + 1);
      drawPlayhead();
      highlightLineAt(player.currentTime);
    }
  }
});

boot();
