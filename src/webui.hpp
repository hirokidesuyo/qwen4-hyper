#pragma once
// Embedded zero-dependency Web UI for Qwen4-Hyper (--serve)
// Split into <16 KB chunks to stay well below MSVC C2026 string literal limits.

namespace q4http {

static constexpr const char* WEBUI_CHUNKS[] = {
// ---- Chunk 0: Head & CSS ----
R"Q4HTML(<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Qwen4-Hyper Chat</title>
<style>
:root {
  --bg: #0d1117; --bg2: #161b22; --bg3: #1f2630; --border: #2d3643;
  --text: #e6edf3; --muted: #8b949e; --accent: #3b82f6; --accent2: #2563eb;
  --green: #22c55e; --amber: #f59e0b; --red: #ef4444;
  --user-bg: #1c2d4a; --code-bg: #0b0f14; --radius: 12px;
}
* { box-sizing: border-box; margin: 0; padding: 0; }
html, body { height: 100%; background: var(--bg); color: var(--text); font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "Yu Gothic UI", Roboto, sans-serif; font-size: 14px; line-height: 1.6; }
body { display: flex; overflow: hidden; }
button { font: inherit; color: inherit; cursor: pointer; background: none; border: none; }
input, textarea { font: inherit; color: inherit; background: var(--bg3); border: 1px solid var(--border); border-radius: 8px; outline: none; }
input:focus, textarea:focus { border-color: var(--accent); }

/* Sidebar */
.sidebar { width: 260px; background: var(--bg2); border-right: 1px solid var(--border); display: flex; flex-direction: column; flex-shrink: 0; transition: margin-left .2s; }
.sidebar.hidden { margin-left: -260px; }
.sb-top { padding: 14px; border-bottom: 1px solid var(--border); display: flex; gap: 8px; align-items: center; }
.btn-new { flex: 1; background: var(--accent); color: #fff; padding: 8px 12px; border-radius: 8px; font-weight: 600; display: flex; align-items: center; justify-content: center; gap: 6px; }
.btn-new:hover { background: var(--accent2); }
.sb-list { flex: 1; overflow-y: auto; padding: 8px; display: flex; flex-direction: column; gap: 4px; }
.sb-item { padding: 9px 10px; border-radius: 8px; display: flex; align-items: center; gap: 8px; cursor: pointer; color: var(--muted); }
.sb-item:hover { background: var(--bg3); color: var(--text); }
.sb-item.active { background: var(--bg3); color: var(--text); font-weight: 500; border: 1px solid var(--border); }
.sb-title { flex: 1; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; font-size: 13px; }
.sb-del { opacity: 0; padding: 2px 6px; border-radius: 4px; color: var(--muted); font-size: 12px; }
.sb-item:hover .sb-del { opacity: 1; }
.sb-del:hover { background: rgba(239,68,68,.18); color: var(--red); }

/* Settings inside sidebar footer */
.sb-settings { border-top: 1px solid var(--border); padding: 12px 14px; font-size: 12px; display: flex; flex-direction: column; gap: 10px; max-height: 46%; overflow-y: auto; }
.sb-settings h3 { font-size: 11px; text-transform: uppercase; letter-spacing: .06em; color: var(--muted); }
.field { display: flex; flex-direction: column; gap: 4px; }
.field-row { display: flex; align-items: center; justify-content: space-between; gap: 8px; }
.field label { color: var(--muted); font-size: 12px; }
.field textarea { padding: 6px 8px; resize: vertical; min-height: 54px; font-size: 12px; }
.field input[type="number"] { width: 78px; padding: 4px 6px; font-size: 12px; text-align: right; }
.field input[type="range"] { width: 100%; accent-color: var(--accent); }
.toggle { position: relative; width: 36px; height: 20px; background: var(--bg3); border: 1px solid var(--border); border-radius: 999px; transition: .2s; }
.toggle.on { background: var(--accent); border-color: var(--accent); }
.toggle::after { content: ""; position: absolute; top: 2px; left: 2px; width: 14px; height: 14px; border-radius: 50%; background: #fff; transition: .2s; }
.toggle.on::after { left: 18px; }

/* Main area */
.main { flex: 1; display: flex; flex-direction: column; min-width: 0; height: 100%; }
.topbar { height: 52px; padding: 0 16px; border-bottom: 1px solid var(--border); background: var(--bg2); display: flex; align-items: center; gap: 12px; flex-shrink: 0; }
.icon-btn { width: 32px; height: 32px; border-radius: 8px; display: flex; align-items: center; justify-content: center; color: var(--muted); }
.icon-btn:hover { background: var(--bg3); color: var(--text); }
.brand { font-weight: 700; font-size: 15px; display: flex; align-items: center; gap: 8px; }
.dot { width: 8px; height: 8px; border-radius: 50%; background: var(--muted); }
.dot.ok { background: var(--green); box-shadow: 0 0 8px rgba(34,197,94,.6); }
.dot.err { background: var(--red); }
.pills { margin-left: auto; display: flex; gap: 8px; align-items: center; flex-wrap: wrap; }
.pill { font-size: 11px; color: var(--muted); background: var(--bg3); border: 1px solid var(--border); padding: 3px 9px; border-radius: 999px; font-family: ui-monospace, SFMono-Regular, Consolas, monospace; }

/* Messages */
.chat { flex: 1; overflow-y: auto; padding: 24px 16px; display: flex; flex-direction: column; gap: 18px; }
.chat-inner { width: 100%; max-width: 860px; margin: 0 auto; display: flex; flex-direction: column; gap: 18px; }
.empty { margin: auto; text-align: center; color: var(--muted); max-width: 480px; padding: 48px 16px; }
.empty h1 { font-size: 22px; color: var(--text); margin-bottom: 8px; }
.empty p { font-size: 13px; margin-bottom: 18px; }
.chips { display: flex; flex-wrap: wrap; gap: 8px; justify-content: center; }
.chip { font-size: 12px; padding: 7px 12px; border-radius: 999px; background: var(--bg2); border: 1px solid var(--border); color: var(--text); }
.chip:hover { border-color: var(--accent); background: var(--bg3); }

.msg { display: flex; flex-direction: column; gap: 6px; }
.msg.user { align-items: flex-end; }
.msg.assistant { align-items: flex-start; }
.bubble { max-width: 92%; padding: 12px 16px; border-radius: var(--radius); word-break: break-word; }
.msg.user .bubble { background: var(--user-bg); border: 1px solid #2b4570; white-space: pre-wrap; }
.msg.assistant .bubble { background: var(--bg2); border: 1px solid var(--border); width: 100%; }
.meta { font-size: 11px; color: var(--muted); display: flex; align-items: center; gap: 10px; padding: 0 4px; }
.meta button { color: var(--muted); font-size: 11px; padding: 2px 6px; border-radius: 4px; }
.meta button:hover { color: var(--text); background: var(--bg3); }

/* Think box */
.think { margin-bottom: 10px; border: 1px solid var(--border); border-radius: 8px; background: rgba(255,255,255,.02); overflow: hidden; }
.think summary { cursor: pointer; padding: 7px 11px; font-size: 12px; color: var(--amber); font-weight: 500; user-select: none; list-style: none; display: flex; align-items: center; gap: 6px; }
.think summary::-webkit-details-marker { display: none; }
.think-body { padding: 8px 12px 10px; border-top: 1px solid var(--border); font-size: 12.5px; color: var(--muted); white-space: pre-wrap; max-height: 320px; overflow-y: auto; }

/* Markdown */
.md h1, .md h2, .md h3 { margin: 12px 0 6px; line-height: 1.3; }
.md h1 { font-size: 1.35em; } .md h2 { font-size: 1.18em; } .md h3 { font-size: 1.05em; }
.md p { margin: 6px 0; }
.md ul, .md ol { margin: 6px 0 6px 22px; }
.md li { margin: 3px 0; }
.md code { background: var(--code-bg); padding: 2px 5px; border-radius: 4px; font-family: ui-monospace, SFMono-Regular, Consolas, monospace; font-size: .9em; }
.md pre { position: relative; background: var(--code-bg); border: 1px solid var(--border); border-radius: 8px; margin: 10px 0; overflow: hidden; }
.md pre .code-hdr { display: flex; justify-content: space-between; align-items: center; padding: 5px 10px; background: var(--bg3); border-bottom: 1px solid var(--border); font-size: 11px; color: var(--muted); font-family: ui-monospace, monospace; }
.md pre .copy-btn { font-size: 11px; color: var(--muted); padding: 2px 7px; border-radius: 4px; }
.md pre .copy-btn:hover { color: var(--text); background: var(--bg2); }
.md pre code { display: block; padding: 12px; overflow-x: auto; background: none; font-size: 12.5px; line-height: 1.5; }
.md table { border-collapse: collapse; margin: 10px 0; width: 100%; font-size: 13px; }
.md th, .md td { border: 1px solid var(--border); padding: 6px 10px; text-align: left; }
.md th { background: var(--bg3); }
.md blockquote { border-left: 3px solid var(--accent); padding-left: 12px; color: var(--muted); margin: 8px 0; }

/* Composer */
.composer-wrap { padding: 12px 16px 16px; border-top: 1px solid var(--border); background: var(--bg2); }
.composer { max-width: 860px; margin: 0 auto; display: flex; gap: 10px; align-items: flex-end; }
.composer textarea { flex: 1; padding: 11px 14px; min-height: 46px; max-height: 200px; resize: none; line-height: 1.5; }
.btn-send { height: 46px; padding: 0 18px; border-radius: 8px; background: var(--accent); color: #fff; font-weight: 600; flex-shrink: 0; }
.btn-send:hover { background: var(--accent2); }
.btn-send.stop { background: var(--red); }
.btn-send:disabled { opacity: .5; cursor: not-allowed; }
.hint { max-width: 860px; margin: 6px auto 0; font-size: 11px; color: var(--muted); display: flex; justify-content: space-between; }
@media (max-width: 720px) { .sidebar { position: fixed; z-index: 20; height: 100%; } .pills .hide-sm { display: none; } }
</style>
</head>
)Q4HTML",
// ---- Chunk 1: Body & Markdown Renderer ----
R"Q4HTML(<body>
<aside class="sidebar" id="sidebar">
  <div class="sb-top">
    <button class="btn-new" id="btnNew">+ New Chat</button>
  </div>
  <div class="sb-list" id="chatList"></div>
  <div class="sb-settings">
    <h3>Generation Settings</h3>
    <div class="field-row">
      <label for="tgThink">Thinking Mode (&lt;think&gt;)</label>
      <button class="toggle" id="tgThink" aria-label="Toggle Thinking Mode"></button>
    </div>
    <div class="field">
      <div class="field-row"><label>Temperature</label><span id="valTemp">0.6</span></div>
      <input type="range" id="inTemp" min="0" max="1.5" step="0.05" value="0.6">
    </div>
    <div class="field">
      <div class="field-row"><label>Top-P</label><span id="valTopP">0.95</span></div>
      <input type="range" id="inTopP" min="0.1" max="1.0" step="0.05" value="0.95">
    </div>
    <div class="field-row">
      <label>Top-K</label>
      <input type="number" id="inTopK" value="20" min="1" max="200">
    </div>
    <div class="field-row">
      <label>Max Tokens (-1 = auto)</label>
      <input type="number" id="inMaxTok" value="-1" min="-1" max="65536">
    </div>
    <div class="field">
      <label>System Prompt</label>
      <textarea id="inSys" placeholder="Optional system instructions..."></textarea>
    </div>
    <div class="field-row">
      <button class="chip" id="btnExport" style="flex:1">Export MD</button>
      <button class="chip" id="btnResetKv" style="flex:1">Reset KV</button>
    </div>
  </div>
</aside>

<div class="main">
  <header class="topbar">
    <button class="icon-btn" id="btnMenu" title="Toggle sidebar">&#9776;</button>
    <div class="brand"><span class="dot" id="statusDot"></span><span id="modelName">qwen4-hyper</span></div>
    <div class="pills">
      <span class="pill hide-sm" id="pillExperts">VRAM - | RAM - | NVMe -</span>
      <span class="pill" id="pillCtx">Ctx 0 / 65536</span>
    </div>
  </header>

  <main class="chat" id="chatScroll">
    <div class="chat-inner" id="chatBox"></div>
  </main>

  <footer class="composer-wrap">
    <div class="composer">
      <textarea id="promptInput" rows="1" placeholder="Message Qwen4-35B-A3B... (Enter to send, Shift+Enter for newline)"></textarea>
      <button class="btn-send" id="btnSend">Send</button>
    </div>
    <div class="hint">
      <span>Qwen4-Hyper Local Web UI &middot; OpenAI-compatible SSE</span>
      <span id="liveStat">Ready</span>
    </div>
  </footer>
</div>

<script>
const $ = id => document.getElementById(id);
const escHtml = s => s.replace(/[&<>"]/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));

function renderInline(t) {
  t = escHtml(t);
  t = t.replace(/`([^`]+)`/g, '<code>$1</code>');
  t = t.replace(/\*\*([^*]+)\*\*/g, '<strong>$1</strong>');
  t = t.replace(/\*([^*]+)\*/g, '<em>$1</em>');
  t = t.replace(/\[([^\]]+)\]\((https?:\/\/[^\s)]+)\)/g, '<a href="$2" target="_blank" rel="noopener" style="color:#60a5fa">$1</a>');
  return t;
}

function renderMarkdown(src) {
  if (!src) return '';
  const blocks = [];
  let text = src.replace(/```([a-zA-Z0-9_+-]*)\n([\s\S]*?)```/g, (_, lang, code) => {
    const idx = blocks.length;
    blocks.push(`<pre><div class="code-hdr"><span>${escHtml(lang || 'text')}</span><button class="copy-btn" onclick="copyCode(this)">Copy</button></div><code>${escHtml(code.replace(/\n$/, ''))}</code></pre>`);
    return `\x00BLOCK${idx}\x00`;
  });
  const lines = text.split('\n');
  let html = '', inUl = false, inOl = false, inTbl = false;
  const closeLists = () => { if (inUl) { html += '</ul>'; inUl = false; } if (inOl) { html += '</ol>'; inOl = false; } };
  const closeTbl = () => { if (inTbl) { html += '</tbody></table>'; inTbl = false; } };
  for (let i = 0; i < lines.length; i++) {
    const ln = lines[i];
    const bm = ln.match(/^\x00BLOCK(\d+)\x00$/);
    if (bm) { closeLists(); closeTbl(); html += blocks[+bm[1]]; continue; }
    if (ln.trim().startsWith('|') && ln.trim().endsWith('|')) {
      closeLists();
      const cells = ln.trim().slice(1, -1).split('|').map(c => c.trim());
      if (!inTbl) {
        if (i + 1 < lines.length && /^\|[\s:|-]+\|$/.test(lines[i + 1].trim())) {
          html += '<table><thead><tr>' + cells.map(c => `<th>${renderInline(c)}</th>`).join('') + '</tr></thead><tbody>';
          inTbl = true; i++; continue;
        }
      } else {
        html += '<tr>' + cells.map(c => `<td>${renderInline(c)}</td>`).join('') + '</tr>';
        continue;
      }
    } else closeTbl();
    const hm = ln.match(/^(#{1,3})\s+(.*)$/);
    if (hm) { closeLists(); html += `<h${hm[1].length}>${renderInline(hm[2])}</h${hm[1].length}>`; continue; }
    if (/^\s*[-*]\s+/.test(ln)) {
      if (inOl) { html += '</ol>'; inOl = false; }
      if (!inUl) { html += '<ul>'; inUl = true; }
      html += `<li>${renderInline(ln.replace(/^\s*[-*]\s+/, ''))}</li>`; continue;
    }
    if (/^\s*\d+\.\s+/.test(ln)) {
      if (inUl) { html += '</ul>'; inUl = false; }
      if (!inOl) { html += '<ol>'; inOl = true; }
      html += `<li>${renderInline(ln.replace(/^\s*\d+\.\s+/, ''))}</li>`; continue;
    }
    closeLists();
    if (ln.startsWith('> ')) { html += `<blockquote>${renderInline(ln.slice(2))}</blockquote>`; continue; }
    if (ln.trim() === '') continue;
    html += `<p>${renderInline(ln)}</p>`;
  }
  closeLists(); closeTbl();
  return html.replace(/\x00BLOCK(\d+)\x00/g, (_, idx) => blocks[+idx]);
}

window.copyCode = btn => {
  const code = btn.closest('pre').querySelector('code').textContent;
  navigator.clipboard.writeText(code);
  btn.textContent = 'Copied!';
  setTimeout(() => btn.textContent = 'Copy', 1200);
};
)Q4HTML",
// ---- Chunk 2: Chat App & SSE Streaming ----
R"Q4HTML(
const STORE_KEY = 'qwen4_hyper_chats_v1';
const CFG_KEY = 'qwen4_hyper_cfg_v1';
let chats = JSON.parse(localStorage.getItem(STORE_KEY) || '[]');
let cfg = Object.assign({ think: false, temp: 0.6, topP: 0.95, topK: 20, maxTok: -1, sys: '' }, JSON.parse(localStorage.getItem(CFG_KEY) || '{}'));
let activeId = chats.length ? chats[0].id : null;
let aborter = null;
let modelId = 'qwen4-35b-a3b';

function save() {
  localStorage.setItem(STORE_KEY, JSON.stringify(chats));
  localStorage.setItem(CFG_KEY, JSON.stringify(cfg));
}

function getActive() {
  let c = chats.find(x => x.id === activeId);
  if (!c) {
    c = { id: 'c_' + Date.now(), title: 'New Chat', messages: [] };
    chats.unshift(c);
    activeId = c.id;
    save();
  }
  return c;
}

function syncSettingsUI() {
  $('tgThink').classList.toggle('on', !!cfg.think);
  $('inTemp').value = cfg.temp; $('valTemp').textContent = Number(cfg.temp).toFixed(2);
  $('inTopP').value = cfg.topP; $('valTopP').textContent = Number(cfg.topP).toFixed(2);
  $('inTopK').value = cfg.topK;
  $('inMaxTok').value = cfg.maxTok;
  $('inSys').value = cfg.sys || '';
}

function renderSidebar() {
  const el = $('chatList');
  el.innerHTML = '';
  for (const c of chats) {
    const d = document.createElement('div');
    d.className = 'sb-item' + (c.id === activeId ? ' active' : '');
    d.innerHTML = `<span class="sb-title">${escHtml(c.title || 'New Chat')}</span><button class="sb-del" title="Delete">&times;</button>`;
    d.onclick = e => {
      if (e.target.classList.contains('sb-del')) {
        chats = chats.filter(x => x.id !== c.id);
        if (activeId === c.id) activeId = chats.length ? chats[0].id : null;
        save(); renderAll(); return;
      }
      if (aborter) aborter.abort();
      activeId = c.id; renderAll();
    };
    el.appendChild(d);
  }
}

function renderMessages() {
  const c = getActive();
  const box = $('chatBox');
  if (!c.messages.length) {
    box.innerHTML = `<div class="empty">
      <h1>Qwen4-Hyper</h1>
      <p>Local hybrid GPU / CPU / NVMe inference for Qwen4-35B-A3B with BasinKV 64K context.</p>
      <div class="chips">
        <button class="chip" onclick="usePrompt('日本の四季それぞれの特徴と文化的背景を簡潔に解説してください。')">日本の四季について</button>
        <button class="chip" onclick="usePrompt('Write a clean Python script to parse a CSV and plot a bar chart.')">Python CSV script</button>
        <button class="chip" onclick="usePrompt('Mixture-of-Experts (MoE) アーキテクチャの仕組みと利点をわかりやすく説明して。')">MoE の仕組み</button>
      </div>
    </div>`;
    return;
  }
  box.innerHTML = '';
  c.messages.forEach((m, idx) => {
    const wrap = document.createElement('div');
    wrap.className = 'msg ' + m.role;
    const bub = document.createElement('div');
    bub.className = 'bubble';
    if (m.role === 'user') {
      bub.textContent = m.content;
    } else {
      let inner = '';
      if (m.reasoning) {
        const openAttr = m.streaming && !m.content ? ' open' : '';
        inner += `<details class="think"${openAttr}><summary>&#9889; Thinking${m.streaming && !m.content ? '...' : ''}</summary><div class="think-body">${escHtml(m.reasoning)}</div></details>`;
      }
      inner += `<div class="md">${renderMarkdown(m.content || (m.streaming ? '...' : ''))}</div>`;
      bub.innerHTML = inner;
    }
    wrap.appendChild(bub);
    const meta = document.createElement('div');
    meta.className = 'meta';
    if (m.stats) meta.innerHTML += `<span>${escHtml(m.stats)}</span>`;
    const bCopy = document.createElement('button');
    bCopy.textContent = 'Copy';
    bCopy.onclick = () => { navigator.clipboard.writeText(m.content || ''); bCopy.textContent = 'Copied'; setTimeout(() => bCopy.textContent = 'Copy', 1000); };
    meta.appendChild(bCopy);
    if (m.role === 'assistant' && idx === c.messages.length - 1 && !aborter) {
      const bRegen = document.createElement('button');
      bRegen.textContent = 'Regenerate';
      bRegen.onclick = () => { c.messages.pop(); save(); sendCurrent(); };
      meta.appendChild(bRegen);
    }
    wrap.appendChild(meta);
    box.appendChild(wrap);
  });
  $('chatScroll').scrollTop = $('chatScroll').scrollHeight;
}

function renderAll() { renderSidebar(); renderMessages(); }
window.usePrompt = t => { $('promptInput').value = t; sendMessage(); };

async function pollHealth() {
  try {
    const r = await fetch('/health');
    if (!r.ok) throw 0;
    const d = await r.json();
    modelId = d.model || modelId;
    $('statusDot').className = 'dot ok';
    $('modelName').textContent = modelId;
    const nvme = Math.max(0, 10240 - (d.vram_experts || 0) - (d.ram_experts || 0));
    $('pillExperts').textContent = `VRAM ${d.vram_experts} | RAM ${d.ram_experts} | NVMe ${nvme}`;
    $('pillCtx').textContent = `Ctx ${d.ctx_pos || 0} / ${d.max_ctx || 65536}`;
  } catch {
    $('statusDot').className = 'dot err';
  }
}

function setBusy(busy) {
  const b = $('btnSend');
  b.textContent = busy ? 'Stop' : 'Send';
  b.classList.toggle('stop', busy);
}

async function sendCurrent() {
  const c = getActive();
  const apiMsgs = [];
  if (cfg.sys && cfg.sys.trim()) apiMsgs.push({ role: 'system', content: cfg.sys.trim() });
  for (const m of c.messages) apiMsgs.push({ role: m.role, content: m.content });

  const asst = { role: 'assistant', content: '', reasoning: '', streaming: true, stats: '' };
  c.messages.push(asst);
  renderMessages();

  aborter = new AbortController();
  setBusy(true);
  $('liveStat').textContent = 'Generating...';
  const t0 = performance.now();
  let firstTokT = 0, tokCount = 0;

  try {
    const payload = {
      model: modelId,
      messages: apiMsgs,
      stream: true,
      temperature: Number(cfg.temp),
      top_p: Number(cfg.topP),
      top_k: Number(cfg.topK),
      enable_thinking: !!cfg.think
    };
    if (Number(cfg.maxTok) > 0) payload.max_tokens = Number(cfg.maxTok);

    const resp = await fetch('/v1/chat/completions', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
      signal: aborter.signal
    });
    if (!resp.ok) throw new Error('HTTP ' + resp.status);

    const reader = resp.body.getReader();
    const dec = new TextDecoder();
    let buf = '';
    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buf += dec.decode(value, { stream: true });
      const lines = buf.split('\n');
      buf = lines.pop() || '';
      for (const line of lines) {
        const l = line.trim();
        if (!l.startsWith('data:')) continue;
        const data = l.slice(5).trim();
        if (data === '[DONE]') continue;
        try {
          const j = JSON.parse(data);
          const ch = j.choices && j.choices[0];
          if (ch && ch.delta) {
            if (ch.delta.reasoning_content) {
              if (!firstTokT) firstTokT = performance.now();
              asst.reasoning += ch.delta.reasoning_content;
              tokCount++;
            }
            if (ch.delta.content) {
              if (!firstTokT) firstTokT = performance.now();
              asst.content += ch.delta.content;
              tokCount++;
            }
            renderMessages();
          }
          if (j.usage && j.usage.completion_tokens) tokCount = j.usage.completion_tokens;
        } catch {}
      }
      const dt = Math.max((performance.now() - (firstTokT || t0)) / 1000, 0.001);
      $('liveStat').textContent = `${tokCount} tok · ${(tokCount / dt).toFixed(1)} tok/s`;
    }
  } catch (err) {
    if (err.name !== 'AbortError') {
      asst.content += `\n\n[Error: ${err.message}]`;
    }
  } finally {
    asst.streaming = false;
    const totalSec = (performance.now() - t0) / 1000;
    const decSec = Math.max((performance.now() - (firstTokT || t0)) / 1000, 0.001);
    if (tokCount > 0) {
      asst.stats = `${tokCount} tokens · ${(tokCount / decSec).toFixed(1)} tok/s · ${totalSec.toFixed(1)}s`;
    }
    aborter = null;
    setBusy(false);
    $('liveStat').textContent = asst.stats || 'Ready';
    save();
    renderMessages();
    pollHealth();
  }
}

function sendMessage() {
  if (aborter) { aborter.abort(); return; }
  const ta = $('promptInput');
  const txt = ta.value.trim();
  if (!txt) return;
  ta.value = '';
  ta.style.height = 'auto';
  const c = getActive();
  if (!c.messages.length) c.title = txt.slice(0, 36);
  c.messages.push({ role: 'user', content: txt });
  save();
  renderSidebar();
  sendCurrent();
}

$('btnSend').onclick = sendMessage;
$('btnMenu').onclick = () => $('sidebar').classList.toggle('hidden');
$('btnNew').onclick = () => {
  if (aborter) aborter.abort();
  const c = { id: 'c_' + Date.now(), title: 'New Chat', messages: [] };
  chats.unshift(c); activeId = c.id; save(); renderAll();
};
$('btnResetKv').onclick = async () => {
  try { await fetch('/reset', { method: 'POST' }); pollHealth(); $('liveStat').textContent = 'KV/GDN state reset'; } catch {}
};
$('btnExport').onclick = () => {
  const c = getActive();
  const md = c.messages.map(m => `## ${m.role.toUpperCase()}\n\n${m.reasoning ? `<think>\n${m.reasoning}\n</think>\n\n` : ''}${m.content}\n`).join('\n---\n\n');
  const a = document.createElement('a');
  a.href = URL.createObjectURL(new Blob([md], { type: 'text/markdown' }));
  a.download = (c.title || 'chat').replace(/[^\w\u3040-\u9fff-]+/g, '_') + '.md';
  a.click();
};
$('tgThink').onclick = () => { cfg.think = !cfg.think; syncSettingsUI(); save(); };
$('inTemp').oninput = e => { cfg.temp = +e.target.value; $('valTemp').textContent = cfg.temp.toFixed(2); save(); };
$('inTopP').oninput = e => { cfg.topP = +e.target.value; $('valTopP').textContent = cfg.topP.toFixed(2); save(); };
$('inTopK').onchange = e => { cfg.topK = +e.target.value || 20; save(); };
$('inMaxTok').onchange = e => { cfg.maxTok = +e.target.value; save(); };
$('inSys').oninput = e => { cfg.sys = e.target.value; save(); };
$('promptInput').addEventListener('input', function() {
  this.style.height = 'auto';
  this.style.height = Math.min(this.scrollHeight, 200) + 'px';
});
$('promptInput').addEventListener('keydown', e => {
  if (e.key === 'Enter' && !e.shiftKey && !e.isComposing) { e.preventDefault(); sendMessage(); }
  if (e.key === 'Escape' && aborter) { aborter.abort(); }
});

syncSettingsUI();
renderAll();
pollHealth();
setInterval(pollHealth, 5000);
</script>
</body>
</html>
)Q4HTML"
};

} // namespace q4http
