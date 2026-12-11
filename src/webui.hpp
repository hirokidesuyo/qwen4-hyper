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
<meta name="viewport" content="width=device-width, initial-scale=1.0, viewport-fit=cover">
<meta name="apple-mobile-web-app-capable" content="yes">
<meta name="mobile-web-app-capable" content="yes">
<meta name="apple-mobile-web-app-status-bar-style" content="black-translucent">
<meta name="theme-color" content="#161b22">
<title>Qwen4-Hyper Chat</title>
<style>
:root {
  --bg: #0d1117; --bg2: #161b22; --bg3: #1f2630; --border: #2d3643;
  --text: #e6edf3; --muted: #8b949e; --accent: #3b82f6; --accent2: #2563eb;
  --green: #22c55e; --amber: #f59e0b; --red: #ef4444;
  --user-bg: #1c2d4a; --code-bg: #0b0f14; --radius: 12px;
}
* { box-sizing: border-box; margin: 0; padding: 0; -webkit-tap-highlight-color: transparent; }
html, body { height: 100%; height: 100dvh; background: var(--bg); color: var(--text); font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "Yu Gothic UI", Roboto, sans-serif; font-size: 14px; line-height: 1.6; }
body { display: flex; overflow: hidden; }
button { font: inherit; color: inherit; cursor: pointer; background: none; border: none; }
input, textarea, select { font: inherit; color: inherit; background: var(--bg3); border: 1px solid var(--border); border-radius: 8px; outline: none; }
input:focus, textarea:focus, select:focus { border-color: var(--accent); }
select { width: 100%; padding: 8px 10px; font-size: 13px; cursor: pointer; }
.adv-box { border: 1px solid var(--border); border-radius: 8px; padding: 8px 10px; background: rgba(255,255,255,.02); }
.adv-box summary { cursor: pointer; font-size: 12px; color: var(--muted); user-select: none; }
.adv-box[open] summary { margin-bottom: 10px; color: var(--text); }
.adv-body { display: flex; flex-direction: column; gap: 10px; }
.preset-list { display: flex; flex-direction: column; gap: 8px; max-height: 46vh; overflow-y: auto; }
.preset-card { text-align: left; padding: 11px 13px; border-radius: 10px; border: 1px solid var(--border); background: var(--bg); display: flex; flex-direction: column; gap: 5px; transition: border-color .15s, background .15s; }
.preset-card:hover { border-color: var(--accent); background: var(--bg3); }
.preset-card.sel { border-color: var(--accent); background: var(--user-bg); box-shadow: 0 0 0 1px var(--accent) inset; }
.preset-top { display: flex; align-items: center; justify-content: space-between; gap: 8px; }
.preset-name { font-weight: 600; font-size: 13.5px; color: var(--text); }
.preset-desc { font-size: 12px; color: var(--muted); line-height: 1.4; }
.preset-tags { display: flex; flex-wrap: wrap; gap: 5px; margin-top: 2px; }
.ptag { font-size: 10.5px; padding: 1px 7px; border-radius: 999px; border: 1px solid var(--border); background: var(--bg2); color: var(--muted); font-family: ui-monospace, SFMono-Regular, Consolas, monospace; }
.ptag.ok { border-color: rgba(34,197,94,.4); color: #86efac; background: rgba(34,197,94,.12); }
.ptag.active { border-color: rgba(59,130,246,.6); color: #93c5fd; background: rgba(59,130,246,.2); font-weight: 600; }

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
.topbar { min-height: calc(52px + env(safe-area-inset-top)); padding: env(safe-area-inset-top) calc(16px + env(safe-area-inset-right)) 0 calc(16px + env(safe-area-inset-left)); border-bottom: 1px solid var(--border); background: var(--bg2); display: flex; align-items: center; gap: 12px; flex-shrink: 0; }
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
.brand-btn { display: flex; align-items: center; gap: 8px; padding: 5px 10px; border-radius: 8px; border: 1px solid var(--border); background: var(--bg3); font-weight: 600; font-size: 13px; }
.brand-btn:hover { border-color: var(--accent); }
.dot.warn { background: var(--amber); }
.modal-bg { position: fixed; inset: 0; background: rgba(0,0,0,.65); display: none; align-items: center; justify-content: center; z-index: 50; padding: 16px; }
.modal-bg.open { display: flex; }
.modal { width: 100%; max-width: 640px; max-height: 90vh; overflow-y: auto; background: var(--bg2); border: 1px solid var(--border); border-radius: 14px; padding: 18px 20px; display: flex; flex-direction: column; gap: 14px; }
.modal-hdr { display: flex; align-items: center; justify-content: space-between; }
.modal-hdr h2 { font-size: 16px; }
.row { display: flex; gap: 8px; align-items: center; }
.row input[type="text"] { flex: 1; padding: 7px 10px; font-size: 12.5px; }
.grid4 { display: grid; grid-template-columns: repeat(4, 1fr); gap: 8px; }
.grid4 input { width: 100%; padding: 6px 8px; font-size: 12px; }
.scan-list { max-height: 180px; overflow-y: auto; border: 1px solid var(--border); border-radius: 8px; background: var(--bg); display: flex; flex-direction: column; }
.scan-item { padding: 8px 10px; border-bottom: 1px solid var(--border); display: flex; justify-content: space-between; align-items: center; gap: 8px; cursor: pointer; font-size: 12.5px; }
.scan-item:last-child { border-bottom: none; }
.scan-item:hover { background: var(--bg3); }
.scan-item.sel { background: var(--user-bg); border-left: 3px solid var(--accent); }
.scan-path { font-size: 11px; color: var(--muted); white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.btn-pri { background: var(--accent); color: #fff; padding: 8px 16px; border-radius: 8px; font-weight: 600; font-size: 13px; }
.btn-pri:hover { background: var(--accent2); }
.btn-pri:disabled { opacity: .5; cursor: not-allowed; }
.btn-sec { background: var(--bg3); border: 1px solid var(--border); padding: 7px 13px; border-radius: 8px; font-size: 12.5px; }
.btn-sec:hover { border-color: var(--accent); }
.btn-danger { background: rgba(239,68,68,.15); color: #fca5a5; border: 1px solid rgba(239,68,68,.4); padding: 7px 13px; border-radius: 8px; font-size: 12.5px; }
.btn-danger:hover { background: rgba(239,68,68,.28); }
.mdl-msg { font-size: 12px; padding: 8px 10px; border-radius: 8px; display: none; }
.mdl-msg.err { display: block; background: rgba(239,68,68,.14); border: 1px solid rgba(239,68,68,.4); color: #fca5a5; }
.mdl-msg.ok { display: block; background: rgba(34,197,94,.14); border: 1px solid rgba(34,197,94,.4); color: #86efac; }
.mdl-msg.info { display: block; background: rgba(59,130,246,.14); border: 1px solid rgba(59,130,246,.4); color: #93c5fd; }
.mdl-msg.warn { display: block; background: rgba(245,158,11,.14); border: 1px solid rgba(245,158,11,.42); color: #fcd34d; }
.preset-card.loaded { border-color: rgba(34,197,94,.55); border-left: 3px solid var(--green); background: rgba(34,197,94,.07); }
.preset-card.sel:not(.loaded) { border-color: rgba(245,158,11,.65); border-left: 3px solid var(--amber); background: rgba(245,158,11,.08); }
.ptag.loaded { background: rgba(34,197,94,.22); color: #86efac; border-color: rgba(34,197,94,.55); font-weight: 600; }
.ptag.selected { background: rgba(245,158,11,.22); color: #fcd34d; border-color: rgba(245,158,11,.55); font-weight: 600; }
.sb-backdrop { display: none; position: fixed; inset: 0; background: rgba(0,0,0,.55); z-index: 30; }
.sb-backdrop.open { display: block; }
.sb-close { display: none; width: 32px; height: 32px; border-radius: 8px; align-items: center; justify-content: center; color: var(--muted); font-size: 20px; flex-shrink: 0; }
.sb-close:hover { background: var(--bg3); color: var(--text); }
.brand-btn { min-width: 0; max-width: 100%; }
#modelName { white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.composer-wrap { padding-bottom: calc(14px + env(safe-area-inset-bottom)); }
@media (max-width: 768px) {
  .sidebar { position: fixed; inset: 0 auto 0 0; z-index: 40; width: min(82vw, 300px); height: 100%; height: 100dvh; margin-left: 0; transform: translateX(0); transition: transform .22s ease; box-shadow: 4px 0 24px rgba(0,0,0,.5); padding-top: env(safe-area-inset-top); padding-bottom: env(safe-area-inset-bottom); }
  .sidebar.hidden { margin-left: 0; transform: translateX(-105%); pointer-events: none; }
  .sb-close { display: flex; }
  .sb-settings { max-height: 58%; -webkit-overflow-scrolling: touch; }
  .sb-del { opacity: .85; }
  .topbar { min-height: calc(50px + env(safe-area-inset-top)); height: auto; padding: env(safe-area-inset-top) calc(10px + env(safe-area-inset-right)) 0 calc(10px + env(safe-area-inset-left)); gap: 8px; }
  .brand-btn { padding: 5px 8px; font-size: 12.5px; max-width: 52vw; }
  .pills { gap: 4px; flex-wrap: nowrap; }
  .pills .hide-sm { display: none; }
  .pill { font-size: 10.5px; padding: 2px 7px; white-space: nowrap; }
)Q4HTML",
R"Q4HTML(  .chat { padding: 14px 10px; gap: 12px; }
  .chat-inner { gap: 12px; }
  .empty { padding: 24px 8px; }
  .empty h1 { font-size: 20px; }
  .bubble { max-width: 96%; padding: 10px 12px; }
  .md table { display: block; overflow-x: auto; }
  .composer-wrap { padding: 8px calc(10px + env(safe-area-inset-right)) calc(10px + env(safe-area-inset-bottom)) calc(10px + env(safe-area-inset-left)); }
  .composer { gap: 8px; }
  .composer textarea { font-size: 16px; padding: 10px 12px; min-height: 44px; }
  .btn-send { height: 44px; padding: 0 14px; font-size: 14px; }
  .hint .hide-sm { display: none; }
  .hint { justify-content: flex-end; }
  .modal-bg { padding: calc(10px + env(safe-area-inset-top)) calc(10px + env(safe-area-inset-right)) calc(10px + env(safe-area-inset-bottom)) calc(10px + env(safe-area-inset-left)); }
  .modal { padding: 14px; max-height: calc(88dvh - env(safe-area-inset-top) - env(safe-area-inset-bottom)); }
  .modal input, .modal select { font-size: 16px; }
  .grid4 { grid-template-columns: repeat(2, 1fr); }
}
</style>
</head>
)Q4HTML",
// ---- Chunk 1: Body & Markdown Renderer ----
R"Q4HTML(<body>
<div class="sb-backdrop" id="sbBackdrop"></div>
<aside class="sidebar" id="sidebar">
  <div class="sb-top">
    <button class="btn-new" id="btnNew">+ New Chat</button>
    <button class="sb-close" id="btnCloseSb" aria-label="Close sidebar">&times;</button>
  </div>
  <div class="sb-list" id="chatList"></div>
  <div class="sb-settings">
    <h3>Generation Settings</h3>
    <div class="field-row">
      <label for="tgThink">Thinking Mode (&lt;think&gt;)</label>
      <button class="toggle" id="tgThink" aria-label="Toggle Thinking Mode"></button>
    </div>
    <div class="field-row">
      <label for="tgWeb">Web Search &amp; Fetch</label>
      <button class="toggle" id="tgWeb" aria-label="Toggle Web Search and Fetch"></button>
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
    <button class="brand-btn" id="btnModelMgr" title="Load or switch GGUF model">
      <span class="dot" id="statusDot"></span>
      <span id="modelName">Loading...</span>
      <span style="color:var(--muted);font-size:11px">&#9662;</span>
    </button>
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
      <span class="hide-sm">Qwen4-Hyper Local Web UI &middot; OpenAI-compatible SSE</span>
      <span id="liveStat">Ready</span>
    </div>
  </footer>
</div>

<div class="modal-bg" id="mdlBg">
  <div class="modal">
    <div class="modal-hdr">
      <h2>Model Manager</h2>
      <div class="row">
        <button class="btn-sec" id="btnScanTop" title="Rescan presets &amp; models">&#8635;</button>
        <button class="icon-btn" id="btnXModal" title="Close">&times;</button>
      </div>
    </div>
    <div class="field">
      <label>Optimized Presets (Model + Pack + Profile)</label>
      <div class="preset-list" id="presetList"><div class="preset-desc">Loading presets...</div></div>
    </div>
    <details class="adv-box">
      <summary>Custom / Advanced Settings (GGUF &middot; Pack &middot; Profile &middot; Memory)</summary>
      <div class="adv-body">
        <div class="field">
          <label>Model (.gguf)</label>
          <select id="selModel"><option value="">Scanning models...</option></select>
        </div>
        <div class="field">
          <label>Pack Cache (.pack)</label>
          <select id="selPack"><option value="">None (no pack cache)</option></select>
        </div>
        <div class="field">
          <label>Expert Profile (.txt)</label>
          <select id="selProf"><option value="">None</option></select>
        </div>
        <div class="field">
          <label>Scan Folder</label>
          <div class="row">
            <input type="text" id="inScanDir" placeholder="e.g. D:\polystrata\models">
            <button class="btn-sec" id="btnScan">Scan</button>
          </div>
        </div>
        <div class="field">
          <label>Model GGUF Path</label>
          <div class="row"><input type="text" id="inModelPath" placeholder="C:\path\to\model.gguf"></div>
        </div>
        <div class="field">
          <label>Pack Cache Path (.pack)</label>
          <div class="row"><input type="text" id="inPackPath" placeholder="Optional: experts.pack"></div>
        </div>
        <div class="field">
          <label>Expert Profile Path (.txt)</label>
          <div class="row"><input type="text" id="inProfPath" placeholder="Optional: expert-profile.txt"></div>
        </div>
        <div class="grid4">
          <div class="field"><label>VRAM Reserve (MiB)</label><input type="number" id="inVramRes" value="500" min="0" max="16384"></div>
          <div class="field"><label>RAM Budget (0=auto)</label><input type="number" id="inRamExp" value="0" min="0" max="262144"></div>
          <div class="field"><label>Threads (0=auto)</label><input type="number" id="inThreads" value="0" min="0" max="64"></div>
          <div class="field"><label>Max Ctx</label><input type="number" id="inMaxCtx" value="65536" min="512" max="131072"></div>
        </div>
      </div>
    </details>
    <div class="mdl-msg" id="mdlMsg"></div>
    <div class="row" style="justify-content:space-between;margin-top:4px">
      <button class="btn-danger" id="btnUnload">Unload Model</button>
      <div class="row">
        <button class="btn-sec" id="btnCloseMdl">Cancel</button>
        <button class="btn-pri" id="btnLoadMdl">Load Model</button>
      </div>
    </div>
  </div>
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

function copyText(text) {
  if (navigator.clipboard && window.isSecureContext) {
    return navigator.clipboard.writeText(text).catch(() => fallbackCopy(text));
  }
  return Promise.resolve(fallbackCopy(text));
}
function fallbackCopy(text) {
  const ta = document.createElement('textarea');
  ta.value = text;
  ta.style.cssText = 'position:fixed;left:-9999px;top:0;opacity:0';
  document.body.appendChild(ta);
  ta.focus(); ta.select();
  try { document.execCommand('copy'); } catch {}
  document.body.removeChild(ta);
}
window.copyCode = btn => {
  const code = btn.closest('pre').querySelector('code').textContent;
  copyText(code);
  btn.textContent = 'Copied!';
  setTimeout(() => btn.textContent = 'Copy', 1200);
};
)Q4HTML",
// ---- Chunk 2: Chat App & SSE Streaming ----
R"Q4HTML(
const STORE_KEY = 'qwen4_hyper_chats_v1';
const CFG_KEY = 'qwen4_hyper_cfg_v3';
let chats = JSON.parse(localStorage.getItem(STORE_KEY) || '[]');
let cfg = Object.assign({ think: true, web: true, temp: 0.6, topP: 0.95, topK: 20, maxTok: -1, sys: '' }, JSON.parse(localStorage.getItem(CFG_KEY) || '{}'));
let activeId = chats.length ? chats[0].id : null;
let aborter = null;
let modelId = 'qwen4-35b-a3b';
let modelLoaded = false;
let lastHealth = null;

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
  $('tgWeb').classList.toggle('on', !!cfg.web);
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
      if (window.innerWidth <= 768) {
        $('sidebar').classList.add('hidden');
        $('sbBackdrop').classList.remove('open');
      }
    };
    el.appendChild(d);
  }
}

function renderMessages() {
  const c = getActive();
  const box = $('chatBox');
  if (!c.messages.length) {
    if (!modelLoaded) {
      box.innerHTML = `<div class="empty">
        <h1>No Model Loaded</h1>
        <p>Select a Qwen4-35B-A3B GGUF model to load into VRAM / RAM / NVMe.</p>
        <button class="btn-pri" onclick="openModelModal()">Load a Model</button>
      </div>`;
      return;
    }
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
    if (m.streaming) bub.dataset.stream = '1';
    if (m.role === 'user') {
      bub.textContent = m.content;
    } else {
      let inner = '';
      if (m.reasoning || m.streaming) {
        const hide = m.reasoning ? '' : ' style="display:none"';
        const openAttr = (m.streaming && m.reasoning && !m.content) ? ' open' : '';
        inner += `<details class="think" data-role="think"${hide}${openAttr}><summary>&#9889; Thinking${m.streaming && !m.content ? '...' : ''}</summary><div class="think-body">${escHtml(m.reasoning || '')}</div></details>`;
      }
      if (m.tools && m.tools.length) {
        for (const t of m.tools) {
          const ico = t.name === 'web_fetch' ? '&#127760;' : '&#128269;';
          const chCount = t.chars || (t.rawText ? t.rawText.length : 0);
          const st = t.status === 'running' ? ' ...' : (t.status === 'err' ? ' (error)' : (chCount ? ` (${chCount.toLocaleString()} chars)` : ''));
          let body = '';
          if (t.items && t.items.length) {
            body = t.items.map(it => `<div style="margin-bottom:6px"><a href="${escHtml(it.url)}" target="_blank" rel="noopener" style="color:#60a5fa">${escHtml(it.title || it.url)}</a><div style="font-size:11px;color:var(--muted)">${escHtml(it.snippet || '')}</div></div>`).join('');
          } else if (t.summary) {
            body = `<div style="white-space:pre-wrap;font-size:12px">${escHtml(t.summary)}</div>`;
          }
          if (t.rawText) {
            body += `<details style="margin-top:6px"><summary style="cursor:pointer;font-size:11px;color:#60a5fa;user-select:none">送信テキスト全文を表示 (${t.rawText.length.toLocaleString()} chars)</summary><pre style="margin-top:6px;white-space:pre-wrap;word-break:break-word;font-size:11px;line-height:1.45;max-height:320px;overflow:auto;background:rgba(0,0,0,.28);padding:8px;border-radius:6px;color:var(--text)">${escHtml(t.rawText)}</pre></details>`;
          }
          inner += `<details class="think"${t.status === 'running' ? ' open' : ''}><summary>${ico} ${escHtml(t.name)}: ${escHtml(t.arg || '')}${st}</summary><div class="think-body">${body || 'Running...'}</div></details>`;
        }
      }
      inner += `<div class="md" data-role="md">${renderMarkdown(m.content || (m.streaming ? '...' : ''))}</div>`;
      bub.innerHTML = inner;
    }
    wrap.appendChild(bub);
    const meta = document.createElement('div');
    meta.className = 'meta';
    if (m.stats) meta.innerHTML += `<span>${escHtml(m.stats)}</span>`;
    const bCopy = document.createElement('button');
    bCopy.textContent = 'Copy';
    bCopy.onclick = () => { copyText(m.content || ''); bCopy.textContent = 'Copied'; setTimeout(() => bCopy.textContent = 'Copy', 1000); };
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
  if (autoScroll) $('chatScroll').scrollTop = $('chatScroll').scrollHeight;
}

let autoScroll = true;
let streamRaf = 0;
let lastStreamMd = '';
$('chatScroll').addEventListener('scroll', () => {
  const sc = $('chatScroll');
  const gap = sc.scrollHeight - sc.scrollTop - sc.clientHeight;
  autoScroll = gap < 50;
});

function scheduleStreamUpdate(asst) {
  if (streamRaf) return;
  streamRaf = requestAnimationFrame(() => {
    streamRaf = 0;
    const bub = $('chatBox').querySelector('.bubble[data-stream="1"]');
    if (!bub) { renderMessages(); return; }
    const td = bub.querySelector('details[data-role="think"]');
    if (td && asst.reasoning) {
      if (td.style.display === 'none') {
        td.style.display = '';
      }
      const tb = td.querySelector('.think-body');
      if (tb) tb.textContent = asst.reasoning;
      const sm = td.querySelector('summary');
      if (sm) sm.innerHTML = `&#9889; Thinking${!asst.content ? '...' : ''}`;
    }
    const md = bub.querySelector('.md[data-role="md"]');
    const mdSrc = asst.content || '...';
    if (md && mdSrc !== lastStreamMd) {
      lastStreamMd = mdSrc;
      md.innerHTML = renderMarkdown(mdSrc);
    }
    if (autoScroll) $('chatScroll').scrollTop = $('chatScroll').scrollHeight;
  });
}

function renderAll() { renderSidebar(); renderMessages(); }
window.usePrompt = t => { $('promptInput').value = t; sendMessage(); };
)Q4HTML",
R"Q4HTML(
async function pollHealth() {
  try {
    const r = await fetch('/health');
    if (!r.ok) throw 0;
    const d = await r.json();
    const prevLoaded = modelLoaded;
    lastHealth = d;
    modelLoaded = !!d.model_loaded;
    if (d.loading) {
      $('statusDot').className = 'dot warn';
      $('modelName').textContent = 'Loading model...';
      $('pillExperts').textContent = 'Initializing...';
    } else if (modelLoaded) {
      modelId = d.model || modelId;
      $('statusDot').className = 'dot ok';
      $('modelName').textContent = modelId;
      const nvme = Math.max(0, 10240 - (d.vram_experts || 0) - (d.ram_experts || 0));
      $('pillExperts').textContent = `VRAM ${d.vram_experts} | RAM ${d.ram_experts} | NVMe ${nvme}`;
      $('pillCtx').textContent = `Ctx ${d.ctx_pos || 0} / ${d.max_ctx || 65536}`;
    } else {
      $('statusDot').className = 'dot warn';
      $('modelName').textContent = 'No model loaded (click to load)';
      $('pillExperts').textContent = 'No model';
      $('pillCtx').textContent = 'Ctx 0 / 0';
    }
    if (prevLoaded !== modelLoaded) renderMessages();
  } catch {
    $('statusDot').className = 'dot err';
  }
}

function showMdlMsg(type, txt) {
  const el = $('mdlMsg');
  el.className = 'mdl-msg' + (type ? ' ' + type : '');
  el.textContent = txt || '';
}

function openModelModal() {
  $('mdlBg').classList.add('open');
  showMdlMsg('', '');
  if (lastHealth) {
    if (!$('inScanDir').value && lastHealth.models_dir) $('inScanDir').value = lastHealth.models_dir;
    $('inModelPath').value = lastHealth.model_path || '';
    $('inPackPath').value = lastHealth.pack_path || '';
    $('inProfPath').value = lastHealth.profile_path || '';
    if (lastHealth.max_ctx) $('inMaxCtx').value = lastHealth.max_ctx;
    if (lastHealth.threads) $('inThreads').value = lastHealth.threads;
  }
  $('btnUnload').disabled = !modelLoaded;
  doScan();
}
window.openModelModal = openModelModal;

function closeModelModal() {
  $('mdlBg').classList.remove('open');
}

function fillSelect(sel, items, curVal, emptyLabel, labelFn) {
  sel.innerHTML = '';
  if (emptyLabel !== null) {
    const o0 = document.createElement('option');
    o0.value = '';
    o0.textContent = emptyLabel;
    sel.appendChild(o0);
  }
  let matched = false;
  for (const it of items) {
    const o = document.createElement('option');
    o.value = it.path;
    o.textContent = labelFn(it);
    if (curVal && it.path === curVal) { o.selected = true; matched = true; }
    sel.appendChild(o);
  }
  if (curVal && !matched) {
    const oc = document.createElement('option');
    oc.value = curVal;
    const base = curVal.split(/[\\/]/).pop() || curVal;
    oc.textContent = base + ' (current)';
    oc.selected = true;
    sel.appendChild(oc);
  }
}

function normPath(p) {
  return (p || '').replace(/\\/g, '/').toLowerCase();
}

function setSelectVal(sel, val) {
  if (!sel) return;
  const v = val || '';
  for (const o of sel.options) {
    if (o.value === v) { sel.value = v; return; }
  }
  if (v) {
    const oc = document.createElement('option');
    oc.value = v;
    oc.textContent = (v.split(/[\\/]/).pop() || v) + ' (preset)';
    sel.appendChild(oc);
  }
  sel.value = v;
}

function syncSelectionUi() {
  const curModel = normPath($('inModelPath').value.trim());
  const activeModel = (modelLoaded && lastHealth) ? normPath(lastHealth.model_path) : '';
  const isSameAsLoaded = !!(activeModel && curModel && curModel === activeModel);

  const cards = $('presetList').querySelectorAll('.preset-card');
  for (const el of cards) {
    const pModel = normPath(el.dataset.model || '');
    const isLoaded = !!(activeModel && pModel && pModel === activeModel);
    const isSel = !!(curModel && pModel && pModel === curModel);
    el.classList.toggle('loaded', isLoaded);
    el.classList.toggle('sel', isSel);
    const tagsBox = el.querySelector('.preset-tags');
    if (tagsBox) {
      const oldSel = tagsBox.querySelector('.ptag.selected');
      if (oldSel) oldSel.remove();
      const oldLoad = tagsBox.querySelector('.ptag.loaded');
      if (isLoaded && !oldLoad) {
        tagsBox.insertAdjacentHTML('afterbegin', '<span class="ptag loaded">&#9679; Loaded</span>');
      } else if (!isLoaded && oldLoad) {
        oldLoad.remove();
      }
      if (isSel && !isLoaded) {
        tagsBox.insertAdjacentHTML('afterbegin', '<span class="ptag selected">Selected (未ロード)</span>');
      }
    }
  }

  const btn = $('btnLoadMdl');
  if (btn && !btn.disabled) {
    btn.textContent = isSameAsLoaded ? 'Reload Model' : 'Load Selected Model';
  }
  const selName = ($('presetList').querySelector('.preset-card.sel .preset-name')?.textContent)
    || ($('inModelPath').value.trim().split(/[\\/]/).pop()) || '';
  if (isSameAsLoaded) {
    showMdlMsg('ok', `Loaded（現在ロード中）: ${selName || modelId} — VRAM ${lastHealth.vram_experts} / RAM ${lastHealth.ram_experts}`);
  } else if (curModel) {
    showMdlMsg('warn', `Selected のみ（未ロード）: ${selName} — 「Load Selected Model」またはダブルクリックでロードします`);
  } else {
    showMdlMsg('', '');
  }
}

function applyPreset(p, btnEl) {
  $('inModelPath').value = p.model || '';
  $('inPackPath').value = p.pack || '';
  $('inProfPath').value = p.profile || '';
  $('inVramRes').value = (p.vram_reserve_mb !== undefined && p.vram_reserve_mb !== null) ? p.vram_reserve_mb : 250;
  $('inRamExp').value = (p.ram_experts_mb !== undefined && p.ram_experts_mb !== null) ? p.ram_experts_mb : 0;
  $('inThreads').value = (p.threads !== undefined && p.threads !== null) ? p.threads : 0;
  $('inMaxCtx').value = p.max_ctx || 65536;
  setSelectVal($('selModel'), p.model || '');
  setSelectVal($('selPack'), p.pack || '');
  setSelectVal($('selProf'), p.profile || '');
  for (const el of $('presetList').querySelectorAll('.preset-card')) el.classList.remove('sel');
  if (btnEl) btnEl.classList.add('sel');
  syncSelectionUi();
}

async function doScan() {
  const dir = $('inScanDir').value.trim();
  $('selModel').innerHTML = '<option value="">Scanning...</option>';
  $('presetList').innerHTML = '<div style="font-size:12px;color:var(--muted);padding:6px 2px">Loading presets...</div>';
  try {
    const r = await fetch('/api/models/scan', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ dir })
    });
    const d = await r.json();
    if (!r.ok || d.error) throw new Error(d.error || ('HTTP ' + r.status));
    if (d.dir && !$('inScanDir').value.trim()) $('inScanDir').value = d.dir;
    const presets = d.presets || [];
    const models = d.models || [];
    const packs = d.packs || [];
    const profiles = d.profiles || [];

    fillSelect($('selModel'), models, $('inModelPath').value.trim(),
      models.length ? '-- Select a GGUF model --' : 'No .gguf models found',
      m => `${m.name} (${Number(m.size_gb || 0).toFixed(2)} GB)`);
    fillSelect($('selPack'), packs, $('inPackPath').value.trim(),
      'None (no pack cache)',
      p => `${p.name} (${Number(p.size_gb || 0).toFixed(2)} GB)`);
    fillSelect($('selProf'), profiles, $('inProfPath').value.trim(),
      'None',
      p => p.name);

    const plist = $('presetList');
    plist.innerHTML = '';
    if (!presets.length) {
      plist.innerHTML = '<div style="font-size:12px;color:var(--muted);padding:6px 2px">No presets found. Expand Custom / Advanced Settings below to select manually.</div>';
      if (!$('inModelPath').value.trim() && models.length) {
        $('selModel').value = models[0].path;
        $('inModelPath').value = models[0].path;
      }
    } else {
      const curModel = normPath($('inModelPath').value.trim());
      const activeModel = (modelLoaded && lastHealth) ? normPath(lastHealth.model_path) : '';
      let matchedBtn = null;
      let firstOkPreset = null;
      let firstOkBtn = null;
      for (const p of presets) {
        const btn = document.createElement('button');
        btn.type = 'button';
        btn.className = 'preset-card';
        btn.dataset.model = p.model || '';
        const isActive = !!(activeModel && activeModel === normPath(p.model));
        const isCur = !!(curModel && curModel === normPath(p.model));
        if (isActive) btn.classList.add('loaded');
        if (isCur || (!curModel && isActive)) { btn.classList.add('sel'); matchedBtn = btn; }
        const tags = [];
        if (isActive) tags.push('<span class="ptag loaded">&#9679; Loaded</span>');
        else if (isCur) tags.push('<span class="ptag selected">Selected (未ロード)</span>');
        if (!p.model_ok) tags.push('<span class="ptag" style="color:var(--err);border-color:rgba(248,113,113,.4)">Missing</span>');
        if (p.pack) tags.push(`<span class="ptag ${p.pack_ok ? 'ok' : ''}">Pack ${p.pack_ok ? '&#10003;' : '&#10007;'}</span>`);
        if (p.profile) tags.push(`<span class="ptag ${p.profile_ok ? 'ok' : ''}">Profile ${p.profile_ok ? '&#10003;' : '&#10007;'}</span>`);
        tags.push(`<span class="ptag">${Math.round((p.max_ctx || 65536) / 1024)}K</span>`);
        btn.innerHTML = `<div class="preset-top"><span class="preset-name">${escHtml(p.name || p.id || 'Preset')}</span><div class="preset-tags">${tags.join('')}</div></div>`
          + (p.description ? `<div class="preset-desc">${escHtml(p.description)}</div>` : '');
        btn.onclick = () => applyPreset(p, btn);
        btn.ondblclick = () => { applyPreset(p, btn); doLoadModel(); };
        plist.appendChild(btn);
        if (!firstOkPreset && p.model_ok) { firstOkPreset = p; firstOkBtn = btn; }
      }
      if (!matchedBtn && !$('inModelPath').value.trim() && firstOkPreset) {
        applyPreset(firstOkPreset, firstOkBtn);
      } else {
        syncSelectionUi();
      }
    }
  } catch (e) {
    $('selModel').innerHTML = `<option value="">Scan error: ${escHtml(e.message)}</option>`;
    $('presetList').innerHTML = `<div style="font-size:12px;color:var(--err);padding:6px 2px">Scan error: ${escHtml(e.message)}</div>`;
  }
}

async function doLoadModel() {
  const model_path = $('inModelPath').value.trim();
  if (!model_path) { showMdlMsg('err', 'Please enter or select a .gguf model path.'); return; }
  const btn = $('btnLoadMdl');
  btn.disabled = true;
  $('btnUnload').disabled = true;
  showMdlMsg('info', 'Loading model into VRAM / RAM / NVMe... This may take 10-40 seconds.');
  try {
    const body = {
      model_path,
      pack_path: $('inPackPath').value.trim(),
      profile_path: $('inProfPath').value.trim(),
      vram_reserve_mb: Number($('inVramRes').value) || 0,
      ram_experts_mb: Number($('inRamExp').value) || 0,
      threads: Number($('inThreads').value) || 0,
      max_ctx: Number($('inMaxCtx').value) || 65536
    };
    const r = await fetch('/api/model/load', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body)
    });
    const d = await r.json();
    if (!r.ok || d.error) throw new Error((d.error && d.error.message) || d.error || ('HTTP ' + r.status));
    showMdlMsg('ok', `Loaded ${d.model} (VRAM ${d.vram_experts} / RAM ${d.ram_experts} experts)`);
    await pollHealth();
    setTimeout(closeModelModal, 600);
  } catch (e) {
    showMdlMsg('err', 'Load failed: ' + e.message);
    await pollHealth();
  } finally {
    btn.disabled = false;
    $('btnUnload').disabled = !modelLoaded;
  }
}

async function doUnloadModel() {
  if (aborter) aborter.abort();
  $('btnUnload').disabled = true;
  showMdlMsg('info', 'Unloading model and freeing VRAM/RAM...');
  try {
    const r = await fetch('/api/model/unload', { method: 'POST' });
    const d = await r.json();
    if (!r.ok || d.error) throw new Error(d.error || ('HTTP ' + r.status));
    showMdlMsg('ok', 'Model unloaded. VRAM & RAM freed.');
    await pollHealth();
  } catch (e) {
    showMdlMsg('err', 'Unload failed: ' + e.message);
  } finally {
    $('btnUnload').disabled = !modelLoaded;
  }
}

)Q4HTML",
// ---- Chunk 4: Streaming & Web Tool Loop ----
R"Q4HTML(
const WEB_TOOL_SYS = () => `Today is ${new Date().toISOString().slice(0, 10)}.
You have access to the following web tools:
1. web_search: Search the web for up-to-date information. Arguments: {"query": "search query", "max_results": 4}
2. web_fetch: Fetch and read the text content of a webpage URL. Arguments: {"url": "https://..."}

When you need current facts, web pages, or verification, output ONLY a tool call in this exact JSON format and wait for the result:
<tool_call>
{"name": "web_search", "arguments": {"query": "..."}}
</tool_call>
Do not fabricate search results. You may call web_search or web_fetch as many times as needed to gather accurate information. Once you have enough information from <tool_response>, write a complete, clear final answer in the user's language with markdown source links.`;

function parseToolCall(text) {
  const m = text.match(/<tool_call>\s*([\s\S]*?)(?:<\/tool_call>|$)/i);
  if (!m) return null;
  const raw = m[1].trim();
  // 1. JSON format: {"name": "...", "arguments": {...}}
  const s = raw.indexOf('{'), e = raw.lastIndexOf('}');
  if (s >= 0 && e > s) {
    try {
      const j = JSON.parse(raw.slice(s, e + 1));
      if (j.name) {
        return { name: String(j.name).trim(), args: j.arguments || j.args || {}, fullMatch: m[0], rawJson: raw.slice(s, e + 1) };
      }
    } catch {}
  }
  // 2. Qwen native XML format: <function=web_search><parameter=query>...</parameter></function>
  const fm = raw.match(/<function\s*=\s*([a-zA-Z0-9_.-]+)\s*>/i);
  if (fm) {
    const name = fm[1].trim();
    const args = {};
    const re = /<parameter\s*=\s*([a-zA-Z0-9_.-]+)\s*>([\s\S]*?)<\/parameter>/gi;
    let pm;
    while ((pm = re.exec(raw)) !== null) args[pm[1].trim()] = pm[2].trim();
    return { name, args, fullMatch: m[0], rawJson: JSON.stringify({ name, arguments: args }) };
  }
  return null;
}

async function execWebTool(tc, signal) {
  if (tc.name === 'web_search') {
    const query = String(tc.args.query || tc.args.q || '').trim();
    const r = await fetch('/api/tools/web_search', {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ query, max_results: Math.min(Number(tc.args.max_results) || 4, 5) }), signal
    });
    const d = await r.json();
    if (!r.ok || d.error) throw new Error((d.error && d.error.message) || d.error || ('HTTP ' + r.status));
    return { arg: query, items: d.results || [], text: d.text || 'No results.' };
  }
  if (tc.name === 'web_fetch') {
    const url = String(tc.args.url || '').trim();
    const r = await fetch('/api/tools/web_fetch', {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ url, max_chars: 5000 }), signal
    });
    const d = await r.json();
    if (!r.ok || d.error) throw new Error((d.error && d.error.message) || d.error || ('HTTP ' + r.status));
    const hdr = d.title ? `Title: ${d.title}\nURL: ${d.url}\n\n` : `URL: ${d.url}\n\n`;
    return { arg: url, items: [{ title: d.title || url, url: d.url, snippet: (d.content || '').slice(0, 220) }], text: hdr + (d.content || '') };
  }
  throw new Error('Unknown tool: ' + tc.name);
}

function setBusy(busy) {
  const b = $('btnSend');
  b.textContent = busy ? 'Stop' : 'Send';
  b.classList.toggle('stop', busy);
}

async function sendCurrent() {
  const c = getActive();
  const apiMsgs = [];
  const sysParts = [];
  if (cfg.sys && cfg.sys.trim()) sysParts.push(cfg.sys.trim());
  if (cfg.web) sysParts.push(WEB_TOOL_SYS());
  if (sysParts.length) apiMsgs.push({ role: 'system', content: sysParts.join('\n\n') });
  for (const m of c.messages) {
    if (m.apiTurns && m.apiTurns.length) {
      for (const t of m.apiTurns) apiMsgs.push(t);
    } else if (m.role === 'assistant' && m.rawHistory) {
      apiMsgs.push({ role: 'assistant', content: m.rawHistory });
    } else {
      apiMsgs.push({ role: m.role, content: m.content });
    }
  }

  const asst = { role: 'assistant', content: '', reasoning: '', tools: [], apiTurns: [], streaming: true, stats: '' };
  c.messages.push(asst);
  autoScroll = true;
  lastStreamMd = '';
  renderMessages();

  aborter = new AbortController();
  setBusy(true);
  $('liveStat').textContent = 'Prefilling...';
  const t0 = performance.now();
  let tokCount = 0, decodeMs = 0;

  try {
    for (let round = 0; ; round++) {
      let turnContent = '', turnRaw = '';
      if (round > 0) $('liveStat').textContent = 'Prefilling tool result...';
      const payload = {
        model: modelId,
        messages: apiMsgs,
        stream: true,
        temperature: Number(cfg.temp),
        top_p: Number(cfg.topP),
        top_k: Number(cfg.topK),
        enable_thinking: !!cfg.think
      };
      if (cfg.web) payload.stop = ['</tool_call>'];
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
      let turnTok = 0, roundFirstT = 0;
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
            if (j.prefill) {
              const pf = j.prefill;
              const pct = pf.total > 0 ? Math.min(100, Math.round(pf.done * 100 / pf.total)) : 0;
              const spd = pf.tok_s > 0 ? ` · ${Number(pf.tok_s).toFixed(1)} tok/s` : '';
              const cInfo = pf.cached > 0 ? ` · ${pf.cached.toLocaleString()} cached` : '';
              const msg = `Prefilling ${pf.done.toLocaleString()} / ${pf.total.toLocaleString()} tok (${pct}%)${spd}${cInfo}`;
              $('liveStat').textContent = msg;
              const bub = $('chatBox').querySelector('.bubble[data-stream="1"] [data-role="md"]');
              if (bub && !asst.content) {
                bub.innerHTML = `<div style="font-size:12px;color:var(--muted)">${escHtml(msg)}<div style="margin-top:6px;height:4px;background:rgba(255,255,255,.1);border-radius:99px;overflow:hidden"><div style="height:100%;width:${pct}%;background:var(--accent);transition:width .25s ease"></div></div></div>`;
              }
            }
            const ch = j.choices && j.choices[0];
            if (ch && ch.delta) {
              if (ch.delta.reasoning_content) {
                if (!roundFirstT) roundFirstT = performance.now();
                asst.reasoning += ch.delta.reasoning_content;
                turnTok++;
              }
              if (ch.delta.content) {
                if (!roundFirstT) roundFirstT = performance.now();
                turnContent += ch.delta.content;
                asst.content = turnContent.replace(/<tool_call>[\s\S]*$/g, '').trimEnd();
                turnTok++;
              }
              scheduleStreamUpdate(asst);
            }
            if (j.usage && j.usage.completion_tokens) turnTok = j.usage.completion_tokens;
            if (typeof j.raw_output === 'string') turnRaw = j.raw_output;
          } catch {}
        }
        if (roundFirstT) {
          const curDecSec = Math.max((decodeMs + (performance.now() - roundFirstT)) / 1000, 0.001);
          $('liveStat').textContent = `${tokCount + turnTok} tok · ${((tokCount + turnTok) / curDecSec).toFixed(1)} tok/s`;
        }
      }
      if (roundFirstT) decodeMs += (performance.now() - roundFirstT);
      tokCount += turnTok;

      const tc = cfg.web ? parseToolCall(turnContent) : null;
      if (!tc) {
        asst.content = turnContent.trim();
        asst.apiTurns.push({ role: 'assistant', content: turnRaw || asst.content });
        break;
      }

      const tRec = { name: tc.name, arg: tc.args.query || tc.args.url || '', status: 'running', items: [], summary: '' };
      asst.tools.push(tRec);
      asst.content = '';
      $('liveStat').textContent = `Running ${tc.name}...`;
      renderMessages();

      let toolRespText = '';
      try {
        const res = await execWebTool(tc, aborter.signal);
        tRec.arg = res.arg;
        tRec.items = res.items;
        tRec.rawText = res.text || '';
        tRec.chars = tRec.rawText.length;
        tRec.status = 'done';
        toolRespText = res.text;
      } catch (te) {
        tRec.status = 'err';
        tRec.summary = te.message;
        toolRespText = 'Error: ' + te.message;
      }
      renderMessages();

      const asstTurn = { role: 'assistant', content: turnRaw || `<tool_call>\n${tc.rawJson}\n</tool_call>` };
      const userTurn = { role: 'user', content: `<tool_response>\n${toolRespText}\n</tool_response>` };
      apiMsgs.push(asstTurn, userTurn);
      asst.apiTurns.push(asstTurn, userTurn);
      if (asst.reasoning) asst.reasoning += '\n\n';
    }
  } catch (err) {
    if (err.name !== 'AbortError') {
      asst.content += `\n\n[Error: ${err.message}]`;
    }
  } finally {
    if (streamRaf) { cancelAnimationFrame(streamRaf); streamRaf = 0; }
    asst.streaming = false;
    const totalSec = (performance.now() - t0) / 1000;
    const decSec = Math.max(decodeMs / 1000, 0.001);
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
  if (!modelLoaded) { openModelModal(); return; }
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
$('btnModelMgr').onclick = openModelModal;
$('btnCloseMdl').onclick = closeModelModal;
if ($('btnXModal')) $('btnXModal').onclick = closeModelModal;
$('mdlBg').onclick = e => { if (e.target === $('mdlBg')) closeModelModal(); };
$('btnScan').onclick = doScan;
$('btnScanTop').onclick = doScan;
$('selModel').onchange = e => {
  const prev = $('inModelPath').value;
  $('inModelPath').value = e.target.value;
  if (prev && prev !== e.target.value) {
    $('inPackPath').value = '';
    $('selPack').value = '';
  }
  syncSelectionUi();
};
$('inModelPath').oninput = () => syncSelectionUi();
$('selPack').onchange = e => { $('inPackPath').value = e.target.value; };
$('selProf').onchange = e => { $('inProfPath').value = e.target.value; };
$('inScanDir').addEventListener('keydown', e => { if (e.key === 'Enter') { e.preventDefault(); doScan(); } });
$('btnLoadMdl').onclick = doLoadModel;
$('btnUnload').onclick = doUnloadModel;
function setSidebarOpen(open) {
  $('sidebar').classList.toggle('hidden', !open);
  $('sbBackdrop').classList.toggle('open', open && window.innerWidth <= 768);
}
$('btnMenu').onclick = () => setSidebarOpen($('sidebar').classList.contains('hidden'));
$('btnCloseSb').onclick = () => setSidebarOpen(false);
$('sbBackdrop').onclick = () => setSidebarOpen(false);
$('btnNew').onclick = () => {
  if (aborter) aborter.abort();
  const c = { id: 'c_' + Date.now(), title: 'New Chat', messages: [] };
  chats.unshift(c); activeId = c.id; save(); renderAll();
  if (window.innerWidth <= 768) setSidebarOpen(false);
};
if (window.innerWidth <= 768) setSidebarOpen(false);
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
$('tgWeb').onclick = () => { cfg.web = !cfg.web; syncSettingsUI(); save(); };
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
