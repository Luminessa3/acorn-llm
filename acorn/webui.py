"""
acorn.webui — 内置 Web 界面（零依赖、离线可用）
================================================
给 `acorn serve` 提供开箱即用的浏览器界面:
  - 纯 HTML + 原生 JS, 无任何 CDN/外链/构建工具 -> 完全离线可用(本地产品的底线)
  - 流式输出(SSE via fetch + ReadableStream) + 停止生成(AbortController)
  - 贴图/拖图 -> 多模态 image_url 通道
  - 会话级 KV 复用(X-Acorn-Session) -> 多轮不重算
  - 多会话(本地存储) / 模型热切换 / 能效档位 / 系统提示词
  - 明暗主题 + 移动端适配
"""
from __future__ import annotations

UI_HTML = r"""<!DOCTYPE html>
<html lang="zh-CN" data-theme="dark">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1,viewport-fit=cover">
<meta name="color-scheme" content="dark light">
<link rel="icon" href="data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 32 32'%3E%3Ccircle cx='16' cy='16' r='13' fill='%235ee6a8'/%3E%3C/svg%3E">
<title>Acorn · 本地 AI</title>
<style>
:root{
  --bg:#0d0f13; --bg2:#12151b; --panel:#161a21; --panel2:#1b2029; --line:#252b36;
  --fg:#e8ebf1; --fg2:#aab3c2; --dim:#79839a; --acc:#5ee6a8; --acc2:#5eead4;
  --warn:#fbbf24; --err:#f87171; --code:#0a0c10;
  --shadow:0 8px 28px rgba(0,0,0,.42); --r:12px;
}
html[data-theme="light"]{
  --bg:#f6f7f9; --bg2:#eceef2; --panel:#fff; --panel2:#f0f2f6; --line:#dfe3ea;
  --fg:#141821; --fg2:#414b5c; --dim:#6b7686; --code:#f3f5f8;
  --shadow:0 6px 20px rgba(20,25,35,.10);
}
*{box-sizing:border-box}
html,body{height:100%;margin:0}
body{background:var(--bg);color:var(--fg);font:15px/1.65 -apple-system,BlinkMacSystemFont,"Segoe UI","PingFang SC","Microsoft YaHei",sans-serif;
  display:flex;flex-direction:column;-webkit-font-smoothing:antialiased}
button,select,input,textarea{font:inherit;color:var(--fg)}
button{cursor:pointer;background:var(--panel2);border:1px solid var(--line);border-radius:9px;padding:6px 11px;transition:.15s}
button:hover:not(:disabled){border-color:var(--acc);background:color-mix(in srgb,var(--panel2) 80%,var(--acc) 20%)}
button:disabled{opacity:.45;cursor:not-allowed}
button.primary{background:linear-gradient(180deg,#2b8f66,#1f7452);border-color:#2f9a6d;color:#f2fff9;font-weight:600}
html[data-theme="light"] button.primary{background:linear-gradient(180deg,#247a56,#1a6344);color:#fff}
button.primary:hover:not(:disabled){background:linear-gradient(180deg,#32a475,#24805a)}
html[data-theme="light"] button.primary:hover:not(:disabled){background:linear-gradient(180deg,#2b9468,#1f7452)}
#libbtn{display:none}
button.ghost{background:transparent;border-color:transparent;color:var(--dim)}
button.ghost:hover{color:var(--fg);border-color:var(--line);background:var(--panel2)}
input,select,textarea{background:var(--panel2);border:1px solid var(--line);border-radius:9px;padding:8px 10px;outline:none}
input:focus,select:focus,textarea:focus{border-color:#3f8f6e}
select{cursor:pointer}
select option,select optgroup{background:var(--panel);color:var(--fg)}

/* ---------- 顶栏 ---------- */
header{display:flex;align-items:center;gap:10px;padding:10px 16px;border-bottom:1px solid var(--line);
  background:var(--panel);position:sticky;top:0;z-index:20}
.brand{display:flex;align-items:center;gap:8px;font-weight:700;letter-spacing:.3px}
.brand .dot{width:9px;height:9px;border-radius:50%;background:var(--acc);box-shadow:0 0 10px var(--acc)}
.brand small{font-weight:400;color:var(--dim);font-size:12px}
.pill{font-size:11.5px;color:var(--fg2);border:1px solid var(--line);padding:3px 9px;border-radius:999px;white-space:nowrap}
.pill.ok{color:var(--acc);border-color:var(--acc)}
.spacer{flex:1}

/* ---------- 布局 ---------- */
main{flex:1;display:flex;min-height:0}
#col{flex:1;min-width:0;display:flex;flex-direction:column}
#side{width:250px;border-right:1px solid var(--line);background:var(--bg2);display:flex;flex-direction:column;
  transition:margin-left .2s}
#side h4{margin:0;padding:12px 14px 6px;font-size:11px;letter-spacing:1.2px;color:var(--dim);text-transform:uppercase}
#convList{flex:1;overflow-y:auto;padding:0 8px 8px}
.conv{padding:8px 10px;border-radius:9px;cursor:pointer;margin:2px 0;display:flex;align-items:center;gap:6px;font-size:13.5px}
.conv:hover{background:var(--panel2)}
.conv.active{background:var(--panel);outline:1px solid var(--line)}
.conv .ct{flex:1;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.conv .ctime{font-size:10.5px;color:var(--dim);flex:none}
.conv .del{opacity:0;color:var(--dim);flex:none}
.conv:hover .del{opacity:1}
.conv .del:hover{color:var(--err)}
.newconv{margin:8px 10px}

#chat{flex:1;overflow-y:auto;padding:26px 22px 40px;scroll-behavior:smooth}
.wrap{max-width:860px;margin:0 auto}
.empty{text-align:center;color:var(--dim);padding:12vh 20px}
.empty h2{color:var(--fg);font-size:22px;margin:0 0 8px}
.empty code{background:var(--panel2);padding:2px 7px;border-radius:6px}
.hintrow{margin-top:18px;display:flex;gap:8px;justify-content:center;flex-wrap:wrap}
.chip{background:var(--panel);border:1px solid var(--line);border-radius:999px;padding:6px 12px;font-size:12.5px;color:var(--fg2);cursor:pointer}
.chip:hover{border-color:#3f8f6e;color:var(--fg)}

/* ---------- 消息 ---------- */
.msg{margin:0 auto 22px;max-width:860px;animation:fade .18s ease}
@keyframes fade{from{opacity:0;transform:translateY(4px)}to{opacity:1;transform:none}}
.role{display:flex;align-items:center;gap:8px;font-size:11.5px;color:var(--dim);margin-bottom:7px;letter-spacing:.6px;text-transform:uppercase}
.role .av{width:20px;height:20px;border-radius:6px;display:grid;place-items:center;font-size:10px;font-weight:700;color:#0d0f13}
.role.u .av{background:var(--fg2)}
.role.a .av{background:var(--acc)}
.role .acts{margin-left:auto;display:flex;gap:2px;opacity:0;transition:.15s}
.msg:hover .role .acts{opacity:1}
.role .acts button{padding:3px 7px;font-size:11px;border-radius:7px}
.body{white-space:pre-wrap;word-break:break-word}
.user .body{background:var(--panel);border:1px solid var(--line);border-radius:var(--r);padding:12px 15px;
  box-shadow:var(--shadow);display:inline-block;max-width:min(100%,760px)}
.bot .body{padding:2px 0}
.bot .body>p:first-child{margin-top:0}
.bot .body h1,.bot .body h2,.bot .body h3{color:var(--acc);margin:18px 0 8px;line-height:1.35}
.bot .body h1{font-size:1.3em}.bot .body h2{font-size:1.18em}.bot .body h3{font-size:1.06em}
.bot .body code{background:var(--code);padding:1.5px 6px;border-radius:6px;font-size:.9em;border:1px solid var(--line)}
.bot .body pre{background:var(--code);border:1px solid var(--line);border-radius:var(--r);padding:12px 14px;overflow-x:auto;position:relative}
.bot .body pre code{background:none;border:0;padding:0;font-size:.88em}
.bot .body pre .cp{position:absolute;right:8px;top:8px;font-size:11px;padding:2px 7px;border-radius:6px;background:var(--panel2);border:1px solid var(--line);opacity:0;transition:.15s}
.bot .body pre:hover .cp{opacity:1}
.bot .body strong{color:#fff;font-weight:650}
html[data-theme="light"] .bot .body strong{color:#0b0f16}
.bot .body em{color:var(--acc2)}
.bot .body a{color:var(--acc2)}
.bot .body ul,.bot .body ol{padding-left:22px;margin:.5em 0}
.bot .body li{margin:3px 0}
.bot .body blockquote{border-left:3px solid var(--line);margin:.6em 0;padding:2px 0 2px 12px;color:var(--fg2)}
.bot .body hr{border:0;border-top:1px solid var(--line);margin:16px 0}
.think{border-left:2px solid var(--line);color:var(--dim);padding:2px 0 2px 13px;margin-bottom:9px;white-space:pre-wrap;font-size:.9em}
.think .tag{font-size:10px;letter-spacing:1.1px;color:var(--warn);display:block;margin-bottom:2px}
details.think{border-left:2px solid var(--warn);margin-bottom:9px;font-size:.88em}
details.think summary{cursor:pointer;color:var(--warn);font-size:11px;letter-spacing:1px;padding:4px 0 4px 13px;user-select:none}
details.think summary:hover{text-decoration:underline}
details.think .think-body{color:var(--dim);padding:4px 0 4px 13px;white-space:pre-wrap;max-height:300px;overflow-y:auto;line-height:1.55}
.cursor{display:inline-block;width:8px;height:15px;background:var(--acc);vertical-align:-2px;animation:bl 1s steps(2) infinite;border-radius:1px}
@keyframes bl{50%{opacity:0}}
.imgprev{max-width:220px;border-radius:10px;border:1px solid var(--line);margin-top:8px;display:block}

/* ---------- 侧栏(设置) ---------- */
aside{width:300px;border-left:1px solid var(--line);background:var(--bg2);padding:14px 16px;overflow-y:auto}
aside h4{margin:18px 0 9px;font-size:11px;letter-spacing:1.2px;color:var(--dim);text-transform:uppercase}
aside h4:first-child{margin-top:0}
.row{display:flex;align-items:center;justify-content:space-between;gap:10px;margin:9px 0}
.row label{font-size:13px;color:var(--fg2)}
.row input,.row select{width:132px}
.kv{font-size:12.5px;color:var(--dim);line-height:1.85}
.kv b{color:var(--fg2);font-weight:600}
.lib{font-size:13px;padding:8px 10px;border:1px solid var(--line);border-radius:9px;margin:6px 0;cursor:pointer;display:flex;justify-content:space-between;gap:8px;align-items:center}
.lib:hover{border-color:#3f8f6e}
.lib small{color:var(--dim);font-size:11px}
.lib.cur{border-color:var(--acc);color:var(--acc)}
.lib .tag{display:inline-block;background:var(--acc);color:#fff;font-size:10px;padding:1px 5px;border-radius:5px;margin-right:5px;vertical-align:1px;letter-spacing:.5px}
aside h4 button.ghost{margin-left:6px;padding:1px 7px;font-size:12px;line-height:1.4}

/* ---------- 输入区 ---------- */
footer{border-top:1px solid var(--line);background:var(--panel);padding:12px 22px 14px;flex:none}
.fwrap{max-width:860px;margin:0 auto;width:100%}
#inbox{display:flex;gap:9px;align-items:flex-end;background:var(--panel);border:1px solid var(--line);
  border-radius:14px;padding:7px 7px 7px 13px;transition:.15s}
#inbox:focus-within{border-color:#3f8f6e;box-shadow:0 0 0 3px rgba(94,230,168,.08)}
#in{flex:1;resize:none;border:0;background:none;padding:6px 0;min-height:26px;max-height:190px;line-height:1.55}
#in:focus{outline:none}
#send{padding:8px 15px;border-radius:10px}
#stop{display:none;padding:8px 14px;border-radius:10px;color:var(--err);border-color:var(--err)}
.busy #stop{display:block}.busy #send{display:none}
#thumbs{display:flex;gap:8px;margin-top:9px;flex-wrap:wrap}
#thumbs img{max-width:132px;border-radius:9px;border:1px solid var(--line)}
.meta{display:flex;gap:14px;align-items:center;margin-top:8px;font-size:11.5px;color:var(--dim);flex-wrap:wrap}
.meta .sys{max-width:100%;font-family:ui-monospace,Menlo,Consolas,monospace}

/* ---------- 弹层 ---------- */
#mask{position:fixed;inset:0;background:rgba(0,0,0,.55);display:none;place-items:center;z-index:50;padding:20px}
#mask.on{display:grid}
.modal{background:var(--panel);border:1px solid var(--line);border-radius:16px;padding:20px;max-width:560px;width:100%;box-shadow:var(--shadow)}
.modal h3{margin:0 0 12px;font-size:16px}
.modal textarea{width:100%;min-height:120px;resize:vertical}
.modal .row2{display:flex;gap:9px;justify-content:flex-end;margin-top:14px}

@media(max-width:1000px){
  /* 窄屏: 右侧栏收成抽屉(否则手机上根本没有切模型的入口) */
  aside{display:none;position:fixed;top:0;right:0;bottom:0;width:min(320px,86vw);z-index:40;
    border-left:1px solid var(--line);box-shadow:var(--shadow);overflow-y:auto;padding-bottom:20px}
  aside.on{display:block}
  #libbtn{display:inline-flex}
}
@media(max-width:760px){
  #side{position:fixed;inset:0 auto 0 0;z-index:30;margin-left:-260px;box-shadow:var(--shadow)}
  #side.on{margin-left:0}
  #chat{padding:16px 13px 30px}
  header{padding:9px 10px;gap:6px}
  .brand small{display:none}
  footer{padding:10px 12px}
  /* 顶栏在窄屏放不下: 次要控件让位, 能效档位移到设置弹层(功能不丢) */
  #pillNet{display:none}
  #pillModel{max-width:40vw;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
  #eco{display:none}
  header .spacer{min-width:4px}
}
</style>
</head>
<body>
<header>
  <button class="ghost" id="menu" title="会话列表">☰</button>
  <div class="brand"><span class="dot"></span>Acorn <small>· 本地 AI 运行时</small></div>
  <span class="pill" id="pillModel">…</span>
  <span class="pill ok" id="pillNet">本机 · 离线</span>
  <span class="spacer"></span>
  <select id="eco" title="能效档位">
    <option value="whisper">静音 2线程</option>
    <option value="balanced" selected>均衡 4线程</option>
    <option value="turbo">全速 全核</option>
  </select>
  <button class="ghost" id="theme" title="主题">◐</button>
  <button class="ghost" id="libbtn" title="模型与设置">▤</button>
  <button class="ghost" id="setbtn" title="设置">⚙</button>
</header>
<main>
  <div id="side">
    <button class="newconv" id="newconv">＋ 新对话</button>
    <h4>会话</h4>
    <div id="convList"></div>
  </div>
  <div id="col">
    <section id="chat"><div class="wrap" id="msgs"></div></section>
    <footer>
      <div class="fwrap">
        <div id="inbox">
          <textarea id="in" rows="1" placeholder="问点什么…（Ctrl+Enter 发送，可粘贴/拖入图片）"></textarea>
          <button class="primary" id="send">发送</button>
          <button id="stop">停止</button>
        </div>
        <div id="thumbs"></div>
        <div class="meta">
          <span id="stat">就绪</span>
          <span id="speed"></span>
          <span class="sys" id="syshint"></span>
        </div>
      </div>
    </footer>
  </div>
  <aside>
    <h4>模型</h4>
    <div class="kv" id="info">…</div>
    <h4>本地模型库 <button class="ghost" id="librefresh" title="重新扫描磁盘（训练完新模型会出现在这里）">↻</button></h4>
    <div id="lib"></div>
    <h4>快捷键</h4>
    <div class="kv">Ctrl+Enter 发送 · Esc 停止<br>Shift+Enter 换行 · Ctrl+K 新对话</div>
  </aside>
</main>
<div id="mask"><div class="modal">
  <h3>设置</h3>
  <div class="row"><label>系统提示词</label></div>
  <textarea id="sys" placeholder="（可选）例如：你是一个简洁的中文助手"></textarea>
  <div class="row" style="margin-top:10px"><label>温度</label><input id="temp" type="number" value="0.7" step="0.1" min="0" max="2"></div>
  <div class="row"><label>回答上限 tok</label><input id="maxtok" type="number" value="1024" step="256" min="64" max="32768"></div>
  <div class="row"><label>能效档位</label>
    <select id="eco2"><option value="whisper">静音 2线程</option>
      <option value="balanced" selected>均衡 4线程</option><option value="turbo">全速 全核</option></select></div>
  <div class="row2"><button id="sysclose">关闭</button><button class="primary" id="syssave">保存</button></div>
</div></div>
<script>
const $=s=>document.querySelector(s), $$=s=>[...document.querySelectorAll(s)];
const LS='acorn.convs';
let convs=JSON.parse(localStorage.getItem(LS)||'[]'), cur=convs[0]?.id||null, images=[], busy=false, ctrl=null;

/* ---------- 会话 ---------- */
function save(){ try{ localStorage.setItem(LS,JSON.stringify(convs)); }
  catch(e){ /* 图片太多会超配额: 提示但不崩 */ $('#stat').textContent='会话存储已满(图片过多)'; } }
function newConv(){
  const c={id:'c'+Date.now().toString(36),t:new Date().toLocaleString('zh-CN',{month:'numeric',day:'numeric',hour:'2-digit',minute:'2-digit'}),h:[]};
  convs.unshift(c); cur=c.id; save(); renderSide(); renderMsgs();
}
function renderSide(){
  $('#convList').innerHTML=convs.map(c=>
    `<div class="conv ${c.id===cur?'active':''}" data-id="${c.id}" title="${esc(c.t)}">
       <span class="ct">${esc(preview(c))}</span>
       <span class="ctime">${esc(c.t.split(' ').pop()||'')}</span>
       <span class="del" data-del="${c.id}">✕</span></div>`).join('')
    || '<div class="kv" style="padding:8px">还没有会话</div>';
  $$('#convList .conv').forEach(e=>e.onclick=()=>{cur=e.dataset.id;renderSide();renderMsgs();});
  $$('#convList .del').forEach(e=>e.onclick=ev=>{ev.stopPropagation();
    convs=convs.filter(c=>c.id!==e.dataset.del); if(cur===e.dataset.del)cur=convs[0]?.id||null;
    save();renderSide();renderMsgs();});
}
function preview(c){
  const u=(c.h||[]).find(m=>m.r==='u'&&m.t);
  const s=u?u.t:('新对话');
  return s.length>16? s.slice(0,16)+'…' : s;
}
function conv(){ return convs.find(c=>c.id===cur) || (convs[0]||(newConv(),convs[0])); }
function esc(s){return String(s).replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;')}
function fmtBot(t){
  const p=splitThink(t||'');
  let h='';
  if(p.think) h+=`<div class="think"><span class="tag">思考</span>${esc(p.think)}</div>`;
  if(p.answer) h+=md(p.answer);
  return h;
}

/* ---------- Markdown ---------- */
function md(t){
  t=esc(t);
  const blocks=[];
  t=t.replace(/```(\w*)\n([\s\S]*?)```/g,(m,l,c)=>{blocks.push(c);return '\u0000B'+(blocks.length-1)+'\u0000';});
  t=t.replace(/`([^`\n]+)`/g,'<code>$1</code>')
     .replace(/\*\*([^*\n]+)\*\*/g,'<strong>$1</strong>')
     .replace(/(^|[^*\w])\*([^*\n]+)\*/g,'$1<em>$2</em>')
     .replace(/\[([^\]]+)\]\(([^)\s]+)\)/g,(m,txt,url)=>{
        const u=/^(https?:|mailto:)/i.test(url) ? url : '#';
        return `<a href="${esc(u)}" target="_blank" rel="noopener noreferrer">${txt}</a>`;})
     .replace(/^&gt; (.*)$/gm,'<blockquote>$1</blockquote>')
     .replace(/^#{1,3} (.*)$/gm,(m,h)=>`<h${h.length}>${h}</h${h.length}>`)
     .replace(/^\s*[-*] (.*)$/gm,'<li>$1</li>')
     .replace(/(<li>[\s\S]*?<\/li>)/g,'<ul>$1</ul>')
     .replace(/^\s*(\d+)\. (.*)$/gm,'<li>$2</li>')
     .replace(/(<li>[\s\S]*?<\/li>)/g,'<ul>$1</ul>')
     .replace(/^---+$/gm,'<hr>')
     .replace(/\u0000B(\d+)\u0000/g,(m,i)=>{const c=blocks[+i];
        return '<pre><button class="cp" onclick="navigator.clipboard?.writeText(this.dataset.c)">复制</button><code>'+c+'</code></pre>';});
  return t;
}

/* ---------- 渲染 ---------- */
function renderMsgs(){
  const box=$('#msgs'), c=conv();
  if(!c.h.length){
    box.innerHTML=`<div class="empty"><h2>本地模型，直接开聊</h2>
      <div>模型完全在你的机器上运行 · 无账号 · 无云端 · 断网可用</div>
      <div class="hintrow">
        <div class="chip" data-p="介绍一下你自己">介绍一下你自己</div>
        <div class="chip" data-p="写一段 Python 代码，快速排序">写一段 Python 代码</div>
        <div class="chip" data-p="用一句话解释量子纠缠">解释量子纠缠</div>
      </div></div>`;
    $$('.chip').forEach(e=>e.onclick=()=>{$('#in').value=e.dataset.p;send();});
    return;
  }
  box.innerHTML=c.h.map(m=>{
    if(m.r==='u') return `<div class="msg user"><div class="role u"><span class="av">你</span></div>
      <div class="body">${md(m.t)}${m.img?m.img.map(u=>`<img class="imgprev" src="${u}">`).join(''):''}</div></div>`;
    return `<div class="msg bot"><div class="role a"><span class="av">AI</span>
      <span class="acts"><button data-copy="${esc(m.t).replace(/"/g,'&quot;')}">复制</button>
      <button data-regen="${m.idx}">重发</button></span></div>
      <div class="body">${fmtBot(m.t)}</div></div>`;
  }).join('');
  $$('[data-copy]').forEach(e=>e.onclick=()=>navigator.clipboard?.writeText(e.dataset.copy));
  $$('[data-regen]').forEach(e=>e.onclick=()=>regen(+e.dataset.regen));
  box.scrollTop=1e9;
}

/* ---------- 对话 ---------- */
function buildHist(c, sys){
  const msgs=(sys?[{role:'system',content:sys}]:[]);
  c.h.slice(0,-1).forEach(m=>{                       // 去掉最后一条(正在生成的)
    msgs.push(m.r==='u'
      ? {role:'user', content:(m.img&&m.img.length)
          ? [{type:'text',text:m.t},...m.img.map(u=>({type:'image_url',image_url:{url:u}}))]
          : m.t}
      : {role:'assistant', content:m.t});
  });
  return msgs;
}
async function send(){
  if(busy) return;
  const inp=$('#in'), text=inp.value.trim();
  if(!text && !images.length) return;
  busy=true; document.body.classList.add('busy');
  inp.value=''; inp.style.height='auto';
  const sys=$('#sys').value.trim();
  const c=conv();
  c.h.push({r:'u',t:text,img:images.slice()}); save(); renderSide();
  const bot={r:'a',t:'',idx:c.h.length}; c.h.push(bot); save();
  renderMsgs();                    // 先渲染出助手占位, 否则 paint() 找不到 .msg.bot
  images=[]; $('#thumbs').innerHTML='';
  await runStream(buildHist(c, sys), bot, c.id);
}
async function regen(idx){
  if(busy) return;
  const c=conv();
  // idx 指向那条助手消息: 丢掉它和之后的, 保留它上面的用户消息(不重复提问)
  c.h=c.h.slice(0, idx);
  const bot={r:'a',t:'',idx:c.h.length}; c.h.push(bot); save();
  busy=true; document.body.classList.add('busy');
  renderMsgs();
  await runStream(buildHist(c, $('#sys').value.trim()), bot, c.id);
}
async function runStream(hist, bot, convId){
  let raw='', t0=Date.now(), ntok=0;
  ctrl=new AbortController();
  try{
    const r=await fetch('/v1/chat/completions',{method:'POST',signal:ctrl.signal,
      headers:{'Content-Type':'application/json','X-Acorn-Session':'web-'+cur},
      body:JSON.stringify({model:'m',messages:hist,stream:true,
        temperature:+$('#temp').value,max_tokens:+$('#maxtok').value})});
    if(!r.ok) throw new Error('HTTP '+r.status);
    if(!r.body) throw new Error('浏览器不支持流式响应');
    const rd=r.body.getReader(), dec=new TextDecoder(); let buf='';
    while(true){
      const {done,value}=await rd.read(); if(done) break;
      buf+=dec.decode(value,{stream:true});
      let i;
      while((i=buf.indexOf('\n\n'))>=0){
        const chunk=buf.slice(0,i); buf=buf.slice(i+2);
        if(!chunk.startsWith('data: ')) continue;
        const p=chunk.slice(6); if(p==='[DONE]') continue;
        try{ const o=JSON.parse(p);
          const d=o.choices?.[0]?.delta?.content||'';
          if(d){ raw+=d; ntok++; bot.t=raw; paint(bot, convId); }
        }catch(e){}
      }
    }
    $('#speed').textContent=(ntok/Math.max(0.001,(Date.now()-t0)/1000)).toFixed(1)+' tok/s';
    $('#stat').textContent='完成';
  }catch(e){
    if(e.name==='AbortError'){ $('#stat').textContent='已停止'; }
    else { bot.t=bot.t||('请求失败: '+e); $('#stat').textContent='失败: '+e; }
  }finally{
    busy=false; document.body.classList.remove('busy'); ctrl=null; save();
    paint(bot, convId, true);
  }
}
function splitThink(t){
  // 拆 <think>...</think>: 返回 {think, answer}
  const open='<think>', close='</think>';
  let think='', answer=t;
  const i=t.indexOf(open);
  if(i>=0){
    const j=t.indexOf(close,i);
    if(j>=0){
      think=t.slice(i+open.length,j);
      answer=t.slice(j+close.length);
    }else{
      think=t.slice(i+open.length); answer='';
    }
  }
  return {think:think.trim(), answer:answer.trim()};
}
function fmtBot(t, streaming){
  const p=splitThink(t||'');
  let h='';
  if(p.think){
    // <details>: 完成后收起(默认), 点开可看; 流式时展开(用户实时看到思考)
    h+=`<details class="think"${streaming?' open':''}><summary>思考过程</summary><div class="think-body">${esc(p.think)}</div></details>`;
  }
  if(p.answer) h+=md(p.answer);
  return h;
}
function paint(bot, convId, done){
  if(convId && cur!==convId) return;
  const c=conv(); const b=bot||c.h[c.h.length-1]; if(!b) return;
  const els=$$('#msgs .msg.bot'); const last=els[els.length-1];
  if(!last) return;
  let h=fmtBot(b.t||'', !done);
  if(!done) h+='<span class="cursor"></span>';
  last.querySelector('.body').innerHTML=h;
  $('#chat').scrollTop=1e9;
}

/* ---------- 事件 ---------- */
$('#send').onclick=send;
$('#stop').onclick=()=>{ ctrl&&ctrl.abort(); };
$('#in').addEventListener('keydown',e=>{
  if(e.key==='Enter'&&(e.ctrlKey||e.metaKey)){e.preventDefault();send();}
  if(e.key==='Escape'&&ctrl){ctrl.abort();}
  if(e.key==='Enter'&&!e.shiftKey&&!e.ctrlKey&&!e.metaKey){e.preventDefault();send();}
});
$('#in').addEventListener('input',e=>{e.target.style.height='auto';
  e.target.style.height=Math.min(e.target.scrollHeight,190)+'px';});
document.addEventListener('keydown',e=>{ if(e.key==='Escape'){ $('#mask').classList.remove('on'); } });
$('#newconv').onclick=newConv;
$('#menu').onclick=()=>$('#side').classList.toggle('on');
$('#libbtn').onclick=()=>$('aside').classList.toggle('on');
document.addEventListener('click',e=>{      // 点抽屉外关闭
  const a=$('aside'); if(a.classList.contains('on') && !a.contains(e.target)
      && e.target.id!=='libbtn') a.classList.remove('on');
});
$('#setbtn').onclick=()=>{ $('#sys').value=localStorage.getItem('acorn.sys')||'';
  $('#eco2').value=$('#eco').value; $('#mask').classList.add('on'); };
$('#sysclose').onclick=()=>$('#mask').classList.remove('on');
$('#syssave').onclick=()=>{ localStorage.setItem('acorn.sys',$('#sys').value); $('#mask').classList.remove('on'); };
$('#theme').onclick=()=>{ const h=document.documentElement;
  h.dataset.theme=h.dataset.theme==='dark'?'light':'dark';
  localStorage.setItem('acorn.theme',h.dataset.theme); };
document.documentElement.dataset.theme=localStorage.getItem('acorn.theme')||'dark';
async function setEco(level){
  try{
    const r=await fetch('/api/eco',{method:'POST',
      headers:{'Content-Type':'application/json'},body:JSON.stringify({level})});
    const j=await r.json();
    $('#stat').textContent=j.ok?('能效档位 -> '+level):('切换失败: '+(j.error?.message||''));
    $('#eco').value=level; $('#eco2').value=level;
  }catch(x){ $('#stat').textContent='切换失败: '+x; }
}
$('#eco').onchange=e=>setEco(e.target.value);
$('#eco2').onchange=e=>setEco(e.target.value);

/* 图片: 粘贴 + 拖拽 */
function addImg(file){ const fr=new FileReader();
  fr.onload=()=>{ images.push(fr.result);
    $('#thumbs').innerHTML=images.map(u=>`<img src="${u}">`).join(''); };
  fr.readAsDataURL(file); }
window.addEventListener('paste',e=>{ const it=[...(e.clipboardData?.items||[])].filter(i=>i.type.startsWith('image/'));
  if(!it.length) return; e.preventDefault(); it.forEach(i=>addImg(i.getAsFile())); });
window.addEventListener('dragover',e=>e.preventDefault());
window.addEventListener('drop',e=>{ e.preventDefault();
  [...(e.dataTransfer?.files||[])].filter(f=>f.type.startsWith('image/')).forEach(addImg); });

/* ---------- 启动 ---------- */
if(window.matchMedia && matchMedia('(max-width:760px)').matches){
  $('#in').placeholder='问点什么…（可粘贴图片）';
}
async function boot(){
  try{
    const m=await(await fetch('/v1/models')).json();
    $('#pillModel').textContent=(m.data[0]||{}).id||'model';
    const s=await(await fetch('/api/show')).json();
    $('#info').innerHTML='<b>版本</b> '+(s.version||'?')
      +'<br><b>参数</b> '+(s.parameters||'?').toLocaleString()
      +'<br><b>常驻</b> '+((s.resident_bytes||0)/1048576).toFixed(0)+' MB'
      +'<br><b>内核</b> '+(s.kernel?.avx2?'AVX2 ':'')+(s.kernel?.threads||'?')+' 线程';
  }catch(e){ $('#pillNet').textContent='API 异常'; $('#pillNet').className='pill';
    $('#info').innerHTML='<b style="color:var(--err)">连不上本地服务</b><br>'+esc(String(e).slice(0,120)); }
  try{
    await renderLib();
  }catch(e){ $('#lib').innerHTML='<div class="kv">模型库读取失败</div>'; }
}
async function renderLib(){
  const lib=await(await fetch('/api/library')).json();
  const cur=$('#pillModel').textContent;
  $('#lib').innerHTML=(lib.models||[]).map(x=>
    `<div class="lib ${x.name===cur?'cur':''}" data-p="${esc(x.path)}">
       <span>${x.is_tuned?'<b class="tag">微调</b>':''}${esc(x.name)}<br><small>${esc(x.file||'')} · ${(x.size/1048576).toFixed(0)} MB</small></span>
     <button data-load="${esc(x.path)}">载入</button></div>`).join('')
    ||'<div class="kv">未找到 .acorn 文件</div>';
  $$('[data-load]').forEach(e=>e.onclick=async ev=>{ ev.stopPropagation();
    if(busy){ $('#stat').textContent='正在生成中, 先停止再切模型'; return; }
    const btn=e; btn.disabled=true; btn.textContent='载入中…';
    $('#stat').textContent='载入模型中(大模型可能需要 10~60 秒)…';
    try{
      const r=await fetch('/api/load',{method:'POST',headers:{'Content-Type':'application/json'},
        body:JSON.stringify({path:e.dataset.load})});
      if(!r.ok) throw new Error('HTTP '+r.status);
      const j=await r.json();
      $('#stat').textContent=j.ok?('已切换 -> '+j.model):('失败: '+(j.error?.message||''));
      if(j.ok){ $('#pillModel').textContent=j.model; boot(); }
    }catch(err){
      $('#stat').textContent='载入失败: '+err;
      btn.disabled=false; btn.textContent='载入';
    }
    });
}
// 自动发现新模型: 命令行训练完成后, 页面无需手动刷新就会出现它
let libSeen='';
async function watchLib(){
  try{
    const lib=await(await fetch('/api/library')).json();
    const paths=(lib.models||[]).map(x=>x.path).join('|');
    if(libSeen && paths!==libSeen){
      const added=(lib.models||[]).filter(x=>!libSeen.split('|').includes(x.path));
      if(added.length){
        $('#stat').textContent='发现新模型: '+added.map(x=>x.name).join(', ')+' (右侧模型库点"载入")';
        renderLib();
      }
    }
    libSeen=paths;
  }catch(e){}
}
$('#librefresh').onclick=async()=>{
  const b=$('#librefresh'); b.disabled=true;
  try{ await renderLib(); $('#stat').textContent='模型库已刷新'; }
  catch(e){ $('#stat').textContent='刷新失败: '+e; }
  b.disabled=false;
};
setInterval(watchLib, 12000);
if(!convs.length) newConv(); else renderSide();
renderMsgs(); boot();
watchLib();
</script>
</body>
</html>
"""

__all__ = ["UI_HTML"]
