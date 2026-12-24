"""Self-contained zero-dependency Web Review Console (strict CSP: externalized CSS & JS assets)."""
from __future__ import annotations

WEB_UI_HTML = """<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Local Memory KB — 本地知识库审阅台</title>
<link rel="stylesheet" href="/assets/styles.css" />
</head>
<body>
<header>
  <h1>Local Memory KB · 本地知识库审阅台</h1>
  <div class="stats-bar" id="statsBar">加载中…</div>
</header>
<nav>
  <button class="active" data-tab="search">跨项目检索 &amp; 双跳</button>
  <button data-tab="projects">项目与影响面</button>
  <button data-tab="claims">记忆条目与录入</button>
  <button data-tab="batches">历史导入批次</button>
</nav>
<main>
  <section id="tab-search" class="tab active">
    <div class="row">
      <input type="text" id="qInput" placeholder="输入问题，例如：认证服务部署在哪台机器，如何回滚？" />
      <select id="qProject"><option value="">全部项目</option></select>
      <select id="qLimit"><option value="5">Top 5</option><option value="10">Top 10</option></select>
      <button class="primary" id="btnSearch">检索</button>
    </div>
    <div id="searchStatus"></div>
    <div id="searchGraph" class="graph-box"></div>
    <div id="searchResults"></div>
  </section>

  <section id="tab-projects" class="tab">
    <div class="grid-2" id="projectsGrid"></div>
    <div class="card card-mt">
      <div class="card-head">
        <strong>依赖与影响面分析（硬依赖 vs 开发副本 vs 历史）</strong>
        <div class="row row-tight">
          <input type="text" id="impactEntity" placeholder="实体别名，如 auth-service / postgres" />
          <button class="primary" id="btnImpact">分析影响</button>
        </div>
      </div>
      <div id="impactOut" class="muted">输入服务、主机或组件别名查看依赖分层。</div>
    </div>
  </section>

  <section id="tab-claims" class="tab">
    <div class="card">
      <div class="card-head"><strong>快速记一条记忆</strong><span class="muted" id="remStatus"></span></div>
      <div class="row">
        <select id="remScope"><option value="dev">dev</option><option value="personal">personal</option><option value="ops">ops</option></select>
        <input type="text" id="remProject" placeholder="项目 ID（可选）" class="narrow" />
        <input type="text" id="remSubject" placeholder="主题（如：代码风格 / 数据库）" class="narrow" />
        <input type="text" id="remPredicate" placeholder="属性（如：偏好 / 端口）" class="narrow" />
      </div>
      <div class="row">
        <input type="text" id="remBody" placeholder="记忆内容…" />
        <button class="primary" id="btnRemember">写入记忆</button>
      </div>
    </div>
    <div class="row">
      <select id="claimScope"><option value="">全部作用域</option><option value="dev">dev</option><option value="ops">ops</option><option value="personal">personal</option></select>
      <select id="claimTier"><option value="">全部层级</option><option value="formal">formal</option><option value="memory">memory</option><option value="candidate">candidate</option><option value="insight">insight</option></select>
      <button class="ghost" id="btnReloadClaims">刷新</button>
    </div>
    <div id="claimsList"></div>
  </section>

  <section id="tab-batches" class="tab">
    <div class="row">
      <button class="ghost" id="btnReloadBatches">刷新导入批次与覆盖报告</button>
    </div>
    <div id="batchesList"></div>
  </section>
</main>
<script src="/assets/app.js"></script>
</body>
</html>
"""

WEB_UI_CSS = """:root {
  --bg: #0f1117; --panel: #171a23; --panel-2: #1f2430; --border: #2c3344;
  --text: #e6eaf2; --muted: #9aa4b8; --accent: #5b9bff; --ok: #38d39f;
  --warn: #f5b942; --err: #f06565; --chip: #252c3d;
}
* { box-sizing: border-box; }
body {
  margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "PingFang SC", "Microsoft YaHei", sans-serif;
  background: var(--bg); color: var(--text); line-height: 1.5;
}
header {
  display: flex; align-items: center; justify-content: space-between;
  padding: 14px 24px; background: var(--panel); border-bottom: 1px solid var(--border);
  position: sticky; top: 0; z-index: 10; flex-wrap: wrap; gap: 10px;
}
header h1 { margin: 0; font-size: 16px; font-weight: 600; letter-spacing: 0.2px; }
.stats-bar { display: flex; gap: 14px; font-size: 12px; color: var(--muted); flex-wrap: wrap; }
.stats-bar b { color: var(--text); }
nav {
  display: flex; gap: 6px; padding: 10px 24px; background: var(--panel);
  border-bottom: 1px solid var(--border); flex-wrap: wrap;
}
nav button {
  background: transparent; color: var(--muted); border: 1px solid transparent;
  padding: 6px 14px; border-radius: 6px; cursor: pointer; font-size: 13px;
}
nav button.active { background: var(--panel-2); color: var(--text); border-color: var(--border); }
main { max-width: 1120px; margin: 20px auto; padding: 0 20px 60px; }
.tab { display: none; }
.tab.active { display: block; }
.row { display: flex; gap: 10px; margin-bottom: 14px; flex-wrap: wrap; }
.row-tight { margin-bottom: 0; }
input, select, textarea {
  background: var(--panel); color: var(--text); border: 1px solid var(--border);
  border-radius: 6px; padding: 8px 12px; font-size: 13px;
}
input[type="text"] { flex: 1; min-width: 220px; }
input.narrow { flex: 1; min-width: 150px; }
button.primary {
  background: var(--accent); color: #08101f; border: none; border-radius: 6px;
  padding: 8px 16px; font-weight: 600; cursor: pointer; font-size: 13px;
}
button.ghost {
  background: var(--panel-2); color: var(--text); border: 1px solid var(--border);
  border-radius: 6px; padding: 6px 12px; cursor: pointer; font-size: 12px;
}
button.danger {
  background: #3b1c20; color: #ff9c9c; border: 1px solid #6b2a30;
  border-radius: 6px; padding: 5px 10px; cursor: pointer; font-size: 12px;
}
.card {
  background: var(--panel); border: 1px solid var(--border); border-radius: 8px;
  padding: 14px 16px; margin-bottom: 12px;
}
.card-mt { margin-top: 16px; }
.card-head { display: flex; justify-content: space-between; align-items: center; gap: 10px; flex-wrap: wrap; margin-bottom: 6px; }
.badge {
  display: inline-block; padding: 2px 8px; border-radius: 999px; font-size: 11px;
  background: var(--chip); color: var(--muted); border: 1px solid var(--border);
}
.badge.ok { color: var(--ok); border-color: #215743; background: #132c24; }
.badge.warn { color: var(--warn); border-color: #634918; background: #2d2210; }
.badge.err { color: var(--err); border-color: #6b2a30; background: #2d1417; }
.muted { color: var(--muted); font-size: 12px; }
.mono { font-family: ui-monospace, SFMono-Regular, Consolas, monospace; font-size: 12px; }
.graph-box { display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 12px; }
.edge-pill { background: #182338; border: 1px solid #2b4168; color: #b7d2ff; padding: 4px 10px; border-radius: 6px; font-size: 12px; }
.grid-2 { display: grid; grid-template-columns: repeat(auto-fit, minmax(320px, 1fr)); gap: 12px; }
.mt-sm { margin-top: 6px; }
.my-sm { margin: 6px 0; }
pre { background: #0b0d12; padding: 10px; border-radius: 6px; overflow-x: auto; font-size: 12px; border: 1px solid var(--border); }
"""

WEB_UI_JS = """const api = async (path, opts = {}) => {
  const res = await fetch(path, opts);
  const data = await res.json();
  if (!res.ok) throw new Error(data.message || data.code || String(res.status));
  return data;
};
const esc = s => String(s ?? "").replace(/[&<>"]/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[c]));

document.querySelectorAll("nav button").forEach(btn => {
  btn.addEventListener("click", () => {
    document.querySelectorAll("nav button").forEach(b => b.classList.remove("active"));
    document.querySelectorAll(".tab").forEach(t => t.classList.remove("active"));
    btn.classList.add("active");
    document.getElementById("tab-" + btn.dataset.tab).classList.add("active");
    if (btn.dataset.tab === "claims") loadClaims();
    if (btn.dataset.tab === "batches") loadBatches();
  });
});

async function loadStatsAndProjects() {
  try {
    const [st, pr] = await Promise.all([api("/v1/stats"), api("/v1/projects")]);
    document.getElementById("statsBar").innerHTML =
      `<span>实体 <b>${st.entities}</b></span><span>关系 <b>${st.relations}</b></span>` +
      `<span>活跃条目 <b>${st.active_claims}</b></span><span>索引分片 <b>${st.active_chunks}</b></span>` +
      `<span>墓碑 <b>${st.tombstones}</b></span>`;
    const sel = document.getElementById("qProject");
    sel.innerHTML = `<option value="">全部项目</option>` + pr.projects.map(p => `<option value="${esc(p.project_id)}">${esc(p.name)} (${esc(p.project_id)})</option>`).join("");
    document.getElementById("projectsGrid").innerHTML = pr.projects.length ? pr.projects.map(p => `
      <div class="card">
        <div class="card-head"><strong>${esc(p.name)}</strong><span class="badge">${esc(p.scope)} · ${esc(p.registered ? "已注册" : "自动发现")}</span></div>
        <div class="muted mono">ID: ${esc(p.project_id)} | 实体: ${esc(p.entity_id || "-")}</div>
        ${p.roots.length ? `<div class="muted mt-sm">目录: ${p.roots.map(r => `<code>${esc(r)}</code>`).join(", ")}</div>` : ""}
      </div>`).join("") : `<div class="muted">暂无项目记录，开始对话或配置 projects.yaml 后将自动出现。</div>`;
  } catch (err) {
    document.getElementById("statsBar").textContent = "加载失败: " + err.message;
  }
}

async function runSearch() {
  const q = document.getElementById("qInput").value.trim();
  if (!q) return;
  const pid = document.getElementById("qProject").value;
  const limit = Number(document.getElementById("qLimit").value);
  const data = await api("/v1/search", {
    method: "POST",
    headers: {"Content-Type": "application/json"},
    body: JSON.stringify({query: q, project_id: pid || null, limit})
  });
  const stCls = data.evidence_status === "sufficient" ? "ok" : (data.evidence_status === "insufficient_evidence" ? "warn" : "err");
  document.getElementById("searchStatus").innerHTML =
    `<div class="card"><span class="badge ${stCls}">${esc(data.evidence_status)}</span> ` +
    `<span class="badge">${esc(data.semantic_mode)}</span> ` +
    (data.coverage_gaps.length ? `<span class="badge warn">缺口: ${esc(data.coverage_gaps.join(", "))}</span>` : "") + `</div>`;
  document.getElementById("searchGraph").innerHTML = (data.graph_paths || []).map(g =>
    `<span class="edge-pill">Hop ${g.hop}: ${esc(g.src)} --[${esc(g.rel_type)}/${esc(g.env)}]--> ${esc(g.dst)}</span>`).join("");
  document.getElementById("searchResults").innerHTML = (data.results || []).map((r, i) => `
    <div class="card">
      <div class="card-head">
        <span><b>#${i+1}</b> <span class="badge">${esc(r.origin)}</span> <span class="badge">${esc(r.project_id || r.scope)}</span></span>
        <span class="muted mono">${r.vector_score !== null ? "sim=" + r.vector_score : ""} · ${esc(r.raw_ref || "")}</span>
      </div>
      <div>${esc(r.text)}</div>
    </div>`).join("") || `<div class="muted">无匹配结果。</div>`;
}

async function runImpact() {
  const ent = document.getElementById("impactEntity").value.trim();
  if (!ent) return;
  const d = await api(`/v1/impact?entity=${encodeURIComponent(ent)}`);
  if (!d.entity) { document.getElementById("impactOut").textContent = "未找到实体。"; return; }
  const fmt = arr => arr.length ? arr.map(r => `<span class="edge-pill">${esc(r.src_entity_id)} --[${esc(r.rel_type)}]--> ${esc(r.dst_entity_id)}</span>`).join(" ") : `<span class="muted">无</span>`;
  document.getElementById("impactOut").innerHTML = `
    <div class="my-sm"><b>目标：</b>${esc(d.entity.label)} (<code class="mono">${esc(d.entity.entity_id)}</code>)</div>
    <div class="my-sm"><span class="badge err">硬依赖 (${d.hard_dependents.length})</span> ${fmt(d.hard_dependents)}</div>
    <div class="my-sm"><span class="badge ok">开发副本 / 可选依赖 (${d.soft_or_dev_copies.length})</span> ${fmt(d.soft_or_dev_copies)}</div>
    <div class="my-sm"><span class="badge">历史位置 (${d.historical.length})</span> ${fmt(d.historical)}</div>`;
}

async function loadClaims() {
  const scope = document.getElementById("claimScope").value;
  const tier = document.getElementById("claimTier").value;
  const qs = new URLSearchParams();
  if (scope) qs.set("scope", scope);
  if (tier) qs.set("tier", tier);
  const d = await api("/v1/claims/list?" + qs.toString());
  document.getElementById("claimsList").innerHTML = (d.claims || []).map(c => `
    <div class="card">
      <div class="card-head">
        <span><code class="mono">${esc(c.claim_key)}</code> <span class="badge">r${c.revision}</span> <span class="badge">${esc(c.scope)} / ${esc(c.tier)}</span></span>
        <span class="muted">${esc(c.observed_on || "")} · 独立根证据: ${c.independent_root_count}</span>
      </div>
      <div>${esc(c.body)}</div>
      <div class="muted mono mt-sm">来源: ${esc(c.source_ref)}</div>
    </div>`).join("") || `<div class="muted">暂无条目。</div>`;
}

async function submitRemember() {
  const scope = document.getElementById("remScope").value;
  const project_id = document.getElementById("remProject").value.trim() || null;
  const subject = document.getElementById("remSubject").value.trim();
  const predicate = document.getElementById("remPredicate").value.trim();
  const body = document.getElementById("remBody").value.trim();
  const statusEl = document.getElementById("remStatus");
  if (!subject || !predicate || !body) {
    statusEl.textContent = "请填写主题、属性和记忆内容";
    return;
  }
  try {
    const res = await api("/v1/remember", {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify({scope, project_id, subject, predicate, body})
    });
    statusEl.textContent = `已保存 ${res.claim_key} (r${res.revision})`;
    document.getElementById("remBody").value = "";
    await Promise.all([loadStatsAndProjects(), loadClaims()]);
  } catch (err) {
    statusEl.textContent = "写入失败: " + err.message;
  }
}

async function loadBatches() {
  const d = await api("/v1/batches");
  document.getElementById("batchesList").innerHTML = (d.batches || []).map(b => `
    <div class="card">
      <div class="card-head">
        <span><b>${esc(b.batch_id)}</b> <span class="badge ${b.status === "committed" ? "ok" : "warn"}">${esc(b.status)}</span> <span class="badge">${esc(b.mode)}</span></span>
        ${b.status === "committed" ? `<button class="danger" data-rollback="${esc(b.batch_id)}">撤回此批次</button>` : ""}
      </div>
      <div class="muted mono">来源: ${esc(b.source_id)} · 开始: ${esc(b.started_at)}</div>
      <pre>${esc(JSON.stringify(b.coverage, null, 2))}</pre>
    </div>`).join("") || `<div class="muted">暂无导入批次。</div>`;
}

document.getElementById("batchesList").addEventListener("click", async (ev) => {
  const btn = ev.target.closest("button[data-rollback]");
  if (!btn) return;
  const bid = btn.dataset.rollback;
  if (!confirm(`确认撤回批次 ${bid} 的独有贡献？共享来源和独立手动记录将被保留。`)) return;
  await api("/v1/batches/rollback", {
    method: "POST",
    headers: {"Content-Type": "application/json"},
    body: JSON.stringify({batch_id: bid})
  });
  await Promise.all([loadStatsAndProjects(), loadBatches()]);
});

document.getElementById("btnSearch").addEventListener("click", runSearch);
document.getElementById("qInput").addEventListener("keydown", e => { if (e.key === "Enter") runSearch(); });
document.getElementById("btnImpact").addEventListener("click", runImpact);
document.getElementById("btnReloadClaims").addEventListener("click", loadClaims);
document.getElementById("btnRemember").addEventListener("click", submitRemember);
document.getElementById("btnReloadBatches").addEventListener("click", loadBatches);
loadStatsAndProjects();
"""
