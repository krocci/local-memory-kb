# Local Memory KB (`local-memory-kb`)

零外部依赖、纯本地运行的个人 AI 自动记忆与知识库内核，为 **Codex**、**Claude Code** 和 **Antigravity** 提供统一的跨会话长期记忆。

与软件自带的简单摘要记忆或纯文档插件不同，`local-memory-kb` 在本机单文件 SQLite 中提供：

- **零服务器 & 零三方依赖**：仅需 Python 3.11+（标准库 SQLite3 + FTS5 + `http.server`），无需 PostgreSQL、Docker 或云主机。
- **自动无感 Hook 闭环**：提问前 `<40ms` 本地零网络召回上下文；回答结束后自动分段脱敏（剔除 API Key/私钥、处理“不要记住”指令、把隐私路由到 `local_secret`）并异步落盘与建向量。
- **结构化版本记忆 + 双时态 + 证据绑定**：每条记忆带修订号（乐观锁防覆盖）、完整更正/撤回历史、逐字原文证据链，以及 2-hop 实体关系图（`related` / `impact`）。
- **多应用共享同一记忆库**：Codex、Claude Code、Antigravity 同时接入同一份本地 `kb.sqlite`（WAL 模式并发安全）与统一 10 工具 stdio MCP。
- **免维护项目归属**：自动按 Git 根目录或文件夹名识别项目，也支持通过 `projects.yaml` 自定义作用域与跨项目关联。
- **多种语义向量后端可选**：支持 **通用 OpenAI 兼容接口**、**本地 Ollama（纯离线免费）**、**Cloudflare Workers AI**，或零配置退回内置 FTS5 / `local-hash`。
- **历史会话可撤销导入**：支持回溯 Codex（`.jsonl` / `.jsonl.zst`）与 Claude Code（`~/.claude/projects/*/*.jsonl`）历史对话，支持可选 LLM 批提炼与一键 `rollback-batch`。
- **内置本地 Web 审阅台**：纯标准库启动 `http://127.0.0.1:18910/`，可检索、看图谱、手动记一笔、管理与撤回历史导入批次。

---

## 目录结构

```text
local-memory-kb/
├── local_kb/
│   ├── config.py           统一配置加载（CLI > 环境变量/.env > ~/.local-memory-kb/config.json）
│   ├── models.py           领域模型、权限边界、双时态与技术锚点提取
│   ├── storage_sqlite.py   线程安全 SQLite + FTS5 + 向量余弦 + 双时态图存储
│   ├── embeddings.py       OpenAI 兼容 / 本地 Ollama / Cloudflare Workers AI / LocalHash 向量适配
│   ├── retrieval.py        6 步混合检索 + 2-hop 关系展开 + 证据完备性门控
│   ├── projects.py         项目注册表（支持 Git 根目录/文件夹自动发现）与 .knowledge/ 视图渲染
│   ├── redactor.py         v2 三级分段脱敏器与隐私路由（cloud_ok / local_only / opt_out）
│   ├── extractor.py        通用 OpenAI 兼容 / Ollama 严格 Schema 批提取 + 逆序重放保护
│   ├── backfill.py         Codex 与 Claude Code 历史会话可撤销回溯引擎
│   ├── hooks.py            共享本地队列与召回/落盘引擎
│   ├── service.py          统一业务服务层（MCP / HTTP / CLI / Hooks 共用）
│   ├── mcp_server.py       统一 10 工具 stdio MCP 服务
│   ├── api.py              零依赖本地 HTTP REST API (/v1) + 严格 CSP 安全头
│   ├── web_ui.py           内置深色模式本地 Web 审阅台
│   ├── setup_clients.py    Codex / Claude Code / Antigravity 一键初始化与配置生成器
│   └── cli.py              local-kb 命令行入口
├── hooks/
│   ├── codex_hook.py       Codex 生命周期 Hook（UserPromptSubmit / Stop / Interrupt）
│   ├── claude_code_hook.py Claude Code 生命周期 Hook（UserPromptSubmit / Stop / PreToolUse 护栏）
│   └── antigravity_hook.py Antigravity 生命周期 Hook（PreInvocation / Stop / PreToolUse 护栏）
├── config/
│   ├── config.example.json 配置文件模板
│   └── projects.example.yaml 项目注册表模板（可选）
└── tests/                  离线单元测试与集成测试
```

---

## 快速开始（3 分钟上手）

### 第 1 步：初始化本地配置与数据库

进入本仓库目录，选择一种向量方案初始化（默认配置保存在 `~/.local-memory-kb/config.json`，数据库保存在 `~/.local-memory-kb/data/kb.sqlite`）：

```bash
# 方案 A：本地 Ollama（纯离线免费，推荐先执行 `ollama pull bge-m3`）
python -m local_kb.cli init --embedder ollama --ollama-model bge-m3

# 方案 B：OpenAI 或任意 OpenAI 兼容中转/硅基流动等
python -m local_kb.cli init --embedder openai --openai-base-url https://api.openai.com/v1 --openai-model text-embedding-3-small

# 方案 C：Cloudflare Workers AI（免费额度 @cf/baai/bge-m3）
python -m local_kb.cli init --embedder cloudflare

# 方案 D：零配置纯本地全文检索（不需要任何模型或 API Key）
python -m local_kb.cli init --embedder none
```

如使用方案 B 或 C，请在 `~/.local-memory-kb/config.json` 中填入对应凭据，或在 `~/.local-memory-kb/.env` 中配置：

```dotenv
# OpenAI 兼容
OPENAI_BASE_URL=https://api.openai.com/v1
OPENAI_API_KEY=sk-...

# 或 Cloudflare Workers AI
CF_ACCOUNT_ID=...
CF_API_TOKEN=...
```

验证环境：

```bash
python -m local_kb.cli doctor
```

---

### 第 2 步：接入你的 AI 编程工具

内置 `setup-client` 命令可预览配置（不加 `--apply`），确认无误后加 `--apply` 自动合并写入并生成 `.bak` 备份：

```bash
# 1. 接入 Codex（生成/合并 ~/.codex/config.toml 与 ~/.codex/hooks.json）
python -m local_kb.cli setup-client codex
python -m local_kb.cli setup-client codex --apply

# 2. 接入 Claude Code（生成/合并 ~/.claude.json 与 ~/.claude/settings.json）
python -m local_kb.cli setup-client claude-code
python -m local_kb.cli setup-client claude-code --apply

# 3. 接入 Antigravity（生成 ~/.gemini/config/plugins/local-memory-kb/ 插件包）
python -m local_kb.cli setup-client antigravity
python -m local_kb.cli setup-client antigravity --apply
```

重启对应的客户端后，即同时获得：
- **自动记忆 Hook**：每轮对话前自动按上下文召回相关历史与事实；每轮结束后后台脱敏写入记忆库。
- **10 个 MCP 工具**：`get_context`、`search`、`related`、`impact`、`get_claim`、`get_history`、`list_projects`、`remember`、`write_claim`、`revise_memory`。

---

### 第 3 步：打开本地 Web 审阅台（可选）

```bash
python -m local_kb.cli serve-http
# 浏览器打开 http://127.0.0.1:18910/
```

可在浏览器中执行跨项目检索、查看依赖影响面、手动写入记忆、以及查看或一键撤回历史导入批次。

---

## 历史会话回溯与批提炼

支持把电脑上已有的 Codex 和 Claude Code 历史对话导入记忆库（所有导入按 `batch_id` 追踪，随时可无损撤回）：

```bash
# 1. 预演扫描（只统计不写入）
python -m local_kb.cli backfill-codex --batch-id codex-init --dry-run
python -m local_kb.cli backfill-claude --batch-id claude-init --dry-run

# 2. 导入历史对话与向量（默认跳过 Codex guardian 子代理与 Claude Code sidechain）
python -m local_kb.cli backfill-codex --batch-id codex-init --limit-threads 50
python -m local_kb.cli backfill-claude --batch-id claude-init --limit-sessions 50

# 3. 如已在 config.json 配置 extractor，可加 --extract 同步提炼结构化 Claim
python -m local_kb.cli backfill-claude --batch-id claude-extract-01 --limit-sessions 20 --extract

# 4. 对某次导入不满意？随时一键撤回该批次独有记录
python -m local_kb.cli rollback-batch claude-init
```

> 注：如果 Codex 归档文件包含 `.jsonl.zst`，可选安装 `pip install zstandard` 或确保系统 PATH 中有 `zstd` 命令；若未安装，加 `--skip-zst` 可跳过压缩归档。

---

## 隐私保护机制

1. **原位密钥脱敏**：私钥、SSH 公钥、常见 API Key（`sk-` / `ghp_` / `Bearer` 等）、`password=...` 在写入前自动替换为 `[REDACTED_*]`。
2. **随时说“不要记住”**：在对话中说“这段不要记住 / 本轮不入库 / off the record”，Hook 与回溯引擎会直接丢弃该轮，不落库。
3. **敏感信息本地隔离（`local_secret`）**：命中身份证号、银行卡、家庭住址等高敏信息时，自动标记为 `local_secret`——**严禁**发送到任何远端云端 Embedding 或 LLM 接口（仅本地 Ollama / LocalHash 可在本机内处理）。

---

## 常用 CLI 命令

```bash
# 手动记录一条记忆
python -m local_kb.cli remember --scope dev --project my-app --subject "数据库" --predicate "版本" --body "使用 PostgreSQL 17"

# 跨项目混合检索
python -m local_kb.cli search "数据库版本"

# 查看当前目录上下文
python -m local_kb.cli context --cwd .

# 运行全部自动化测试
python -m unittest discover -s tests -v
```
