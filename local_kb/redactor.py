"""v2 Three-Tier Segmented Redactor & Privacy Router.
- Preserves developer prose, filenames, versions, and local ports.
- Summarizes fenced code blocks instead of dropping whole turns.
- Redacts credentials/secrets in-place.
- Distinguishes direct user opt-out intent from policy/governance prose.
- Routes high-sensitivity PII/financial/medical content to local_only (never sent to cloud LLM/embedder).
"""
from __future__ import annotations

from dataclasses import dataclass
import re
import unicodedata

XML_WRAP_RE = re.compile(
    r"<(?:environment_context|permissions|INSTRUCTIONS|collaboration_mode|turn_aborted|"
    r"subagent_notification|oai-mem-citation|appshot|system-reminder)[^>]*>.*?"
    r"</(?:environment_context|permissions|INSTRUCTIONS|collaboration_mode|turn_aborted|"
    r"subagent_notification|oai-mem-citation|appshot|system-reminder)>",
    re.DOTALL,
)
SYS_PREFIXES = (
    "# AGENTS.md",
    "# CLAUDE.md",
    "<environment_context>",
    "<permissions",
    "<INSTRUCTIONS>",
    "<subagent_notification>",
    "<system-reminder>",
)

FENCE_RE = re.compile(r"(```|~~~)([^\n]*)\n(.*?)\1", re.DOTALL)

SECRET_PATTERNS: tuple[tuple[re.Pattern, str], ...] = (
    (re.compile(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----.*?-----END [A-Z0-9 ]*PRIVATE KEY-----", re.DOTALL),
     "[REDACTED_PRIVATE_KEY]"),
    (re.compile(r"\b(?:ssh-(?:rsa|ed25519|dss)|ecdsa-sha2-[a-z0-9-]+)\s+AAA[A-Za-z0-9+/=]{16,}"),
     "[REDACTED_SSH_PUBKEY]"),
    (re.compile(r"\b(?:sk-(?:proj-|ant-|live-|test-)?|ghp_|gho_|xox[baprs]-)[A-Za-z0-9_-]{12,}"),
     "[REDACTED_API_KEY]"),
    (re.compile(r"\bBearer\s+[A-Za-z0-9._~+/=-]{12,}", re.I),
     "Bearer [REDACTED_TOKEN]"),
    (re.compile(r"https?://[^\s/:]+:[^\s/@]+@"),
     "https://[REDACTED_CRED]@"),
    (re.compile(r"(?i)\b(?:password|passwd|passphrase|api[-_ ]?key|secret|token|cookie|totp|otp|authorization)\s*[:=]\s*['\"]?[^\s'\",;]{6,}"),
     "[REDACTED_SECRET_ASSIGN]"),
    (re.compile(r"(?:密码|口令|密文|验证码|恢复码|助记词|授权码)\s*[:：=]\s*\S+"),
     "[REDACTED_SECRET_ASSIGN]"),
)

USER_OPTOUT_RE = re.compile(
    r"(?:^|[。！？\n]\s*)(?:请|麻烦|注意)?(?:这[段条轮句次]|本轮|下面|以下|刚才)?[^。！？\n]{0,8}"
    r"(?:不要|别|请勿|不用)(?:再)?(?:记住|记下来|入库|存档|写入记忆|保存这段|做记忆|留档)|"
    r"(?:^|[。！？\n]\s*)(?:本轮|这段|这条)(?:不记忆|不入库|不留档)|"
    r"\b(?:off[- ]the[- ]record|don'?t remember this|do not store this|opt out of memory|no memory for this turn)\b",
    re.I,
)

PII_LOCAL_ONLY_RE = re.compile(
    r"身份证号?|护照号|银行卡号?|信用卡号?|社保号|家庭住址|住宅地址|收货地址|病历|就诊记录|诊断报告|"
    r"(?:真实姓名|手机号|联系电话|工资|月薪|年薪)\s*[:：=]|"
    r"\b(?:passport number|social security|credit card|bank account|home address|medical record)\b|"
    r"(?<!\d)(?:[1-9]\d{5}(?:19|20)\d{2}(?:0[1-9]|1[0-2])(?:0[1-9]|[12]\d|3[01])\d{3}[\dXx])(?!\d)",
    re.I,
)


@dataclass(frozen=True)
class ScreenResult:
    route: str  # 'cloud_ok' | 'local_only' | 'opt_out' | 'sys_wrapper' | 'empty'
    text: str
    code_blocks_summarized: int = 0
    secrets_redacted: int = 0


def _summarize_code_block(match: re.Match) -> str:
    lang = (match.group(2) or "").strip().split()[0] if (match.group(2) or "").strip() else "text"
    body = (match.group(3) or "").strip("\n")
    line_count = len(body.splitlines()) if body.strip() else 0
    return f"[CODE_BLOCK lang={lang} lines={line_count}]"


def screen_message(text: str, role: str, *, max_chars: int = 4000) -> ScreenResult:
    """Screen and segment-redact a single user or assistant message."""
    if not isinstance(text, str) or not text.strip():
        return ScreenResult("empty", "")

    cleaned = text.replace("\r\n", "\n").replace("\r", "\n").strip()
    if role == "user" and any(cleaned.startswith(prefix) for prefix in SYS_PREFIXES):
        return ScreenResult("sys_wrapper", "")

    cleaned = XML_WRAP_RE.sub("", cleaned).strip()
    if not cleaned:
        return ScreenResult("sys_wrapper", "")

    norm = unicodedata.normalize("NFKC", cleaned)

    if role == "user" and USER_OPTOUT_RE.search(norm):
        return ScreenResult("opt_out", "")

    code_count = 0

    def _repl(m: re.Match) -> str:
        nonlocal code_count
        code_count += 1
        return _summarize_code_block(m)

    prose = FENCE_RE.sub(_repl, norm)

    redacted_count = 0
    for pat, repl in SECRET_PATTERNS:
        prose, n = pat.subn(repl, prose)
        redacted_count += n

    route = "local_only" if PII_LOCAL_ONLY_RE.search(prose) else "cloud_ok"

    prose = prose.strip()
    if len(prose) > max_chars:
        cut = prose[:max_chars]
        last_break = max(cut.rfind("\n"), cut.rfind("。"), cut.rfind(". "))
        prose = (cut[: last_break + 1] if last_break > max_chars // 2 else cut).rstrip()

    stripped = re.sub(r"\[CODE_BLOCK[^\]]*\]", "", prose).strip()
    if len(stripped) < 2:
        return ScreenResult("empty", "", code_count, redacted_count)

    return ScreenResult(route, prose, code_count, redacted_count)


@dataclass(frozen=True)
class TurnScreenResult:
    route: str  # 'cloud_ok' | 'local_only' | 'opt_out' | 'empty'
    user_text: str
    assistant_text: str
    code_blocks_summarized: int = 0
    secrets_redacted: int = 0


def screen_turn(user_raw: str, assistant_raw: str, *, max_chars: int = 4000) -> TurnScreenResult:
    """Screen a (user, assistant) turn together."""
    u = screen_message(user_raw, "user", max_chars=max_chars)
    if u.route == "opt_out":
        return TurnScreenResult("opt_out", "", "", u.code_blocks_summarized, u.secrets_redacted)

    a = screen_message(assistant_raw, "assistant", max_chars=max_chars)
    cb = u.code_blocks_summarized + a.code_blocks_summarized
    red = u.secrets_redacted + a.secrets_redacted

    if u.route in ("empty", "sys_wrapper") and a.route in ("empty", "sys_wrapper"):
        return TurnScreenResult("empty", "", "", cb, red)

    route = "local_only" if ("local_only" in (u.route, a.route)) else "cloud_ok"
    return TurnScreenResult(route, u.text, a.text, cb, red)
