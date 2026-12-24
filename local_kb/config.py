"""Unified configuration loader for local-memory-kb (zero hardcoded user paths).
Precedence: explicit CLI override > environment variables / .env > config.json > defaults.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import json
import os
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_HOME_DIR = Path.home() / ".local-memory-kb"


def _expand(p: str | Path) -> Path:
    return Path(os.path.expandvars(str(p))).expanduser().resolve()


def load_dotenv(path: Path) -> dict[str, str]:
    """Minimal zero-dependency .env parser."""
    out: dict[str, str] = {}
    if not path.is_file():
        return out
    for raw in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k = k.strip()
        v = v.strip()
        if len(v) >= 2 and v[0] == v[-1] and v[0] in ("'", '"'):
            v = v[1:-1]
        if k:
            out[k] = v
    return out


def default_config_path() -> Path:
    env_cfg = os.environ.get("LOCAL_KB_CONFIG")
    if env_cfg:
        return _expand(env_cfg)
    home_cfg = DEFAULT_HOME_DIR / "config.json"
    if home_cfg.is_file():
        return home_cfg
    repo_cfg = REPO_ROOT / "config" / "config.json"
    if repo_cfg.is_file():
        return repo_cfg
    return home_cfg


@dataclass
class EmbedderConfig:
    provider: str = "none"  # none | local-hash | openai | ollama | cloudflare
    model: str = "text-embedding-3-small"
    dims: int = 1536
    base_url: str = "https://api.openai.com/v1"
    api_key: str = ""
    ollama_base_url: str = "http://127.0.0.1:11434"
    ollama_model: str = "bge-m3"
    cf_account_id: str = ""
    cf_api_token: str = ""
    cf_model: str = "@cf/baai/bge-m3"
    timeout: float = 15.0


@dataclass
class ExtractorConfig:
    enabled: bool = False
    base_url: str = "https://api.openai.com/v1"
    api_key: str = ""
    primary_model: str = "gpt-4o-mini"
    review_model: str = ""
    strict_json_schema: bool = True
    timeout: float = 90.0
    pace_seconds: float = 1.0
    max_rpm: int = 20


@dataclass
class LocalKBConfig:
    config_path: Path = field(default_factory=default_config_path)
    data_dir: Path = field(default_factory=lambda: DEFAULT_HOME_DIR / "data")
    db_path: Path = field(default_factory=lambda: DEFAULT_HOME_DIR / "data" / "kb.sqlite")
    queue_db_path: Path = field(default_factory=lambda: DEFAULT_HOME_DIR / "data" / "hook_queue.sqlite")
    projects_registry: Path = field(default_factory=lambda: DEFAULT_HOME_DIR / "projects.yaml")
    auto_discover_projects: bool = True
    default_scopes: tuple[str, ...] = ("ops", "dev", "personal")
    default_visibility: str = "personal"
    embedder: EmbedderConfig = field(default_factory=EmbedderConfig)
    extractor: ExtractorConfig = field(default_factory=ExtractorConfig)
    http_host: str = "127.0.0.1"
    http_port: int = 18910

    def to_dict(self) -> dict[str, Any]:
        return {
            "data_dir": str(self.data_dir),
            "db_path": str(self.db_path),
            "queue_db_path": str(self.queue_db_path),
            "projects_registry": str(self.projects_registry),
            "auto_discover_projects": self.auto_discover_projects,
            "default_scopes": list(self.default_scopes),
            "default_visibility": self.default_visibility,
            "embedder": {
                "provider": self.embedder.provider,
                "model": self.embedder.model,
                "dims": self.embedder.dims,
                "base_url": self.embedder.base_url,
                "api_key": self.embedder.api_key,
                "ollama_base_url": self.embedder.ollama_base_url,
                "ollama_model": self.embedder.ollama_model,
                "cf_account_id": self.embedder.cf_account_id,
                "cf_api_token": self.embedder.cf_api_token,
                "cf_model": self.embedder.cf_model,
                "timeout": self.embedder.timeout,
            },
            "extractor": {
                "enabled": self.extractor.enabled,
                "base_url": self.extractor.base_url,
                "api_key": self.extractor.api_key,
                "primary_model": self.extractor.primary_model,
                "review_model": self.extractor.review_model,
                "strict_json_schema": self.extractor.strict_json_schema,
                "timeout": self.extractor.timeout,
                "pace_seconds": self.extractor.pace_seconds,
                "max_rpm": self.extractor.max_rpm,
            },
            "http": {
                "host": self.http_host,
                "port": self.http_port,
            },
        }


def load_config(config_path: str | Path | None = None) -> LocalKBConfig:
    cfg_file = _expand(config_path) if config_path else default_config_path()
    raw: dict[str, Any] = {}
    if cfg_file.is_file():
        try:
            loaded = json.loads(cfg_file.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                raw = loaded
        except ValueError:
            raw = {}

    dotenv: dict[str, str] = {}
    for env_candidate in (REPO_ROOT / ".env", cfg_file.parent / ".env"):
        dotenv.update(load_dotenv(env_candidate))

    def _env(key: str, default: str = "") -> str:
        return os.environ.get(key, dotenv.get(key, default)).strip()

    data_dir_str = _env("LOCAL_KB_DATA_DIR") or str(raw.get("data_dir") or (cfg_file.parent / "data"))
    data_dir = _expand(data_dir_str)
    db_path = _expand(_env("LOCAL_KB_DB") or str(raw.get("db_path") or (data_dir / "kb.sqlite")))
    queue_db_path = _expand(_env("LOCAL_KB_QUEUE_DB") or str(raw.get("queue_db_path") or (data_dir / "hook_queue.sqlite")))
    projects_registry = _expand(
        _env("LOCAL_KB_PROJECTS") or str(raw.get("projects_registry") or (cfg_file.parent / "projects.yaml"))
    )

    auto_disc_raw = _env("LOCAL_KB_AUTO_DISCOVER")
    if auto_disc_raw:
        auto_discover = auto_disc_raw.lower() not in ("0", "false", "no", "off")
    else:
        auto_discover = bool(raw.get("auto_discover_projects", True))

    scopes_raw = _env("LOCAL_KB_SCOPES")
    if scopes_raw:
        scopes = tuple(s.strip() for s in scopes_raw.split(",") if s.strip())
    else:
        scopes = tuple(raw.get("default_scopes") or ("ops", "dev", "personal"))

    emb_raw = raw.get("embedder") if isinstance(raw.get("embedder"), dict) else {}
    emb = EmbedderConfig(
        provider=_env("LOCAL_KB_EMBEDDER") or str(emb_raw.get("provider") or "none"),
        model=_env("LOCAL_KB_EMBED_MODEL") or str(emb_raw.get("model") or "text-embedding-3-small"),
        dims=int(_env("LOCAL_KB_EMBED_DIMS") or emb_raw.get("dims") or 1536),
        base_url=_env("LOCAL_KB_OPENAI_BASE_URL") or _env("OPENAI_BASE_URL") or str(emb_raw.get("base_url") or "https://api.openai.com/v1"),
        api_key=_env("LOCAL_KB_OPENAI_API_KEY") or _env("OPENAI_API_KEY") or str(emb_raw.get("api_key") or ""),
        ollama_base_url=_env("OLLAMA_HOST") or _env("LOCAL_KB_OLLAMA_BASE_URL") or str(emb_raw.get("ollama_base_url") or "http://127.0.0.1:11434"),
        ollama_model=_env("LOCAL_KB_OLLAMA_MODEL") or str(emb_raw.get("ollama_model") or "bge-m3"),
        cf_account_id=_env("CF_ACCOUNT_ID") or str(emb_raw.get("cf_account_id") or ""),
        cf_api_token=_env("CF_API_TOKEN") or str(emb_raw.get("cf_api_token") or ""),
        cf_model=_env("LOCAL_KB_CF_EMBED_MODEL") or str(emb_raw.get("cf_model") or "@cf/baai/bge-m3"),
        timeout=float(_env("LOCAL_KB_EMBED_TIMEOUT") or emb_raw.get("timeout") or 15.0),
    )

    ext_raw = raw.get("extractor") if isinstance(raw.get("extractor"), dict) else {}
    ext_enabled_env = _env("LOCAL_KB_EXTRACT_ENABLED")
    ext_enabled = (
        ext_enabled_env.lower() in ("1", "true", "yes", "on")
        if ext_enabled_env
        else bool(ext_raw.get("enabled", False))
    )
    ext = ExtractorConfig(
        enabled=ext_enabled,
        base_url=_env("LOCAL_KB_EXTRACT_BASE_URL") or _env("OPENAI_BASE_URL") or str(ext_raw.get("base_url") or emb.base_url),
        api_key=_env("LOCAL_KB_EXTRACT_API_KEY") or _env("OPENAI_API_KEY") or str(ext_raw.get("api_key") or emb.api_key),
        primary_model=_env("LOCAL_KB_EXTRACT_MODEL") or str(ext_raw.get("primary_model") or "gpt-4o-mini"),
        review_model=_env("LOCAL_KB_EXTRACT_REVIEW_MODEL") or str(ext_raw.get("review_model") or ""),
        strict_json_schema=bool(ext_raw.get("strict_json_schema", True)),
        timeout=float(_env("LOCAL_KB_EXTRACT_TIMEOUT") or ext_raw.get("timeout") or 90.0),
        pace_seconds=float(ext_raw.get("pace_seconds", 1.0)),
        max_rpm=int(ext_raw.get("max_rpm", 20)),
    )

    http_raw = raw.get("http") if isinstance(raw.get("http"), dict) else {}
    return LocalKBConfig(
        config_path=cfg_file,
        data_dir=data_dir,
        db_path=db_path,
        queue_db_path=queue_db_path,
        projects_registry=projects_registry,
        auto_discover_projects=auto_discover,
        default_scopes=scopes,
        default_visibility=str(raw.get("default_visibility") or "personal"),
        embedder=emb,
        extractor=ext,
        http_host=str(http_raw.get("host") or "127.0.0.1"),
        http_port=int(http_raw.get("port") or 18910),
    )


def build_embedder_from_config(cfg: EmbedderConfig, override_provider: str | None = None):
    """Instantiate the configured embedder (returns None when provider='none')."""
    from .embeddings import (
        CloudflareEmbedder,
        LocalHashEmbedder,
        OllamaEmbedder,
        OpenAICompatibleEmbedder,
    )

    provider = (override_provider or cfg.provider or "none").strip().lower()
    if provider == "none":
        return None
    if provider == "local-hash":
        return LocalHashEmbedder(dims=256)
    if provider in ("openai", "openai-compatible"):
        return OpenAICompatibleEmbedder(
            api_key=cfg.api_key or None,
            base_url=cfg.base_url,
            model=cfg.model,
            dims=cfg.dims,
            timeout=cfg.timeout,
        )
    if provider == "ollama":
        return OllamaEmbedder(
            base_url=cfg.ollama_base_url,
            model=cfg.ollama_model,
            timeout=cfg.timeout,
        )
    if provider == "cloudflare":
        return CloudflareEmbedder(
            account_id=cfg.cf_account_id or None,
            api_token=cfg.cf_api_token or None,
            model=cfg.cf_model,
            timeout=cfg.timeout,
        )
    raise ValueError(f"Unsupported embedder provider: {provider}")


def build_extractor_from_config(cfg: ExtractorConfig):
    """Instantiate the generic OpenAI-compatible/Ollama claim extractor."""
    from .extractor import OpenAICompatibleExtractor

    return OpenAICompatibleExtractor(
        base_url=cfg.base_url,
        api_key=cfg.api_key,
        primary_model=cfg.primary_model,
        review_model=cfg.review_model or None,
        strict_json_schema=cfg.strict_json_schema,
        timeout=cfg.timeout,
        pace_seconds=cfg.pace_seconds,
        max_rpm=cfg.max_rpm,
    )
