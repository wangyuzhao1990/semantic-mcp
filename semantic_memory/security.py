"""安全与隐私：脱敏、输入校验、scope 隔离校验。"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Iterable, Mapping

SCOPE_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
PROJECT_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")

KINDS = ("working", "episodic", "semantic", "procedural")
STATUSES = ("active", "superseded", "invalidated", "archived")
VALIDATIONS = ("verified", "hypothesis", "observation")
SOURCE_TYPES = (
    "manual",
    "document",
    "url",
    "code",
    "commit",
    "issue",
    "test",
    "experiment",
    "tool_output",
    "conversation",
    "hook",
    "compaction",
    "conclusion",
    "import",
    "reference",
)


class ValidationError(ValueError):
    """输入校验失败（MCP 层会转换为工具错误或 -32602）。"""

    def __init__(self, message: str, field: str | None = None) -> None:
        super().__init__(message)
        self.field = field


class ScopeError(PermissionError):
    """scope 越权或不在服务端白名单内。"""


class ConflictError(ValidationError):
    """乐观并发冲突（expected_version 与当前版本不一致）或幂等键复用冲突。"""


class NotFoundError(ValidationError):
    """按 ID 查询的记录不存在（或不属于当前 scope）。"""


# ---- 脱敏规则 ----
# 顺序很重要：先处理私钥块与带键名的赋值，再处理裸 Token / 卡号 / 身份证号。

_PEM_RE = re.compile(
    r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----.*?-----END [A-Z0-9 ]*PRIVATE KEY-----",
    re.DOTALL,
)
_BEARER_RE = re.compile(r"(?i)\b(Bearer|Basic)\s+[A-Za-z0-9._~+/=-]{8,}")
_URL_SECRET_RE = re.compile(
    r"(?i)([?&](?:api[_-]?key|access[_-]?token|token|secret|password|key)=)([^&#\s]+)"
)
_ASSIGN_SECRET_RE = re.compile(
    r"""(?ix)
    (?P<prefix>
        ["']?
        (?:api[_-]?key|apikey|access[_-]?key|secret[_-]?key|client[_-]?secret|private[_-]?key|
           password|passwd|pwd|secret|token|auth[_-]?token|refresh[_-]?token|session[_-]?token|
           authorization)
        ["']?
        \s*[:=]\s*
    )
    (?P<quote>["']?)
    (?P<value>[^\s"'&,;}\]]{3,})
    (?P=quote)
    """
)
_KNOWN_KEY_RES = (
    (re.compile(r"\bsk-(?:proj-|ant-)?[A-Za-z0-9_-]{12,}\b"), "[REDACTED:api_key]"),
    (re.compile(r"\b(?:ghp|gho|ghs|ghu|github_pat)_[A-Za-z0-9_]{16,}\b"), "[REDACTED:github_token]"),
    (re.compile(r"\bAKIA[0-9A-Z]{16}\b"), "[REDACTED:aws_access_key]"),
    (re.compile(r"\bxox[baprs]-[A-Za-z0-9-]{10,}\b"), "[REDACTED:slack_token]"),
    (re.compile(r"\bhf_[A-Za-z0-9]{20,}\b"), "[REDACTED:hf_token]"),
    (re.compile(r"\bAIza[0-9A-Za-z_-]{20,}\b"), "[REDACTED:google_api_key]"),
)
_BANK_CARD_RE = re.compile(r"(?<!\d)(?:\d[ -]?){15,18}\d(?!\d)")
_ID_NUMBER_RE = re.compile(r"(?<![0-9A-Za-z])\d{17}[\dXx](?![0-9A-Za-z])")
_JWT_RE = re.compile(r"\beyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\b")
_EMAIL_RE = re.compile(r"\b([A-Za-z0-9._%+-])([A-Za-z0-9._%+-]*)@([A-Za-z0-9.-]+\.[A-Za-z]{2,})\b")


@dataclass
class RedactionResult:
    text: str
    counts: dict[str, int]

    @property
    def redacted(self) -> bool:
        return any(self.counts.values())


def _luhn_valid(digits: str) -> bool:
    if not digits.isdigit() or not 13 <= len(digits) <= 19:
        return False
    total = 0
    for idx, ch in enumerate(reversed(digits)):
        n = ord(ch) - 48
        if idx % 2 == 1:
            n *= 2
            if n > 9:
                n -= 9
        total += n
    return total % 10 == 0


def redact_text(text: str) -> RedactionResult:
    """把常见秘密/个人敏感信息替换为占位符，返回脱敏文本与命中计数。

    规则覆盖：PEM 私钥、Bearer/Basic、URL 查询参数中的 token、key=value 形式的
    password/token/secret/api_key、常见云厂商/GitHub/OpenAI Token、JWT、银行卡号
    （Luhn 校验）、18 位身份证号、邮箱局部掩码。
    """
    if not text:
        return RedactionResult(text or "", {})
    counts: dict[str, int] = {}
    result = str(text)

    def _sub(pattern: re.Pattern[str], repl: Any, label: str) -> None:
        nonlocal result
        new, n = pattern.subn(repl, result)
        if n:
            counts[label] = counts.get(label, 0) + n
            result = new

    _sub(_PEM_RE, "[REDACTED:private_key]", "private_key")
    # Bearer/Basic 必须先于 key=value 规则处理，避免只替换掉 "Bearer" 而留下真正的凭证。
    _sub(_BEARER_RE, lambda m: f"{m.group(1)} [REDACTED:token]", "bearer")

    def _assign_repl(match: re.Match[str]) -> str:
        whole = match.group(0)
        value = match.group("value")
        if value.startswith("[REDACTED"):
            return whole
        prefix = match.group("prefix")
        quote = match.group("quote")
        return f"{prefix}{quote}[REDACTED:credential]{quote}"

    _sub(_ASSIGN_SECRET_RE, _assign_repl, "credential")
    _sub(_URL_SECRET_RE, lambda m: f"{m.group(1)}[REDACTED:token]", "url_token")

    for pattern, placeholder in _KNOWN_KEY_RES:
        label = placeholder.strip("[]").replace("REDACTED:", "")
        _sub(pattern, placeholder, label)
    _sub(_JWT_RE, "[REDACTED:jwt]", "jwt")

    # 只对通过 Luhn 校验的 13–19 位数字串（可含空格/连字符）脱敏，避免误伤普通长数字。
    card_hits = 0

    def _card_cb(match: re.Match[str]) -> str:
        nonlocal card_hits
        raw = match.group(0)
        digits = re.sub(r"\D", "", raw)
        if _luhn_valid(digits):
            card_hits += 1
            return "[REDACTED:bank_card]"
        return raw

    result = _BANK_CARD_RE.sub(_card_cb, result)
    if card_hits:
        counts["bank_card"] = counts.get("bank_card", 0) + card_hits
    _sub(_ID_NUMBER_RE, "[REDACTED:id_number]", "id_number")

    def _email_repl(match: re.Match[str]) -> str:
        first = match.group(1)
        return f"{first}***@{match.group(3)}"

    _sub(_EMAIL_RE, _email_repl, "email")
    return RedactionResult(text=result, counts=counts)


def redact_value(value: Any) -> tuple[Any, dict[str, int]]:
    """递归脱敏 JSON 兼容结构中的字符串。"""
    counts: dict[str, int] = {}

    def _merge(c: dict[str, int]) -> None:
        for key, n in c.items():
            counts[key] = counts.get(key, 0) + n

    def _walk(item: Any, key_hint: str | None = None) -> Any:
        if isinstance(item, str):
            if key_hint and key_hint.lower() in {
                "password",
                "passwd",
                "pwd",
                "secret",
                "token",
                "api_key",
                "apikey",
                "access_key",
                "authorization",
                "private_key",
                "client_secret",
            } and item.strip():
                if not item.startswith("[REDACTED"):
                    counts[key_hint.lower()] = counts.get(key_hint.lower(), 0) + 1
                    return "[REDACTED:credential]"
                return item
            res = redact_text(item)
            _merge(res.counts)
            return res.text
        if isinstance(item, Mapping):
            return {str(k): _walk(v, str(k)) for k, v in item.items()}
        if isinstance(item, (list, tuple)):
            return [_walk(v, None) for v in item]
        return item

    return _walk(value), counts


# ---- 校验 ----

def validate_scope_name(scope: str, field: str = "scope") -> str:
    value = (scope or "").strip()
    if not value or not SCOPE_RE.match(value):
        raise ValidationError(f"{field} 非法：只允许 1–64 位字母/数字/._-，且以字母或数字开头", field)
    return value


def validate_project_name(project: str, field: str = "project") -> str:
    value = (project or "").strip()
    if not value or not PROJECT_RE.match(value):
        raise ValidationError(f"{field} 非法：只允许 1–64 位字母/数字/._-，且以字母或数字开头", field)
    return value


def ensure_scope_allowed(scope: str | None, default_scope: str, allowed_scopes: Iterable[str]) -> str:
    """服务端强制 scope 校验：未指定用默认 scope；指定值必须在白名单内。"""
    resolved = validate_scope_name(scope) if scope not in (None, "") else default_scope
    allowed = set(str(s) for s in allowed_scopes) | {default_scope}
    if resolved not in allowed:
        raise ScopeError(f"scope {resolved!r} 不在服务端允许列表内，拒绝跨 scope 访问")
    return resolved


def clean_text(value: Any, max_chars: int, field: str, required: bool = False) -> str:
    if value is None:
        if required:
            raise ValidationError(f"{field} 为必填项", field)
        return ""
    if not isinstance(value, (str, int, float)):
        raise ValidationError(f"{field} 必须是字符串", field)
    text = str(value).replace("\r\n", "\n").replace("\r", "\n").strip()
    if required and not text:
        raise ValidationError(f"{field} 不能为空", field)
    if len(text) > max_chars:
        raise ValidationError(f"{field} 超过长度上限 {max_chars} 字符", field)
    return text


def clean_list(value: Any, field: str, max_items: int = 32, max_item_chars: int = 200) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        raw: list[Any] = [part.strip() for part in value.split(",") if part.strip()]
    elif isinstance(value, (list, tuple)):
        raw = list(value)
    else:
        raise ValidationError(f"{field} 必须是字符串数组", field)
    result: list[str] = []
    for item in raw:
        if isinstance(item, (dict, list, tuple, set)):
            raise ValidationError(f"{field} 的元素必须是字符串", field)
        text = str(item).strip()
        if not text:
            continue
        if len(text) > max_item_chars:
            text = text[:max_item_chars]
        if text not in result:
            result.append(text)
        if len(result) >= max_items:
            break
    return result


def clean_source(source: Any) -> dict[str, Any]:
    """校验并规范化来源。支持 ``{"type": ..., "url"/"ref": ...}`` 或字符串简写。"""
    if source is None or source == "":
        return {"type": "manual", "ref": "unspecified"}
    if isinstance(source, str):
        source = {"type": "manual", "ref": source.strip()[:500]}
    if not isinstance(source, Mapping):
        raise ValidationError("source 必须是对象或字符串", "source")
    src = dict(source)
    src_type = str(src.get("type") or "manual").strip().lower()
    if src_type not in SOURCE_TYPES:
        raise ValidationError(f"source.type 不支持：{src_type}；可选 {', '.join(SOURCE_TYPES)}", "source")
    src["type"] = src_type
    for key in ("url", "ref", "file", "session_id", "tool", "tool_use_id", "event"):
        if key in src and src[key] is not None:
            val = str(src[key]).strip()
            if len(val) > 2000:
                raise ValidationError(f"source.{key} 过长（上限 2000 字符）", "source")
            src[key] = val
    url = src.get("url")
    if url:
        low = url.lower()
        if not (low.startswith("http://") or low.startswith("https://")):
            raise ValidationError("source.url 只允许 http:// 或 https://", "source")
    return src


def clean_confidence(value: Any) -> float:
    if value is None or value == "":
        return 0.6
    try:
        num = float(value)
    except (TypeError, ValueError) as exc:
        raise ValidationError("confidence 必须是 0–1 之间的数字", "confidence") from exc
    if not 0.0 <= num <= 1.0:
        raise ValidationError("confidence 必须在 0–1 之间", "confidence")
    return num


def validate_enum(value: Any, allowed: Iterable[str], field: str, default: str) -> str:
    if value is None or value == "":
        return default
    text = str(value).strip().lower()
    if text not in set(allowed):
        raise ValidationError(f"{field} 不支持：{text}；可选 {', '.join(allowed)}", field)
    return text
