"""安全与隐私：敏感信息脱敏、输入校验、scope 白名单。"""

from __future__ import annotations

import pytest

from semantic_memory.security import (
    ConflictError,
    ScopeError,
    ValidationError,
    clean_confidence,
    clean_list,
    clean_source,
    clean_text,
    ensure_scope_allowed,
    redact_text,
    redact_value,
    validate_enum,
    validate_project_name,
    validate_scope_name,
)


def test_redact_known_api_keys_and_tokens():
    text = (
        "openai sk-abcdefghijklmnopqrstuvwxyz123456 "
        "github ghp_abcdefghijklmnopqrstuvwxyz123456 "
        "aws AKIAABCDEFGHIJKLMNOP "
        "slack xoxb-1234567890-abcdefghij "
        "hf hf_abcdefghijklmnopqrstuvwxyz "
        "google AIzaSyA1234567890abcdefghijk"
    )
    res = redact_text(text)
    assert res.redacted
    for secret in ("sk-abc", "ghp_", "AKIA", "xoxb-", "hf_abc", "AIza"):
        assert secret not in res.text
    assert res.text.count("[REDACTED:") >= 6
    assert sum(res.counts.values()) >= 6


def test_redact_bearer_basic_and_pem():
    text = (
        "Authorization: Bearer abcdefghijklmnop1234567890\n"
        "Basic dXNlcjpwYXNzd29yZA==\n"
        "-----BEGIN RSA PRIVATE KEY-----\nMIIEowIBAAKCAQEA\n-----END RSA PRIVATE KEY-----"
    )
    res = redact_text(text)
    assert "abcdefghijklmnop1234567890" not in res.text
    assert "dXNlcjpwYXNzd29yZA==" not in res.text
    assert "MIIEowIBAAKCAQEA" not in res.text
    assert "[REDACTED:private_key]" in res.text
    assert res.counts.get("private_key") == 1


def test_redact_assignments_and_url_tokens():
    text = "api_key=mysecretvalue password: hunter2 token=abc123456 https://x.test/cb?access_token=topsecret123&x=1"
    res = redact_text(text)
    assert "mysecretvalue" not in res.text
    assert "hunter2" not in res.text
    assert "abc123456" not in res.text
    assert "topsecret123" not in res.text
    assert "x=1" in res.text


def test_redact_jwt_id_number_email():
    jwt = "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.abcdefghijklmnopqrstuvwxyz"
    text = f"jwt={jwt} 身份证 11010519491231002X 邮箱 alice.smith@example.com"
    res = redact_text(text)
    assert jwt not in res.text
    assert "11010519491231002X" not in res.text
    assert "alice.smith@example.com" not in res.text
    assert "a***@example.com" in res.text
    assert res.counts.get("jwt") == 1
    assert res.counts.get("id_number") == 1
    assert res.counts.get("email") == 1


def test_redact_bank_card_luhn_and_preserve_plain_long_digits():
    valid_card = "4532 0151 1283 0366"  # Luhn 有效
    res = redact_text(f"card={valid_card} plain=1234567890123456")
    assert "4532 0151 1283 0366" not in res.text
    assert "[REDACTED:bank_card]" in res.text
    # 未通过 Luhn 校验的普通长数字不应被误伤
    assert "1234567890123456" in res.text
    assert res.counts.get("bank_card") == 1


def test_redact_does_not_corrupt_plain_text():
    text = "TTFT P95 从 320ms 上升到 450ms，命中率从 68% 降到 21%。"
    res = redact_text(text)
    assert res.text == text
    assert not res.redacted


def test_redact_value_masks_sensitive_keys_recursively():
    payload = {
        "password": "plain-password",
        "nested": {"token": "tok-123456", "note": "sk-abcdefghijklmnopqrstuvwxyz"},
        "items": ["ghp_abcdefghijklmnopqrstuvwxyz123456"],
    }
    cleaned, counts = redact_value(payload)
    assert cleaned["password"] == "[REDACTED:credential]"
    assert cleaned["nested"]["token"] == "[REDACTED:credential]"
    assert "sk-abc" not in cleaned["nested"]["note"]
    assert "ghp_" not in cleaned["items"][0]
    assert counts


def test_validate_scope_and_project_names():
    assert validate_scope_name("vllm-team") == "vllm-team"
    assert validate_project_name("proj.v2_a-1") == "proj.v2_a-1"
    for bad in ("", "../etc", "a b", "-bad", "x" * 65, "中文"):
        with pytest.raises(ValidationError):
            validate_scope_name(bad)
    with pytest.raises(ValidationError):
        validate_project_name("a/b")


def test_ensure_scope_allowed_enforces_whitelist():
    assert ensure_scope_allowed(None, "default", ("default", "team-a")) == "default"
    assert ensure_scope_allowed("team-a", "default", ("default", "team-a")) == "team-a"
    with pytest.raises(ScopeError):
        ensure_scope_allowed("other", "default", ("default", "team-a"))
    # 默认 scope 总被隐含允许
    assert ensure_scope_allowed("default", "default", ()) == "default"


def test_clean_text_and_list_validation():
    assert clean_text("  a\r\nb  ", 10, "title") == "a\nb"
    with pytest.raises(ValidationError):
        clean_text("", 10, "title", required=True)
    with pytest.raises(ValidationError):
        clean_text("x" * 20, 10, "title")
    with pytest.raises(ValidationError):
        clean_text(["not-str"], 10, "title")
    assert clean_list("a, b, a", "tags") == ["a", "b"]
    assert clean_list(["x", "x", "y"], "tags", max_items=1) == ["x"]
    with pytest.raises(ValidationError):
        clean_list({"a": 1}, "tags")


def test_clean_source_and_confidence_enum():
    assert clean_source(None)["type"] == "manual"
    assert clean_source("ref-1")["ref"] == "ref-1"
    assert clean_source({"type": "experiment", "ref": "bench", "url": "https://example.com/x"})["url"].startswith("https://")
    with pytest.raises(ValidationError):
        clean_source({"type": "unknown"})
    with pytest.raises(ValidationError):
        clean_source({"type": "url", "url": "javascript:alert(1)"})
    assert clean_confidence(None) == 0.6
    assert clean_confidence("0.25") == 0.25
    with pytest.raises(ValidationError):
        clean_confidence(1.5)
    assert validate_enum(None, ("a", "b"), "kind", "a") == "a"
    assert validate_enum("B", ("a", "b"), "kind", "a") == "b"
    with pytest.raises(ValidationError):
        validate_enum("c", ("a", "b"), "kind", "a")


def test_conflict_error_is_validation_error():
    err = ConflictError("conflict", "expected_version")
    assert isinstance(err, ValidationError)
    assert err.field == "expected_version"
