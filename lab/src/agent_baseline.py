from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

from config import LabConfig, load_config
from memory_store import compose_offline_response, estimate_tokens, extract_profile_updates, merge_facts
from model_provider import build_chat_model, message_text

# System prompt dùng chung cho cả hai agent để phép đo prompt cùng điều kiện.
SYSTEM_PROMPT = "Bạn là trợ lý tiếng Việt. Trả lời ngắn gọn, chỉ dựa trên ngữ cảnh được cung cấp."

# ---------------------------------------------------------------------------
# Helper dùng chung cho live mode (bonus B3)
# ---------------------------------------------------------------------------

LIVE_RETRY_DELAYS = (5, 15, 30, 60)  # giây chờ khi provider báo quá tải / rate limit
_RETRYABLE = ("429", "RESOURCE_EXHAUSTED", "503", "UNAVAILABLE", "500", "INTERNAL", "DEADLINE", "timeout")


def redact(text: str, secret: str | None) -> str:
    """Xoá secret khỏi chuỗi trước khi in/ghi log."""

    return text.replace(secret, "<REDACTED>") if secret else text


def invoke_live(model, system_text: str, messages: list[dict[str, str]], api_key: str | None = None) -> dict[str, Any]:
    """Gọi chat model LangChain với system + lịch sử; retry khi gặp lỗi tạm thời.

    Trả về text, token provider báo (input/output) và độ trễ. Lỗi được che secret.
    """

    # LangChain chat model nhận list (role, content); không cần import SDK ở đây nên có thể
    # thay model bằng đối tượng giả trong test offline.
    payload = [("system", system_text)]
    payload += [("human" if m["role"] == "user" else "ai", m["content"]) for m in messages]

    last_error: Exception | None = None
    for attempt, delay in enumerate((0, *LIVE_RETRY_DELAYS)):
        if delay:
            time.sleep(delay)
        started = time.perf_counter()
        try:
            result = model.invoke(payload)
        except Exception as exc:  # noqa: BLE001 - lỗi SDK đa dạng, chỉ retry lỗi tạm thời
            last_error = exc
            if not any(marker in str(exc) for marker in _RETRYABLE):
                break
            continue
        usage = getattr(result, "usage_metadata", None) or {}
        return {
            "text": message_text(result).strip(),
            "input_tokens": int(usage.get("input_tokens", 0)),
            "output_tokens": int(usage.get("output_tokens", 0)),
            "latency_s": time.perf_counter() - started,
            "attempts": attempt + 1,
        }
    raise RuntimeError(redact(f"Live call failed: {type(last_error).__name__}: {last_error}", api_key)[:600])


@dataclass
class SessionState:
    messages: list[dict[str, str]] = field(default_factory=list)
    token_usage: int = 0
    prompt_tokens_processed: int = 0


class BaselineAgent:
    """Agent A: chỉ có within-session memory.

    - Lịch sử giữ đầy đủ theo từng (user, thread); không có `User.md`, không compact.
    - Thread mới (kể cả cùng user) bắt đầu trống, nên quên fact dài hạn.
    - Live mode (bonus B3): cùng lịch sử đó được gửi cho LLM thật thay cho câu trả lời luật.
    """

    def __init__(self, config: LabConfig | None = None, force_offline: bool = False) -> None:
        self.config = config or load_config()
        self.force_offline = force_offline
        # Key nội bộ = (user_id, thread_id) để hai user trùng tên thread không thấy lịch sử của nhau.
        self.sessions: dict[tuple[str, str], SessionState] = {}
        # Token do provider báo về (chỉ live), để so với ước lượng.
        self.live_usage = {"calls": 0, "input_tokens": 0, "output_tokens": 0, "latency_s": 0.0, "retries": 0}

        self.langchain_agent = None
        if not force_offline and self.config.live_mode:
            self.langchain_agent = self._maybe_build_langchain_agent()

    def reply(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        if self.langchain_agent is not None and not self.force_offline:
            return self._reply_live(user_id, thread_id, message)
        return self._reply_offline(thread_id, message, user_id=user_id)

    def _sessions_for(self, thread_id: str) -> list[SessionState]:
        return [state for (_, tid), state in self.sessions.items() if tid == thread_id]

    def token_usage(self, thread_id: str) -> int:
        return sum(state.token_usage for state in self._sessions_for(thread_id))

    def prompt_token_usage(self, thread_id: str) -> int:
        return sum(state.prompt_tokens_processed for state in self._sessions_for(thread_id))

    def compaction_count(self, thread_id: str) -> int:
        # Baseline has no compact memory.
        return 0

    def memory_file_size(self, user_id: str) -> int:
        # Baseline has no persistent memory file, so memory growth is always 0.
        return 0

    def _prompt_tokens(self, session: SessionState) -> int:
        # Prompt của lượt này: system + toàn bộ lịch sử thread (đã gồm message hiện tại đúng một lần).
        return estimate_tokens(SYSTEM_PROMPT) + sum(estimate_tokens(m["content"]) for m in session.messages)

    def _reply_offline(self, thread_id: str, message: str, user_id: str = "") -> dict[str, Any]:
        session = self.sessions.setdefault((user_id, thread_id), SessionState())
        session.messages.append({"role": "user", "content": message})
        prompt_tokens = self._prompt_tokens(session)

        # "Hiểu" chỉ từ lịch sử user trong chính thread này.
        facts: dict[str, str] = {}
        for item in session.messages:
            if item["role"] == "user":
                facts = merge_facts(facts, extract_profile_updates(item["content"]))
        updates = extract_profile_updates(message)
        response = compose_offline_response(message, facts, updates)

        session.messages.append({"role": "assistant", "content": response})
        session.token_usage += estimate_tokens(message) + estimate_tokens(response)
        session.prompt_tokens_processed += prompt_tokens
        return {"response": response, "prompt_tokens": prompt_tokens, "mode": "offline"}

    def _reply_live(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        session = self.sessions.setdefault((user_id, thread_id), SessionState())
        session.messages.append({"role": "user", "content": message})
        prompt_tokens = self._prompt_tokens(session)

        result = invoke_live(self.langchain_agent, SYSTEM_PROMPT, session.messages, self.config.model.api_key)
        response = result["text"]

        session.messages.append({"role": "assistant", "content": response})
        session.token_usage += estimate_tokens(message) + estimate_tokens(response)
        session.prompt_tokens_processed += prompt_tokens
        self._record_usage(result)
        return {
            "response": response,
            "prompt_tokens": prompt_tokens,
            "provider_input_tokens": result["input_tokens"],
            "provider_output_tokens": result["output_tokens"],
            "mode": "live",
        }

    def _record_usage(self, result: dict[str, Any]) -> None:
        self.live_usage["calls"] += 1
        self.live_usage["input_tokens"] += result["input_tokens"]
        self.live_usage["output_tokens"] += result["output_tokens"]
        self.live_usage["latency_s"] += result["latency_s"]
        self.live_usage["retries"] += result["attempts"] - 1

    def _maybe_build_langchain_agent(self):
        """Bonus live mode: chat model của provider trong config (lịch sử do agent tự giữ)."""

        return build_chat_model(self.config.model)
