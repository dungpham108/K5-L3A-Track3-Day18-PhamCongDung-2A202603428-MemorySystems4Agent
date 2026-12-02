from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from config import LabConfig, load_config
from memory_store import compose_offline_response, estimate_tokens, extract_profile_updates, merge_facts
from model_provider import build_chat_model

# System prompt dùng chung cho cả hai agent để phép đo prompt cùng điều kiện.
SYSTEM_PROMPT = "Bạn là trợ lý tiếng Việt. Trả lời ngắn gọn, chỉ dựa trên ngữ cảnh được cung cấp."


@dataclass
class SessionState:
    messages: list[dict[str, str]] = field(default_factory=list)
    token_usage: int = 0
    prompt_tokens_processed: int = 0


class BaselineAgent:
    """Agent A: chỉ có within-session memory.

    - Lịch sử giữ đầy đủ theo từng (user, thread); không có `User.md`, không compact.
    - Thread mới (kể cả cùng user) bắt đầu trống, nên quên fact dài hạn.
    """

    def __init__(self, config: LabConfig | None = None, force_offline: bool = False) -> None:
        self.config = config or load_config()
        self.force_offline = force_offline
        # Key nội bộ = (user_id, thread_id) để hai user trùng tên thread không thấy lịch sử của nhau.
        self.sessions: dict[tuple[str, str], SessionState] = {}

        # Live mode (bonus) không được triển khai trong bài này; core luôn offline.
        self.langchain_agent = None

    def reply(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        if self.langchain_agent is not None and not self.force_offline:
            raise NotImplementedError("Live mode is not implemented in this submission.")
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

    def _reply_offline(self, thread_id: str, message: str, user_id: str = "") -> dict[str, Any]:
        session = self.sessions.setdefault((user_id, thread_id), SessionState())
        session.messages.append({"role": "user", "content": message})

        # Prompt của lượt này: system + toàn bộ lịch sử thread (đã gồm message hiện tại đúng một lần).
        prompt_tokens = estimate_tokens(SYSTEM_PROMPT) + sum(
            estimate_tokens(m["content"]) for m in session.messages
        )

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

    def _maybe_build_langchain_agent(self):
        """Bonus live mode — không thực hiện trong bài nộp này."""

        raise NotImplementedError
