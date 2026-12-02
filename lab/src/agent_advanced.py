from __future__ import annotations

import json
import time
from dataclasses import dataclass
from typing import Any, Callable

from agent_baseline import SYSTEM_PROMPT
from config import LabConfig, load_config
from memory_store import (
    REMOVE_SUFFIX,
    CompactMemoryManager,
    UserProfileStore,
    compose_offline_response,
    estimate_tokens,
    extract_profile_candidates,
    extract_profile_updates,
    facts_from_candidates,
)
from model_provider import build_chat_model

# Bonus B2: chỉ preference "mềm" bị decay; tên, nơi ở, nghề là fact định danh, chỉ đổi khi có
# correction tường minh nên không bao giờ tự hết hạn.
DECAY_FIELDS = ("interests", "response_style", "favorite_drink", "favorite_food", "pet")
META_FILENAME = "memory_meta.json"


@dataclass
class AgentContext:
    user_id: str
    memory_path: str


class AdvancedAgent:
    """Agent B: ba lớp memory.

    1. within-session: recent messages trong `CompactMemoryManager`
    2. persistent: `User.md` riêng từng user (`UserProfileStore`)
    3. compact: summary thay phần lịch sử cũ khi thread vượt ngưỡng
    """

    def __init__(self, config: LabConfig | None = None, force_offline: bool = False) -> None:
        self.config = config or load_config()
        self.force_offline = force_offline
        self.profile_store = UserProfileStore(self.config.state_dir / "profiles")
        self.compact_memory = CompactMemoryManager(
            threshold_tokens=self.config.compact_threshold_tokens,
            keep_messages=self.config.compact_keep_messages,
        )
        self.thread_tokens: dict[str, int] = {}
        self.thread_prompt_tokens: dict[str, int] = {}
        # thread_id công khai → các key nội bộ (user, thread) để không trộn lịch sử giữa user.
        self._thread_keys: dict[str, set[str]] = {}

        # Bonus B2 — memory decay, TẮT mặc định (None) nên core/benchmark không đổi.
        # Bật bằng cách đặt số giây; fact trong DECAY_FIELDS không được user nhắc lại trong
        # khoảng này sẽ bị xoá khỏi User.md. `clock` có thể thay bằng đồng hồ giả trong test.
        self.decay_ttl_seconds: float | None = None
        self.decay_fields: tuple[str, ...] = DECAY_FIELDS
        self.clock: Callable[[], float] = time.time

        # Live mode (bonus) không được triển khai trong bài này; core luôn offline.
        self.langchain_agent = None

    def reply(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        if self.langchain_agent is not None and not self.force_offline:
            raise NotImplementedError("Live mode is not implemented in this submission.")
        return self._reply_offline(user_id, thread_id, message)

    def token_usage(self, thread_id: str) -> int:
        return self.thread_tokens.get(thread_id, 0)

    def prompt_token_usage(self, thread_id: str) -> int:
        return self.thread_prompt_tokens.get(thread_id, 0)

    def memory_file_size(self, user_id: str) -> int:
        # Tính cả file metadata decay (nếu có) vì đó cũng là memory bền vững trên đĩa.
        meta = self._meta_path(user_id)
        return self.profile_store.file_size(user_id) + (meta.stat().st_size if meta.exists() else 0)

    # ---- Bonus B2: memory decay ------------------------------------------------

    def _meta_path(self, user_id: str):
        return self.profile_store.path_for(user_id).parent / META_FILENAME

    def _load_meta(self, user_id: str) -> dict[str, float]:
        path = self._meta_path(user_id)
        if not path.exists():
            return {}
        return {k: float(v) for k, v in json.loads(path.read_text(encoding="utf-8")).items()}

    def _save_meta(self, user_id: str, meta: dict[str, float]) -> None:
        path = self._meta_path(user_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(meta, sort_keys=True), encoding="utf-8")

    def apply_decay(self, user_id: str, confirmed: set[str] | None = None) -> list[str]:
        """Cập nhật thời điểm xác nhận cho field vừa được nhắc, rồi xoá field đã quá hạn.

        Trả về danh sách field bị xoá. Không làm gì khi `decay_ttl_seconds` là None.
        """

        if self.decay_ttl_seconds is None:
            return []
        now = float(self.clock())
        meta = self._load_meta(user_id)
        facts = self.profile_store.facts(user_id)
        for key in self.decay_fields:
            if key in facts and (key in (confirmed or set()) or key not in meta):
                meta[key] = now
        expired = [
            key for key in self.decay_fields
            if key in facts and now - meta.get(key, now) > self.decay_ttl_seconds
        ]
        for key in expired:
            self.profile_store.remove_fact(user_id, key)
            meta.pop(key, None)
        for key in list(meta):
            if key not in facts or key in expired:
                meta.pop(key, None)
        self._save_meta(user_id, meta)
        return expired

    def compaction_count(self, thread_id: str) -> int:
        return sum(self.compact_memory.compaction_count(key) for key in self._thread_keys.get(thread_id, ()))

    @staticmethod
    def _memory_key(user_id: str, thread_id: str) -> str:
        return f"{user_id}\x1f{thread_id}"

    def _reply_offline(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        key = self._memory_key(user_id, thread_id)
        self._thread_keys.setdefault(thread_id, set()).add(key)

        # 1-2. Trích fact (lọc theo confidence threshold của config) và ghi vào User.md.
        updates = facts_from_candidates(extract_profile_candidates(message), self.config.confidence_threshold)
        changed = self.profile_store.upsert_facts(user_id, updates) if updates else {}
        # (Bonus B2) làm mới field vừa được nhắc lại và xoá field quá hạn trước khi trả lời.
        expired = self.apply_decay(user_id, {k for k in updates if not k.endswith(REMOVE_SUFFIX)})

        # 3. Append user message vào compact memory (có thể kích hoạt compact).
        self.compact_memory.append(key, "user", message)

        # 4. Đo prompt: system + User.md + summary + recent (đã gồm message hiện tại).
        prompt_tokens = self._estimate_prompt_context_tokens(user_id, thread_id)

        # 5. Sinh response từ hồ sơ bền vững.
        response = self._offline_response(user_id, thread_id, message, updates=updates)

        # 6. Append assistant và cộng counter.
        self.compact_memory.append(key, "assistant", response)
        self.thread_tokens[thread_id] = (
            self.thread_tokens.get(thread_id, 0) + estimate_tokens(message) + estimate_tokens(response)
        )
        self.thread_prompt_tokens[thread_id] = self.thread_prompt_tokens.get(thread_id, 0) + prompt_tokens
        return {
            "response": response,
            "prompt_tokens": prompt_tokens,
            "profile_updates": changed,
            "expired_facts": expired,
            "mode": "offline",
        }

    def _estimate_prompt_context_tokens(self, user_id: str, thread_id: str) -> int:
        ctx = self.compact_memory.context(self._memory_key(user_id, thread_id))
        return (
            estimate_tokens(SYSTEM_PROMPT)
            + estimate_tokens(self.profile_store.read_text(user_id))
            + estimate_tokens(ctx["summary"])
            + sum(estimate_tokens(m["content"]) for m in ctx["messages"])
        )

    def _offline_response(
        self, user_id: str, thread_id: str, message: str, updates: dict[str, str] | None = None
    ) -> str:
        facts = self.profile_store.facts(user_id)
        if updates is None:
            updates = extract_profile_updates(message)
        return compose_offline_response(message, facts, updates)

    def _maybe_build_langchain_agent(self):
        """Bonus live mode — không thực hiện trong bài nộp này."""

        raise NotImplementedError
