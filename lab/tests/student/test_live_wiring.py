"""Bonus B3: kiểm tra đường live bằng model giả (không gọi mạng, không cần API key)."""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent, redact
from config import load_config
from memory_store import estimate_tokens


class FakeChatModel:
    """Giả lập chat model LangChain: ghi lại prompt, trả lời cố định kèm usage_metadata."""

    def __init__(self, fail_times: int = 0):
        self.calls: list[list[tuple[str, str]]] = []
        self.fail_times = fail_times

    def invoke(self, payload):
        if self.fail_times:
            self.fail_times -= 1
            raise RuntimeError("503 UNAVAILABLE secret-key-123")
        self.calls.append(list(payload))
        return SimpleNamespace(content="Câu trả lời live.", usage_metadata={"input_tokens": 42, "output_tokens": 5})


def make_config(tmp_path: Path):
    return replace(load_config(tmp_path), state_dir=tmp_path / "state", compact_threshold_tokens=80,
                   compact_keep_messages=2, live_mode=False)


def test_advanced_live_prompt_injects_profile_and_keeps_rule_based_memory(tmp_path: Path) -> None:
    agent = AdvancedAgent(make_config(tmp_path), force_offline=True)
    agent.langchain_agent = FakeChatModel()
    agent.force_offline = False  # bật đường live với model giả

    agent.reply("u", "learn", "Mình tên là Diệu Linh. Mình sống ở Huế.")
    result = agent.reply("u", "fresh", "Mình tên gì?")

    assert result["mode"] == "live" and result["response"] == "Câu trả lời live."
    system_role, system_text = agent.langchain_agent.calls[-1][0]
    assert system_role == "system" and "Diệu Linh" in system_text and "Huế" in system_text
    # Thread mới: chỉ có câu hỏi hiện tại trong phần recent, hồ sơ nằm trong system prompt.
    assert agent.langchain_agent.calls[-1][1:] == [("human", "Mình tên gì?")]
    # Fact vẫn được ghi bằng extractor luật, không phụ thuộc câu trả lời của LLM.
    assert agent.profile_store.facts("u")["name"] == "Diệu Linh"
    # Prompt ước lượng = đúng phần văn bản gửi đi; token provider được ghi riêng.
    assert agent.prompt_token_usage("fresh") == estimate_tokens(system_text) + estimate_tokens("Mình tên gì?")
    assert result["provider_input_tokens"] == 42 and agent.live_usage["calls"] == 2


def test_baseline_live_sends_full_thread_history(tmp_path: Path) -> None:
    agent = BaselineAgent(make_config(tmp_path), force_offline=True)
    agent.langchain_agent = FakeChatModel()
    agent.force_offline = False
    agent.reply("u", "t", "Xin chào")
    agent.reply("u", "t", "Mình tên gì?")
    roles = [role for role, _ in agent.langchain_agent.calls[-1]]
    assert roles == ["system", "human", "ai", "human"]
    assert agent.token_usage("t") == sum(
        estimate_tokens(x) for x in ("Xin chào", "Câu trả lời live.", "Mình tên gì?", "Câu trả lời live.")
    )


def test_live_retries_transient_errors_and_redacts_secret(tmp_path: Path, monkeypatch) -> None:
    import agent_baseline

    monkeypatch.setattr(agent_baseline, "LIVE_RETRY_DELAYS", (0, 0))
    agent = BaselineAgent(make_config(tmp_path), force_offline=True)
    agent.langchain_agent = FakeChatModel(fail_times=1)
    agent.force_offline = False
    assert agent.reply("u", "t", "Xin chào")["response"] == "Câu trả lời live."
    assert agent.live_usage["retries"] == 1
    assert redact("lỗi secret-key-123", "secret-key-123") == "lỗi <REDACTED>"


def test_force_offline_never_builds_live_model(tmp_path: Path) -> None:
    config = replace(make_config(tmp_path), live_mode=True)
    assert BaselineAgent(config, force_offline=True).langchain_agent is None
    assert AdvancedAgent(config, force_offline=True).langchain_agent is None
