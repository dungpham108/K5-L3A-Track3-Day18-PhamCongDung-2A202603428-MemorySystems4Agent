"""Ca kiểm tra ngoài dataset và bonus B1 (confidence threshold)."""
from __future__ import annotations

import unicodedata
from dataclasses import replace
from pathlib import Path

import benchmark
from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from config import load_config
from memory_store import extract_profile_candidates, extract_profile_updates


def norm(text: str) -> str:
    return unicodedata.normalize("NFC", text).casefold()


def make_config(tmp_path: Path, **overrides):
    config = load_config(tmp_path)
    return replace(config, state_dir=tmp_path / "state", live_mode=False, **overrides)


def test_extraction_out_of_dataset_phrasings() -> None:
    assert extract_profile_updates("Tôi có sống ở Huế không?") == {}
    assert extract_profile_updates("Đồ uống yêu thích của tôi là gì nhỉ?") == {}
    assert extract_profile_updates("Tôi đi công tác ở Tokyo tuần này.") == {}
    assert extract_profile_updates("Giờ tôi đã chuyển về Cần Thơ.") == {"location": "Cần Thơ"}
    assert extract_profile_updates("Tôi không ở Huế nữa mà đã chuyển vào Sài Gòn.") == {"location": "Sài Gòn"}
    facts = extract_profile_updates("Tôi tên là Trần Bình. Tôi sống ở Hải Phòng và làm data scientist.")
    assert facts == {"name": "Trần Bình", "location": "Hải Phòng", "profession": "data scientist"}
    # "AI" viết hoa cuối câu không làm câu thành câu hỏi.
    assert extract_profile_updates("Mình ở Huế và làm kỹ sư AI.")["location"] == "Huế"


def test_baseline_does_not_share_thread_between_users(tmp_path: Path) -> None:
    agent = BaselineAgent(make_config(tmp_path), force_offline=True)
    agent.reply("u1", "same-thread", "Tôi tên là Bảo Ngọc.")
    answer = norm(agent.reply("u2", "same-thread", "Tôi tên gì?")["response"])
    assert "bảo ngọc" not in answer


def test_benchmark_recall_rejects_answer_listing_old_and_new_value() -> None:
    # Recall chuỗi chỉ đo có chứa; quality cũng không phạt fact cũ → giới hạn được ghi trong báo cáo.
    assert benchmark.recall_points("Bạn ở Huế, trước đây ở Đà Nẵng", ["Huế"]) == 1
    assert benchmark.heuristic_quality("", ["Huế"]) == 0
    assert benchmark.heuristic_quality("Nơi ở hiện tại: chưa có thông tin", ["Huế"]) == 1
    assert benchmark.heuristic_quality("Nơi ở hiện tại: Huế", ["Huế"]) == 5


def test_confidence_threshold_controls_profile_writes(tmp_path: Path) -> None:
    hedged = "Hình như mình sống ở Đà Lạt."
    assert extract_profile_candidates(hedged) == [("location", "Đà Lạt", 0.5)]
    assert extract_profile_candidates("Mình sống ở Đà Lạt.") == [("location", "Đà Lạt", 0.9)]

    strict = AdvancedAgent(make_config(tmp_path / "strict", confidence_threshold=0.7), force_offline=True)
    strict.reply("u", "t", hedged)
    assert strict.memory_file_size("u") == 0
    assert "đà lạt" not in norm(strict.reply("u", "fresh", "Mình đang ở đâu?")["response"])

    lenient = AdvancedAgent(make_config(tmp_path / "lenient", confidence_threshold=0.4), force_offline=True)
    lenient.reply("u", "t", hedged)
    assert lenient.memory_file_size("u") > 0
    assert "đà lạt" in norm(lenient.reply("u", "fresh", "Mình đang ở đâu?")["response"])


def test_preference_removal_and_rename_update_profile(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    agent = AdvancedAgent(config, force_offline=True)
    agent.reply("v", "learn", "Mình tên là Bảo Châu. Mình muốn bạn trả lời thành bullet ngắn gọn.")
    agent.reply("v", "learn", "Mình thích Python và Rust.")
    agent.reply("v", "learn", "Đừng dùng bullet nữa, trả lời bằng đoạn văn có ví dụ thực tế.")
    agent.reply("v", "learn", "Mình không còn thích Rust nữa.")
    agent.reply("v", "learn", "Mình vừa đổi tên thành Hoàng Nam.")

    profile = agent.profile_store.read_text("v")
    assert "bullet" not in profile and "Rust" not in profile and "Bảo Châu" not in profile
    restarted = AdvancedAgent(config, force_offline=True)
    answer = norm(restarted.reply("v", "fresh", "Tên mình là gì, mình thích kiểu trả lời nào và quan tâm gì?")["response"])
    assert "hoàng nam" in answer and "ngắn gọn" in answer and "ví dụ thực tế" in answer and "python" in answer
    assert "bullet" not in answer and "rust" not in answer and "bảo châu" not in answer
    assert not answer.lstrip().startswith("-")  # không còn trình bày dạng bullet


def test_compact_summary_keeps_topics_after_notes_roll_off() -> None:
    from memory_store import CompactMemoryManager

    manager = CompactMemoryManager(threshold_tokens=80, keep_messages=2)
    manager.append("t", "user", "Hôm nay mình đọc tin Kubernetes 1.31 và chuyện PostgreSQL ra bản mới.")
    for i in range(12):
        manager.append("t", "user", f"Ghi chú phụ số {i}. " + "nội dung lặp lại để kéo dài lịch sử. " * 10)
    summary = manager.context("t")["summary"]
    assert "Hôm nay mình đọc tin" not in summary  # ghi chú nguyên văn đã trôi khỏi summary
    assert "Kubernetes 1.31" in summary and "PostgreSQL" in summary


def test_memory_decay_expires_unconfirmed_soft_facts(tmp_path: Path) -> None:
    now = [1_000.0]
    agent = AdvancedAgent(make_config(tmp_path), force_offline=True)
    agent.decay_ttl_seconds = 100
    agent.clock = lambda: now[0]

    agent.reply("d", "t", "Mình tên là Thanh Tâm. Mình sống ở Huế. Đồ uống yêu thích là trà đào.")
    agent.reply("d", "t", "Món ăn yêu thích của mình là bún bò.")

    now[0] = 1_080.0  # sau 80 giây: nhắc lại món ăn → làm mới hạn của favorite_food
    agent.reply("d", "t", "Món ăn yêu thích của mình vẫn là bún bò.")

    now[0] = 1_150.0  # đồ uống quá 100 giây không được nhắc lại → hết hạn; món ăn mới 70 giây
    result = agent.reply("d", "fresh", "Tên, nơi ở, đồ uống và món ăn yêu thích của mình là gì?")
    answer = norm(result["response"])
    assert result["expired_facts"] == ["favorite_drink"]
    assert "trà đào" not in answer and "bún bò" in answer
    # Fact định danh không bao giờ decay, kể cả khi lâu không nhắc.
    assert "thanh tâm" in answer and "huế" in answer

    now[0] = 10_000.0
    answer = norm(agent.reply("d", "fresh-2", "Tên và món ăn yêu thích của mình là gì?")["response"])
    assert "thanh tâm" in answer and "bún bò" not in answer


def test_memory_decay_disabled_by_default(tmp_path: Path) -> None:
    agent = AdvancedAgent(make_config(tmp_path), force_offline=True)
    agent.clock = lambda: 0.0
    agent.reply("d", "t", "Đồ uống yêu thích là trà đào.")
    agent.clock = lambda: 10**9
    assert "trà đào" in norm(agent.reply("d", "fresh", "Đồ uống yêu thích của mình là gì?")["response"])
    assert not (agent.profile_store.path_for("d").parent / "memory_meta.json").exists()
