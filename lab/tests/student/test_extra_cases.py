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
