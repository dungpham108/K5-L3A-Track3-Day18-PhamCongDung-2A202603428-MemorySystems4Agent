from __future__ import annotations

import unicodedata
from dataclasses import replace
from pathlib import Path

from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from config import load_config
from memory_store import CompactMemoryManager, UserProfileStore, estimate_tokens


def norm(text: str) -> str:
    return unicodedata.normalize("NFC", text).casefold()


def make_config(tmp_path: Path):
    """Config cô lập: state nằm trong tmp_path, ngưỡng compact nhỏ để compact xảy ra nhanh."""

    config = load_config(tmp_path)
    state_dir = tmp_path / "state"
    state_dir.mkdir(parents=True, exist_ok=True)
    return replace(
        config,
        state_dir=state_dir,
        compact_threshold_tokens=80,
        compact_keep_messages=2,
        live_mode=False,
    )


def test_user_markdown_read_write_edit(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    store = UserProfileStore(config.state_dir / "profiles")

    # Chưa có file → chuỗi rỗng, kích thước 0.
    assert store.read_text("khanh") == ""
    assert store.file_size("khanh") == 0

    path = store.write_text("khanh", "# Hồ sơ\n- Nơi ở: Cần Thơ\n- Quê: Cần Thơ\n")
    assert Path(path) == store.path_for("khanh") and Path(path).name == "User.md"
    assert Path(path).resolve().is_relative_to((config.state_dir / "profiles").resolve())

    # edit_text chỉ thay lần xuất hiện đầu tiên; chuỗi không có → False và không đổi file.
    assert store.edit_text("khanh", "Cần Thơ", "Vũng Tàu") is True
    assert store.read_text("khanh") == "# Hồ sơ\n- Nơi ở: Vũng Tàu\n- Quê: Cần Thơ\n"
    assert store.edit_text("khanh", "Singapore", "Seoul") is False
    assert store.file_size("khanh") == len("# Hồ sơ\n- Nơi ở: Vũng Tàu\n- Quê: Cần Thơ\n".encode("utf-8"))

    # ID có ký tự lạ không được thoát ra ngoài thư mục profile, và không trùng file với user khác.
    odd = store.path_for("../Khánh/../../etc")
    assert odd.resolve().is_relative_to((config.state_dir / "profiles").resolve())
    assert odd != store.path_for("khanh")
    store.write_text("../Khánh/../../etc", "khác")
    assert store.read_text("khanh").startswith("# Hồ sơ")

    # Fact có cấu trúc: correction thay đúng dòng cũ, không nhân đôi dòng.
    store.upsert_facts("minh", {"location": "Hải Phòng", "profession": "data scientist"})
    store.upsert_facts("minh", {"location": "Bắc Ninh"})
    text = store.read_text("minh")
    assert "Bắc Ninh" in text and "Hải Phòng" not in text
    assert text.count("[location]") == 1 and "data scientist" in text


def test_compact_trigger(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    manager = CompactMemoryManager(config.compact_threshold_tokens, config.compact_keep_messages)

    manager.append("t1", "user", "Tôi tên là Quốc Bảo và tôi sống ở Vinh.")
    assert manager.compaction_count("t1") == 0  # còn dưới ngưỡng thì chưa nén

    # Đủ nhiều message để ghi chú "câu đầu" của message chứa tên bị đẩy khỏi summary
    # (tối đa 6 ghi chú) → chỉ còn phần fact kế thừa giữ được tên/nơi ở.
    long_messages = [f"Nhật ký vận hành pipeline số {i}. " + "Chi tiết log dài dòng. " * 15 for i in range(12)]
    for text in long_messages:
        manager.append("t1", "user", text)
    ctx = manager.context("t1")

    assert manager.compaction_count("t1") >= 2
    assert ctx["compactions"] == manager.compaction_count("t1")
    assert "tôi tên là quốc bảo" not in norm(ctx["summary"])  # ghi chú nguyên văn đã trôi đi
    # Giữ đúng nội dung và thứ tự hai message gần nhất.
    assert ctx["messages"] == [{"role": "user", "content": t} for t in long_messages[-2:]]
    # Summary kế thừa fact từ lần nén đầu tiên và ngắn hơn phần lịch sử đã thay.
    summary = norm(ctx["summary"])
    assert "quốc bảo" in summary and "vinh" in summary
    replaced = ["Tôi tên là Quốc Bảo và tôi sống ở Vinh.", *long_messages[:-2]]
    assert estimate_tokens(ctx["summary"]) < sum(estimate_tokens(t) for t in replaced)
    # Thread khác không bị ảnh hưởng.
    assert manager.compaction_count("t2") == 0
    assert manager.context("t2") == {"messages": [], "summary": "", "compactions": 0}


def test_cross_session_recall(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    baseline = BaselineAgent(config, force_offline=True)
    advanced = AdvancedAgent(config, force_offline=True)

    teach = [
        "Chào bạn, tôi tên là Thu Hà.",
        "Tôi sống ở Hải Phòng và làm data scientist.",
        "Tôi không còn ở Hải Phòng nữa, giờ tôi chuyển vào Cần Thơ.",
        # Đính chính mà địa danh cũ đứng SAU: phải hiểu phủ định, không lấy địa danh cuối câu.
        "Giờ tôi ở Cần Thơ chứ không còn ở Hải Phòng.",
        "Đà Lạt chỉ là nơi tôi đi du lịch, tôi không sống ở đó.",
        "Có lúc tôi đùa là chuyển sang product manager, nhưng nghề của tôi vẫn là data scientist.",
    ]
    for message in teach:
        baseline.reply("ha", "learn", message)
        advanced.reply("ha", "learn", message)
    # Câu hỏi chứa địa danh cũ không được ghi đè hồ sơ.
    advanced.reply("ha", "learn", "Tôi có còn ở Hải Phòng không?")
    advanced.reply("other", "learn-other", "Tôi tên là Gia Huy. Tôi sống ở Nha Trang.")

    # Baseline nhớ trong cùng thread nhưng quên ở thread mới.
    assert "thu hà" in norm(baseline.reply("ha", "learn", "Tôi tên gì?")["response"])
    assert "thu hà" not in norm(baseline.reply("ha", "fresh", "Tôi tên gì?")["response"])

    # Advanced: tạo instance mới từ cùng state_dir, hỏi ở thread mới.
    restarted = AdvancedAgent(config, force_offline=True)
    answer = norm(restarted.reply("ha", "fresh", "Tôi tên gì, đang ở đâu và làm nghề gì?")["response"])
    assert "thu hà" in answer and "cần thơ" in answer and "data scientist" in answer
    for stale in ("hải phòng", "đà lạt", "product manager", "gia huy", "nha trang"):
        assert stale not in answer


def test_compact_reduces_prompt_load_on_long_thread(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    baseline = BaselineAgent(config, force_offline=True)
    advanced = AdvancedAgent(config, force_offline=True)

    first = "Tôi tên là Minh Thư và tôi sống ở Đà Lạt."
    baseline.reply("thu", "long", first)
    advanced.reply("thu", "long", first)
    per_turn_advanced = []
    for i in range(30):
        text = f"Bản tin số {i}: " + "phân tích độ trễ hệ thống và chi phí hạ tầng. " * 8
        baseline.reply("thu", "long", text)
        before = advanced.prompt_token_usage("long")
        advanced.reply("thu", "long", text)
        per_turn_advanced.append(advanced.prompt_token_usage("long") - before)

    assert advanced.compaction_count("long") > 0
    assert baseline.compaction_count("long") == 0
    assert 0 < advanced.prompt_token_usage("long") < baseline.prompt_token_usage("long") / 2
    # Prompt mỗi lượt của Advanced bị chặn (không tăng tuyến tính theo độ dài thread).
    assert max(per_turn_advanced[10:]) <= max(per_turn_advanced[:10]) * 1.5
    # Sau nhiều lần compact vẫn trả lời đúng fact đầu thread (từ hồ sơ bền vững).
    answer = norm(advanced.reply("thu", "long", "Tôi tên gì và đang ở đâu?")["response"])
    assert "minh thư" in answer and "đà lạt" in answer
