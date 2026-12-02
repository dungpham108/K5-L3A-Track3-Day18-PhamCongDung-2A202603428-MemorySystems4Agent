from __future__ import annotations

import json
import tempfile
import unicodedata
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from tabulate import tabulate

from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from config import load_config
from memory_store import estimate_tokens

COLUMNS = (
    "Agent",
    "Agent tokens only",
    "Prompt tokens processed",
    "Cross-session recall",
    "Response quality",
    "Memory growth (bytes)",
    "Compactions",
)

# Cụm từ cho biết agent không trả lời được (dùng trong heuristic quality).
UNKNOWN_MARKERS = ("chưa có thông tin", "không biết", "không rõ", "chưa rõ")
CONCISE_TOKEN_LIMIT = 80


@dataclass
class BenchmarkRow:
    agent_name: str
    agent_tokens_only: int
    prompt_tokens_processed: int
    recall_score: float
    response_quality: float
    memory_growth_bytes: int
    compactions: int
    # Chi tiết từng câu recall (không thuộc 6 chỉ số, chỉ để đọc lại trong log).
    details: list[dict[str, Any]] = field(default_factory=list, repr=False, compare=False)


def load_conversations(path: Path) -> list[dict[str, Any]]:
    with Path(path).open(encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, list):
        raise ValueError(f"{path} must contain a JSON list of conversations")
    return data


def _norm(text: str) -> str:
    return unicodedata.normalize("NFC", text or "").casefold()


def _hits(answer: str, expected: list[str]) -> int:
    normalized = _norm(answer)
    return sum(1 for item in expected if _norm(item) and _norm(item) in normalized)


def recall_points(answer: str, expected: list[str]) -> float:
    """1 nếu chứa đủ mọi chuỗi kỳ vọng, 0.5 nếu chứa một phần, 0 nếu không có (expected rỗng → 0)."""

    if not expected:
        return 0.0
    hits = _hits(answer, expected)
    if hits == len(expected):
        return 1.0
    return 0.5 if hits > 0 else 0.0


def heuristic_quality(answer: str, expected: list[str]) -> float:
    """Heuristic 0–5 (không phải đánh giá ngữ nghĩa của model thật):

    quality = 3 × coverage + 1 × concise + 1 × committed
    - coverage  = tỉ lệ chuỗi kỳ vọng xuất hiện (sau NFC + casefold); expected rỗng → 0
    - concise   = 1 nếu answer có nội dung và ≤ 80 token ước lượng, giảm tuyến tính khi dài hơn
    - committed = 1 nếu answer có nội dung và không chứa cụm "chưa có thông tin/không biết/không rõ/chưa rõ"
    """

    if not (answer or "").strip():
        return 0.0
    coverage = _hits(answer, expected) / len(expected) if expected else 0.0
    tokens = estimate_tokens(answer)
    concise = 1.0 if tokens <= CONCISE_TOKEN_LIMIT else CONCISE_TOKEN_LIMIT / tokens
    committed = 0.0 if any(marker in _norm(answer) for marker in UNKNOWN_MARKERS) else 1.0
    return round(min(5.0, max(0.0, 3 * coverage + concise + committed)), 4)


def run_agent_benchmark(agent_name: str, agent, conversations: list[dict[str, Any]], config) -> BenchmarkRow:
    """Chạy một agent trên danh sách conversation theo giao thức thống nhất.

    - Mỗi conversation nạp vào một training thread riêng; ngay sau đó mỗi câu recall dùng một
      thread mới riêng. Agent chỉ nhận `question`; `expected_contains` chỉ dùng để chấm.
    - Token/prompt/compaction cộng trên toàn bộ training + recall threads.
    - Memory growth = tổng kích thước hồ sơ của mọi user trong suite (sau − trước).
    """

    users = list(dict.fromkeys(str(conv["user_id"]) for conv in conversations))
    size_before = {user: agent.memory_file_size(user) for user in users}
    threads: list[str] = []
    recall_scores: list[float] = []
    quality_scores: list[float] = []
    details: list[dict[str, Any]] = []

    for index, conversation in enumerate(conversations):
        user_id = str(conversation["user_id"])
        conv_id = str(conversation.get("id", index))
        train_thread = f"{user_id}::{conv_id}::train"
        threads.append(train_thread)
        for turn in conversation["turns"]:
            agent.reply(user_id, train_thread, turn)

        for q_index, item in enumerate(conversation.get("recall_questions", [])):
            recall_thread = f"{user_id}::{conv_id}::recall-{q_index}"
            threads.append(recall_thread)
            question = item["question"]
            answer = agent.reply(user_id, recall_thread, question)["response"]
            expected = list(item.get("expected_contains", []))
            score = recall_points(answer, expected)
            quality = heuristic_quality(answer, expected)
            recall_scores.append(score)
            quality_scores.append(quality)
            details.append(
                {"conversation": conv_id, "question": question, "answer": answer, "recall": score, "quality": quality}
            )

    size_after = {user: agent.memory_file_size(user) for user in users}
    return BenchmarkRow(
        agent_name=agent_name,
        agent_tokens_only=sum(agent.token_usage(t) for t in threads),
        prompt_tokens_processed=sum(agent.prompt_token_usage(t) for t in threads),
        recall_score=round(sum(recall_scores) / len(recall_scores), 4) if recall_scores else 0.0,
        response_quality=round(sum(quality_scores) / len(quality_scores), 4) if quality_scores else 0.0,
        memory_growth_bytes=sum(size_after[u] - size_before[u] for u in users),
        compactions=sum(agent.compaction_count(t) for t in threads),
        details=details,
    )


def format_rows(rows: list[BenchmarkRow]) -> str:
    table = [
        [
            row.agent_name,
            row.agent_tokens_only,
            row.prompt_tokens_processed,
            f"{row.recall_score:.3f}",
            f"{row.response_quality:.2f}",
            row.memory_growth_bytes,
            row.compactions,
        ]
        for row in rows
    ]
    return tabulate(table, headers=list(COLUMNS), tablefmt="github")


def _format_details(rows: list[BenchmarkRow]) -> str:
    lines = []
    for row in rows:
        lines.append(f"[{row.agent_name}]")
        for d in row.details:
            answer = " / ".join(part.strip() for part in d["answer"].splitlines() if part.strip())
            lines.append(f"  {d['conversation']} | recall={d['recall']} quality={d['quality']:.2f} | Q: {d['question']}")
            lines.append(f"      A: {answer}")
    return "\n".join(lines)


def _live_usage_table(agents: list[tuple[str, Any]]) -> str:
    table = []
    for name, agent in agents:
        usage = getattr(agent, "live_usage", None)
        if not usage or not usage["calls"]:
            continue
        table.append(
            [
                name,
                usage["calls"],
                usage["input_tokens"],
                usage["output_tokens"],
                f"{usage['latency_s']:.1f}",
                f"{usage['latency_s'] / usage['calls']:.2f}",
                usage["retries"],
            ]
        )
    headers = ["Agent", "API calls", "Provider input tokens", "Provider output tokens", "Total latency (s)", "Avg latency (s)", "Retries"]
    return tabulate(table, headers=headers, tablefmt="github")


def run_suite(title: str, path: Path, base_config, live: bool = False) -> list[BenchmarkRow]:
    """Chạy một suite. Mặc định chỉ offline (bảng nộp bài).

    `live=True` (bonus B3) chạy thêm hai agent ở live mode trên cùng conversations, cùng
    giao thức và cùng estimator, để so offline/live; in thêm token provider báo về.
    """

    conversations = load_conversations(path)
    turns = sum(len(c["turns"]) for c in conversations)
    questions = sum(len(c.get("recall_questions", [])) for c in conversations)
    rows = []
    live_agents: list[tuple[str, Any]] = []
    modes = [("offline", True)] + ([("live", False)] if live else [])
    # State tạm mới cho mỗi suite (và tách thư mục cho từng agent/mode); tự dọn khi xong.
    with tempfile.TemporaryDirectory(prefix="day18-bench-") as tmp:
        for mode, force_offline in modes:
            for name, cls in (("Baseline", BaselineAgent), ("Advanced", AdvancedAgent)):
                label = name if not live else f"{name} ({mode})"
                suite_config = replace(
                    base_config,
                    state_dir=Path(tmp) / f"{name.lower()}-{mode}",
                    live_mode=not force_offline,
                )
                suite_config.state_dir.mkdir(parents=True, exist_ok=True)
                agent = cls(suite_config, force_offline=force_offline)
                rows.append(run_agent_benchmark(label, agent, conversations, suite_config))
                if not force_offline:
                    live_agents.append((label, agent))
    print(f"## {title}")
    print(
        f"Dataset: {path.relative_to(base_config.base_dir).as_posix()} | conversations={len(conversations)} "
        f"| turns={turns} | recall questions={questions} | compact threshold={base_config.compact_threshold_tokens} "
        f"tokens, keep={base_config.compact_keep_messages} messages"
    )
    if live:
        print(f"Live model: {base_config.model.provider} / {base_config.model.model_name}")
    print()
    print(format_rows(rows))
    print()
    if live_agents:
        print("Live API usage (token do provider báo về):")
        print(_live_usage_table(live_agents))
        print()
    print("Recall details:")
    print(_format_details(rows))
    print()
    return rows


def main(argv: list[str] | None = None) -> None:
    """Chạy hai suite Standard và Long-Context Stress, in hai bảng 6 chỉ số.

    Tuỳ chọn (bonus B3): `--live` chạy thêm agent live để so offline/live;
    `--suite standard|stress|all` chọn suite (mặc định all).
    """

    import argparse

    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument("--live", action="store_true", help="so sánh thêm với LLM thật (cần .env)")
    parser.add_argument("--suite", choices=("standard", "stress", "all"), default="all")
    args = parser.parse_args(argv)

    config = load_config(Path(__file__).resolve().parents[2])
    if args.live and not config.live_mode:
        raise SystemExit("Live mode chưa bật: cần LLM_PROVIDER, key của provider và LAB_FORCE_OFFLINE khác 1 trong .env.")
    if args.suite in ("standard", "all"):
        run_suite("Standard benchmark", config.data_dir / "conversations.json", config, live=args.live)
    if args.suite in ("stress", "all"):
        run_suite("Long-context stress benchmark", config.data_dir / "advanced_long_context.json", config, live=args.live)


if __name__ == "__main__":
    import sys

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    main()
