from __future__ import annotations

import json
import tempfile
import unicodedata
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from config import load_config
from memory_store import estimate_tokens


@dataclass
class BenchmarkRow:
    agent_name: str
    agent_tokens_only: int
    prompt_tokens_processed: int
    recall_score: float
    response_quality: float
    memory_growth_bytes: int
    compactions: int


COLUMNS = (
    "Agent",
    "Agent tokens only",
    "Prompt tokens processed",
    "Cross-session recall",
    "Response quality",
    "Memory growth (bytes)",
    "Compactions",
)

# Câu trả lời thừa nhận thiếu thông tin -> không thưởng điểm "trả lời dứt khoát".
_MISSING_MARKERS = ("chưa có thông tin", "không biết", "không có thông tin", "không nhớ")
CONCISE_TOKEN_LIMIT = 60


def _norm(text: str) -> str:
    return unicodedata.normalize("NFC", text or "").casefold()


def load_conversations(path: Path) -> list[dict[str, Any]]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError(f"{path} must contain a list of conversations")
    return data


def recall_points(answer: str, expected: list[str]) -> float:
    """1 nếu chứa đủ mọi chuỗi kỳ vọng, 0.5 nếu chứa một phần, 0 nếu không có / expected rỗng."""

    if not expected:
        return 0
    normalized = _norm(answer)
    hits = sum(1 for item in expected if _norm(item) in normalized)
    if hits == len(expected):
        return 1
    return 0.5 if hits else 0


def heuristic_quality(answer: str, expected: list[str]) -> float:
    """Quality 0–5 (heuristic offline, không phải đánh giá ngữ nghĩa):

    - 3 × recall_points (0 / 1.5 / 3): đúng fact cần nhắc lại
    - +1 nếu trả lời gọn (1..60 token ước lượng)
    - +1 nếu không thừa nhận thiếu thông tin ("chưa có thông tin", "không biết", ...)
    Câu trả lời rỗng = 0.
    """

    if not (answer or "").strip():
        return 0.0
    score = 3 * recall_points(answer, expected)
    if estimate_tokens(answer) <= CONCISE_TOKEN_LIMIT:
        score += 1
    if not any(marker in _norm(answer) for marker in _MISSING_MARKERS):
        score += 1
    return float(max(0.0, min(5.0, score)))


def run_agent_benchmark(agent_name: str, agent, conversations: list[dict[str, Any]], config) -> BenchmarkRow:
    """Chạy một agent theo giao thức thống nhất (xem docs/contracts.md).

    Training turns của mỗi conversation vào một thread riêng; ngay sau đó mỗi câu recall dùng một
    thread mới. Token/prompt/compaction được cộng trên mọi thread đã dùng (training + recall).
    `expected_contains` chỉ dùng để chấm, không bao giờ được đưa vào agent.
    """

    users = list(dict.fromkeys(str(c["user_id"]) for c in conversations))
    size_before = {user: agent.memory_file_size(user) for user in users}
    threads: list[str] = []
    recall_scores: list[float] = []
    quality_scores: list[float] = []

    for index, conversation in enumerate(conversations):
        user_id = str(conversation["user_id"])
        conv_id = str(conversation.get("id", index))
        train_thread = f"{agent_name}:{index:03d}:{conv_id}:train"
        threads.append(train_thread)
        for turn in conversation.get("turns", []):
            agent.reply(user_id, train_thread, turn)

        for q_index, item in enumerate(conversation.get("recall_questions", [])):
            recall_thread = f"{agent_name}:{index:03d}:{conv_id}:recall:{q_index}"
            threads.append(recall_thread)
            result = agent.reply(user_id, recall_thread, str(item["question"]))
            answer = str(result.get("response", "")) if isinstance(result, dict) else ""
            expected = list(item.get("expected_contains", []))
            recall_scores.append(recall_points(answer, expected))
            quality_scores.append(heuristic_quality(answer, expected))

    size_after = {user: agent.memory_file_size(user) for user in users}
    return BenchmarkRow(
        agent_name=agent_name,
        agent_tokens_only=sum(agent.token_usage(t) for t in threads),
        prompt_tokens_processed=sum(agent.prompt_token_usage(t) for t in threads),
        recall_score=round(sum(recall_scores) / len(recall_scores), 4) if recall_scores else 0.0,
        response_quality=round(sum(quality_scores) / len(quality_scores), 4) if quality_scores else 0.0,
        memory_growth_bytes=sum(size_after[u] - size_before[u] for u in users),
        compactions=sum(agent.compaction_count(t) for t in threads),
    )


def format_rows(rows: list[BenchmarkRow]) -> str:
    """Bảng markdown với đủ 6 chỉ số."""

    lines = [
        "| " + " | ".join(COLUMNS) + " |",
        "|" + "|".join(["---"] + ["---:"] * (len(COLUMNS) - 1)) + "|",
    ]
    for row in rows:
        values = [
            row.agent_name,
            str(row.agent_tokens_only),
            str(row.prompt_tokens_processed),
            f"{row.recall_score:.3f}",
            f"{row.response_quality:.2f}",
            str(row.memory_growth_bytes),
            str(row.compactions),
        ]
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines)


def run_suite(config, conversations: list[dict[str, Any]]) -> list[BenchmarkRow]:
    """Mỗi agent nhận state tạm mới (TemporaryDirectory), tự dọn sau khi chạy xong."""

    rows = []
    for name, agent_cls in (("Baseline", BaselineAgent), ("Advanced", AdvancedAgent)):
        with tempfile.TemporaryDirectory(prefix=f"day18-{name.lower()}-") as tmp:
            suite_config = replace(config, state_dir=Path(tmp))
            agent = agent_cls(suite_config, force_offline=True)
            rows.append(run_agent_benchmark(name, agent, conversations, suite_config))
    return rows


def _describe(conversations: list[dict[str, Any]]) -> str:
    turns = sum(len(c.get("turns", [])) for c in conversations)
    questions = sum(len(c.get("recall_questions", [])) for c in conversations)
    return f"{len(conversations)} conversations / {turns} turns / {questions} recall questions"


def main() -> None:
    root = Path(__file__).resolve().parents[2]
    config = load_config(root)
    suites = (
        ("Standard benchmark", root / "lab/raw-data/conversations.json"),
        ("Long-context stress benchmark", root / "lab/raw-data/advanced_long_context.json"),
    )
    print(
        f"Offline deterministic run · compact_threshold_tokens={config.compact_threshold_tokens}"
        f" · compact_keep_messages={config.compact_keep_messages}"
    )
    for title, path in suites:
        conversations = load_conversations(path)
        rows = run_suite(config, conversations)
        print()
        print(f"## {title} ({_describe(conversations)})")
        print()
        print(format_rows(rows))
    print()
    print(
        "Quality = 3*recall + 1 (<= 60 tokens) + 1 (no missing-info admission), range 0-5; "
        "tokens use estimate_tokens = ceil(chars/4)."
    )


if __name__ == "__main__":
    main()
