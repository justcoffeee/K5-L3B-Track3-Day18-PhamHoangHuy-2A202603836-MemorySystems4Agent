from __future__ import annotations

import unicodedata
from dataclasses import replace
from pathlib import Path

import pytest

from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from config import load_config
from memory_store import (
    CompactMemoryManager,
    UserProfileStore,
    estimate_tokens,
    extract_profile_updates,
)
import benchmark


def make_config(tmp_path: Path):
    """Config cô lập: state trong tmp_path, ngưỡng compact nhỏ để compact xảy ra nhanh."""

    state_dir = tmp_path / "state"
    state_dir.mkdir(parents=True, exist_ok=True)
    return replace(
        load_config(tmp_path),
        state_dir=state_dir,
        compact_threshold_tokens=80,
        compact_keep_messages=2,
        live_mode=False,
    )


def norm(text: str) -> str:
    return unicodedata.normalize("NFC", text).casefold()


def ask(agent, user: str, thread: str, message: str) -> str:
    result = agent.reply(user, thread, message)
    assert isinstance(result, dict) and isinstance(result["response"], str)
    return norm(result["response"])


# ---------------------------------------------------------------------------
# 4 test cốt lõi (CP5)
# ---------------------------------------------------------------------------


def test_user_markdown_read_write_edit(tmp_path: Path) -> None:
    store = UserProfileStore(tmp_path / "profiles")
    assert store.read_text("quoc_bao") == ""
    assert store.file_size("quoc_bao") == 0

    path = store.write_text("quoc_bao", "# User.md\nNơi ở: Cần Thơ\nNơi ở: Cần Thơ\n")
    assert path == store.path_for("quoc_bao") and path.name == "User.md"
    assert store.read_text("quoc_bao").count("Cần Thơ") == 2

    # edit chỉ thay đúng lần xuất hiện đầu tiên
    assert store.edit_text("quoc_bao", "Cần Thơ", "Vũng Tàu") is True
    assert store.read_text("quoc_bao") == "# User.md\nNơi ở: Vũng Tàu\nNơi ở: Cần Thơ\n"
    assert store.edit_text("quoc_bao", "Singapore", "x") is False
    assert store.file_size("quoc_bao") == len(store.read_text("quoc_bao").encode("utf-8"))

    # upsert fact thay giá trị cũ, không đụng nội dung khác, không ảnh hưởng user khác
    store.write_text("thu_ha", "Hồ sơ riêng của Thu Hà")
    store.upsert_fact("quoc_bao", "location", "Đà Lạt")
    store.upsert_fact("quoc_bao", "location", "Quy Nhơn")
    assert store.facts("quoc_bao")["location"] == "Quy Nhơn"
    assert "Đà Lạt" not in store.read_text("quoc_bao")
    assert store.read_text("thu_ha") == "Hồ sơ riêng của Thu Hà"

    # đường dẫn không an toàn bị từ chối
    for bad in ("../escape", "a/b", "C:\\x", ""):
        with pytest.raises(ValueError):
            store.path_for(bad)


def test_compact_trigger(tmp_path: Path) -> None:
    manager = CompactMemoryManager(threshold_tokens=80, keep_messages=2)
    manager.append("t", "user", "Mình tên là Quốc Bảo. Mình sống ở Cần Thơ.")
    assert manager.compaction_count("t") == 0  # chưa vượt ngưỡng thì không compact

    long_texts = [f"Đoạn ghi chú dài số {i} về pipeline dữ liệu và hệ thống. " * 8 for i in range(6)]
    for text in long_texts:
        manager.append("t", "user", text)

    ctx = manager.context("t")
    assert manager.compaction_count("t") >= 2 and ctx["compactions"] == manager.compaction_count("t")
    # giữ đúng 2 message gần nhất, đúng thứ tự, nguyên văn
    assert ctx["messages"] == [{"role": "user", "content": t} for t in long_texts[-2:]]
    # summary kế thừa fact từ message đầu qua nhiều lần compact
    summary = norm(ctx["summary"])
    assert "quốc bảo" in summary and "cần thơ" in summary
    # summary ngắn hơn phần lịch sử bị thay
    replaced = sum(estimate_tokens(t) for t in long_texts[:-2])
    assert estimate_tokens(ctx["summary"]) < replaced
    # thread khác không bị ảnh hưởng
    assert manager.context("other") == {"messages": [], "summary": "", "compactions": 0}


def test_cross_session_recall(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    advanced = AdvancedAgent(config, force_offline=True)
    baseline = BaselineAgent(config, force_offline=True)
    teach = "Mình tên là Quốc Bảo. Mình đang sống ở Cần Thơ và làm data engineer."
    advanced.reply("bao", "s1", teach)
    baseline.reply("bao", "s1", teach)

    # Baseline: nhớ trong thread cũ, quên ở thread mới
    assert "quốc bảo" in ask(baseline, "bao", "s1", "Mình tên gì?")
    assert "quốc bảo" not in ask(baseline, "bao", "s2", "Mình tên gì?")
    assert not list(config.state_dir.rglob("User.md")) or baseline.memory_file_size("bao") == 0

    # Advanced: instance mới + thread mới vẫn đọc được từ User.md trên đĩa
    restarted = AdvancedAgent(config, force_offline=True)
    answer = ask(restarted, "bao", "s2", "Mình tên gì, sống ở đâu và làm nghề gì?")
    assert "quốc bảo" in answer and "cần thơ" in answer and "data engineer" in answer

    # correction + nhiễu với tên/địa danh ngoài dataset
    restarted.reply("bao", "s3", "Mình không còn ở Cần Thơ nữa, giờ mình chuyển về sống ở Vũng Tàu.")
    restarted.reply("bao", "s3", "Bangkok chỉ là nơi mình đi công tác tuần trước.")
    restarted.reply("bao", "s3", "Mình có sống ở Cần Thơ không?")
    answer = ask(AdvancedAgent(config, force_offline=True), "bao", "s4", "Hiện tại mình ở đâu?")
    assert "vũng tàu" in answer
    assert "cần thơ" not in answer and "bangkok" not in answer


def test_compact_reduces_prompt_load_on_long_thread(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    baseline = BaselineAgent(config, force_offline=True)
    advanced = AdvancedAgent(config, force_offline=True)
    baseline.reply("reader", "long", "Mình tên là Thu Hà.")
    advanced.reply("reader", "long", "Mình tên là Thu Hà.")
    for idx in range(30):
        text = f"Bản tin kỹ thuật dài số {idx} về observability và chi phí hạ tầng. " * 6
        baseline.reply("reader", "long", text)
        advanced.reply("reader", "long", text)

    assert advanced.compaction_count("long") > 0 and baseline.compaction_count("long") == 0
    assert 0 < advanced.prompt_token_usage("long") < baseline.prompt_token_usage("long") / 2
    # Token hội thoại (user + assistant) không phụ thuộc compact: hai agent xấp xỉ nhau
    assert abs(advanced.token_usage("long") - baseline.token_usage("long")) < 0.1 * baseline.token_usage("long")
    # Nén không làm mất fact: vẫn nhớ tên trong cùng thread dài
    assert "thu hà" in ask(advanced, "reader", "long", "Mình tên gì?")


# ---------------------------------------------------------------------------
# Ca bổ sung ngoài dataset
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "message,key,value",
    [
        ("Mình tên là Hoàng Yến.", "name", "Hoàng Yến"),
        ("Mình làm kỹ sư phần mềm cho một công ty ở Hải Phòng.", "profession", "kỹ sư phần mềm"),
        ("Mình không làm frontend developer nữa, giờ chuyển sang data scientist.", "profession", "data scientist"),
        ("Mình nuôi một con mèo tên Mướp.", "pet", "mèo tên Mướp"),
        ("Món ăn yêu thích của mình là bún bò.", "favorite_food", "bún bò"),
    ],
)
def test_extraction_out_of_dataset(message: str, key: str, value: str) -> None:
    assert extract_profile_updates(message).get(key) == value


@pytest.mark.parametrize(
    "message",
    [
        "Mình có ở Đà Lạt không?",
        "Tokyo chỉ là nơi mình bay sang họp hai ngày.",
        "Data analyst chỉ là câu đùa thôi.",
        "Nhắc lại giúp mình tên và nơi ở.",
    ],
)
def test_questions_and_noise_are_not_facts(message: str) -> None:
    facts = extract_profile_updates(message)
    assert "location" not in facts and "profession" not in facts and "name" not in facts


def test_benchmark_rows_are_reproducible(tmp_path: Path) -> None:
    root = Path(__file__).resolve().parents[3]
    conversations = benchmark.load_conversations(root / "lab/raw-data/advanced_long_context.json")
    config = make_config(tmp_path)
    first = benchmark.run_suite(config, conversations)
    second = benchmark.run_suite(config, conversations)
    assert first == second
    baseline, advanced = first
    assert baseline.memory_growth_bytes == 0 and baseline.recall_score == 0
    assert advanced.recall_score == 1 and advanced.memory_growth_bytes > 0
    assert advanced.prompt_tokens_processed < baseline.prompt_tokens_processed
