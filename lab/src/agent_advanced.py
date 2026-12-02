from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from config import LabConfig, load_config
from memory_store import (
    CompactMemoryManager,
    UserProfileStore,
    compose_offline_reply,
    estimate_tokens,
    extract_profile_updates,
)
from model_provider import build_chat_model


@dataclass
class AgentContext:
    user_id: str
    memory_path: str


class AdvancedAgent:
    """Agent B: ba lớp memory.

    1. within-session: recent messages trong `CompactMemoryManager`
    2. persistent: `User.md` riêng từng user (`UserProfileStore`), đọc lại được sau khi tạo instance mới
    3. compact: phần lịch sử cũ của thread dài được nén vào summary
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
        self._thread_keys: dict[str, list[str]] = {}

        # (Tuỳ chọn, bonus) bật live mode khi config cho phép, ví dụ:
        # if not force_offline and self.config.live_mode:
        #     self.langchain_agent = self._maybe_build_langchain_agent()
        self.langchain_agent = None

    def _memory_key(self, user_id: str, thread_id: str) -> str:
        """Khoá compact memory theo (user, thread) để hai user cùng tên thread không lẫn lịch sử."""

        key = f"{user_id}\x1f{thread_id}"
        keys = self._thread_keys.setdefault(thread_id, [])
        if key not in keys:
            keys.append(key)
        return key

    def reply(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        """Trả về `{"response": str, "prompt_tokens": int, "mode": "offline", ...}`."""

        if self.langchain_agent is not None and not self.force_offline:  # pragma: no cover - bonus live
            raise NotImplementedError("Live mode is not implemented in this submission.")
        return self._reply_offline(user_id, thread_id, message)

    def token_usage(self, thread_id: str) -> int:
        return self.thread_tokens.get(thread_id, 0)

    def prompt_token_usage(self, thread_id: str) -> int:
        return self.thread_prompt_tokens.get(thread_id, 0)

    def memory_file_size(self, user_id: str) -> int:
        return self.profile_store.file_size(user_id)

    def compaction_count(self, thread_id: str) -> int:
        return sum(self.compact_memory.compaction_count(key) for key in self._thread_keys.get(thread_id, []))

    def _reply_offline(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        key = self._memory_key(user_id, thread_id)

        # 1-2. trích fact ổn định và ghi vào User.md (field đơn trị bị thay -> xử lý correction)
        learned = extract_profile_updates(message)
        changed = self.profile_store.apply_updates(user_id, learned)

        # 3. append user message (có thể kích hoạt compact)
        self.compact_memory.append(key, "user", message)

        # 4. đo prompt: User.md + summary + recent (message hiện tại nằm trong recent đúng một lần)
        prompt_tokens = self._estimate_prompt_context_tokens(user_id, thread_id)

        # 5. sinh response từ hồ sơ bền vững
        response = self._offline_response(user_id, thread_id, message, learned=learned)

        # 6. append assistant + cộng counter
        self.compact_memory.append(key, "assistant", response)
        self.thread_tokens[thread_id] = self.token_usage(thread_id) + estimate_tokens(message) + estimate_tokens(response)
        self.thread_prompt_tokens[thread_id] = self.prompt_token_usage(thread_id) + prompt_tokens
        return {
            "response": response,
            "prompt_tokens": prompt_tokens,
            "profile_updates": changed,
            "mode": "offline",
        }

    def _estimate_prompt_context_tokens(self, user_id: str, thread_id: str) -> int:
        ctx = self.compact_memory.context(self._memory_key(user_id, thread_id))
        profile_tokens = estimate_tokens(self.profile_store.read_text(user_id))
        summary_tokens = estimate_tokens(ctx["summary"])  # type: ignore[arg-type]
        recent_tokens = sum(estimate_tokens(m["content"]) for m in ctx["messages"])  # type: ignore[union-attr]
        return profile_tokens + summary_tokens + recent_tokens

    def _offline_response(
        self, user_id: str, thread_id: str, message: str, learned: dict[str, str] | None = None
    ) -> str:
        """Trả lời từ `User.md` (luôn đọc từ đĩa, không giữ bản sao trên RAM)."""

        facts = self.profile_store.facts(user_id)
        return compose_offline_reply(message, facts, learned or {})

    def _maybe_build_langchain_agent(self):
        """TUỲ CHỌN (bonus live mode) — không thực hiện trong bài nộp này."""

        raise NotImplementedError
