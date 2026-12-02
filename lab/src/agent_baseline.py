from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from config import LabConfig, load_config
from memory_store import compose_offline_reply, estimate_tokens, extract_profile_updates, merge_fact
from model_provider import build_chat_model


@dataclass
class SessionState:
    messages: list[dict[str, str]] = field(default_factory=list)
    token_usage: int = 0
    prompt_tokens_processed: int = 0
    # Fact suy ra từ chính lịch sử của thread này (chỉ sống trong RAM, mất khi sang thread mới).
    facts: dict[str, str] = field(default_factory=dict)


class BaselineAgent:
    """Agent A: chỉ có within-session memory.

    - Mỗi (user, thread) có một `SessionState` riêng; thread mới bắt đầu trắng dù cùng user.
    - Không ghi `User.md`, không compact: mỗi lượt xử lý lại toàn bộ lịch sử của thread.
    """

    def __init__(self, config: LabConfig | None = None, force_offline: bool = False) -> None:
        self.config = config or load_config()
        self.force_offline = force_offline
        self.sessions: dict[str, SessionState] = {}
        self._thread_keys: dict[str, list[str]] = {}

        # (Tuỳ chọn, bonus) bật live mode khi config cho phép, ví dụ:
        # if not force_offline and self.config.live_mode:
        #     self.langchain_agent = self._maybe_build_langchain_agent()
        self.langchain_agent = None

    @staticmethod
    def _key(user_id: str, thread_id: str) -> str:
        # Tách theo cả user để hai user lỡ dùng cùng tên thread không thấy lịch sử của nhau.
        return f"{user_id}\x1f{thread_id}"

    def _session(self, user_id: str, thread_id: str) -> SessionState:
        key = self._key(user_id, thread_id)
        if key not in self.sessions:
            self.sessions[key] = SessionState()
            self._thread_keys.setdefault(thread_id, []).append(key)
        return self.sessions[key]

    def _thread_sessions(self, thread_id: str) -> list[SessionState]:
        return [self.sessions[key] for key in self._thread_keys.get(thread_id, [])]

    def reply(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        """Trả về `{"response": str, "prompt_tokens": int, "mode": "offline"}`."""

        if self.langchain_agent is not None and not self.force_offline:  # pragma: no cover - bonus live
            raise NotImplementedError("Live mode is not implemented in this submission.")
        return self._reply_offline(thread_id, message, user_id=user_id)

    def token_usage(self, thread_id: str) -> int:
        return sum(s.token_usage for s in self._thread_sessions(thread_id))

    def prompt_token_usage(self, thread_id: str) -> int:
        return sum(s.prompt_tokens_processed for s in self._thread_sessions(thread_id))

    def compaction_count(self, thread_id: str) -> int:
        # Baseline has no compact memory.
        return 0

    def memory_file_size(self, user_id: str) -> int:
        # Baseline has no persistent memory file, so memory growth is always 0.
        return 0

    def _reply_offline(self, thread_id: str, message: str, user_id: str = "default") -> dict[str, Any]:
        session = self._session(user_id, thread_id)
        learned = extract_profile_updates(message)
        for key, value in learned.items():
            session.facts[key] = merge_fact(key, session.facts.get(key, ""), value)
        session.messages.append({"role": "user", "content": message})

        # Prompt = toàn bộ lịch sử thread (đã gồm message hiện tại đúng một lần).
        prompt_tokens = sum(estimate_tokens(m["content"]) for m in session.messages)
        response = compose_offline_reply(message, session.facts, learned)

        session.messages.append({"role": "assistant", "content": response})
        session.token_usage += estimate_tokens(message) + estimate_tokens(response)
        session.prompt_tokens_processed += prompt_tokens
        return {"response": response, "prompt_tokens": prompt_tokens, "mode": "offline"}

    def _maybe_build_langchain_agent(self):
        """TUỲ CHỌN (bonus live mode) — không thực hiện trong bài nộp này."""

        raise NotImplementedError
