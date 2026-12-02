from __future__ import annotations

import math
import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path

from vi_text import find_known_locations, normalize_text, split_sentences

# Schema gợi ý (CHO SẴN): các field mà câu hỏi recall trong `lab/raw-data/` cần tới.
# Không bắt buộc lưu đúng dạng key-value này (lưu câu khẳng định nguyên văn rồi truy xuất
# theo từ khoá cũng được); tách fact thành field có cấu trúc là hướng bonus "Entity extraction".
PROFILE_FIELDS = {
    "name": "Tên",
    "location": "Nơi ở hiện tại",
    "profession": "Nghề nghiệp hiện tại",
    "response_style": "Style trả lời mong muốn",
    "interests": "Mối quan tâm kỹ thuật",
    "favorite_drink": "Đồ uống yêu thích",
    "favorite_food": "Món ăn yêu thích",
    "pet": "Thú cưng",
}

# Field nhận nhiều giá trị cộng dồn (preference); các field còn lại là đơn trị: giá trị mới thay giá trị cũ.
MULTI_VALUE_FIELDS = {"response_style", "interests"}
MULTI_VALUE_SEP = ", "
MAX_MULTI_VALUES = 10


def estimate_tokens(text: str) -> int:
    """Ước lượng token: ~4 ký tự / token, làm tròn lên; chuỗi rỗng/khoảng trắng = 0.

    Dùng chung cho cả hai agent, compact memory và benchmark để phép so sánh cùng thước đo.
    """

    stripped = (text or "").strip()
    if not stripped:
        return 0
    return max(1, math.ceil(len(stripped) / 4))


def _fold(text: str) -> str:
    return unicodedata.normalize("NFC", text or "").casefold()


# ---------------------------------------------------------------------------
# Persistent profile: một file `User.md` cho mỗi user
# ---------------------------------------------------------------------------

_SAFE_USER_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")
_FACT_LINE = re.compile(r"^- \*\*[^*\n]+\*\* \(`(\w+)`\): (.*)$", re.M)
DEFAULT_PROFILE_HEADER = "# User.md\n\n## Facts\n"


@dataclass
class UserProfileStore:
    """Persistent storage for `User.md`: `<root_dir>/<user_id>/User.md`.

    User ID chỉ chấp nhận chữ/số/`_`/`-` (không có `/`, `\\`, `..`, `:`), ID khác bị từ chối bằng
    `ValueError` để không thể ghi ra ngoài `root_dir`. Hai ID hợp lệ khác nhau luôn ra hai file khác nhau.
    """

    root_dir: Path

    def path_for(self, user_id: str) -> Path:
        if not isinstance(user_id, str) or not _SAFE_USER_ID.fullmatch(user_id):
            raise ValueError(f"Unsafe user id: {user_id!r}")
        root = Path(self.root_dir).resolve()
        path = (root / user_id / "User.md").resolve()
        if not path.is_relative_to(root):
            raise ValueError(f"User id escapes profile root: {user_id!r}")
        return path

    def read_text(self, user_id: str) -> str:
        path = self.path_for(user_id)
        if not path.exists():
            return ""
        return path.read_bytes().decode("utf-8")

    def write_text(self, user_id: str, content: str) -> Path:
        path = self.path_for(user_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        # Ghi bytes để không bị đổi LF -> CRLF trên Windows (file_size phải khớp nội dung).
        path.write_bytes(content.encode("utf-8"))
        return path

    def edit_text(self, user_id: str, search_text: str, replacement: str) -> bool:
        if not search_text:
            return False
        current = self.read_text(user_id)
        if search_text not in current:
            return False
        self.write_text(user_id, current.replace(search_text, replacement, 1))
        return True

    def file_size(self, user_id: str) -> int:
        path = self.path_for(user_id)
        return path.stat().st_size if path.exists() else 0

    # --- helpers có cấu trúc (dựa trên CRUD ở trên) ---------------------------------

    def facts(self, user_id: str) -> dict[str, str]:
        """Đọc các dòng fact `- **Nhãn** (`key`): value` trong User.md."""

        return {m.group(1): m.group(2).strip() for m in _FACT_LINE.finditer(self.read_text(user_id))}

    def upsert_fact(self, user_id: str, key: str, value: str) -> bool:
        """Thêm hoặc thay một fact; giữ nguyên mọi nội dung khác của User.md. Trả True nếu file đổi."""

        value = normalize_text(value)
        if not value:
            return False
        label = PROFILE_FIELDS.get(key, key)
        new_line = f"- **{label}** (`{key}`): {value}"
        text = self.read_text(user_id)
        for match in _FACT_LINE.finditer(text):
            if match.group(1) == key:
                if match.group(0) == new_line:
                    return False
                return self.edit_text(user_id, match.group(0), new_line)
        if not text.strip():
            text = DEFAULT_PROFILE_HEADER
        if not text.endswith("\n"):
            text += "\n"
        self.write_text(user_id, text + new_line + "\n")
        return True

    def apply_updates(self, user_id: str, updates: dict[str, str]) -> dict[str, str]:
        """Ghi các fact mới: field đơn trị bị thay, field preference được cộng dồn."""

        if not updates:
            return {}
        current = self.facts(user_id)
        changed: dict[str, str] = {}
        for key, value in updates.items():
            merged = merge_fact(key, current.get(key, ""), value)
            if self.upsert_fact(user_id, key, merged):
                changed[key] = merged
                current[key] = merged
        return changed


def merge_fact(key: str, old: str, new: str) -> str:
    if key not in MULTI_VALUE_FIELDS or not old:
        return new
    # Giá trị được nhắc lại chuyển về cuối (mới nhất); khi vượt giới hạn thì bỏ giá trị lâu không nhắc.
    items: list[str] = []
    for item in [*old.split(MULTI_VALUE_SEP), *new.split(MULTI_VALUE_SEP)]:
        item = item.strip()
        if item:
            items = [x for x in items if _fold(x) != _fold(item)] + [item]
    return MULTI_VALUE_SEP.join(items[-MAX_MULTI_VALUES:])


# ---------------------------------------------------------------------------
# Fact extraction (heuristic, tiếng Việt)
# ---------------------------------------------------------------------------

_QUESTION_END = re.compile(r"(?:\b(?:gì|đâu|nào|bao nhiêu|không|chưa)|phải không|là ai)\s*$")
# Mệnh đề chứa các dấu hiệu này không được dùng làm fact hiện tại: phủ định, quá khứ, nhiễu, giả định.
_NEGATIVE_CLAUSE = re.compile(
    r"không còn|không sống|không ở|không phải|không làm|chứ không|trước đó|trước đây|lúc đầu|"
    r"hồi trước|\btừng\b|chỉ là|\bhọp\b|công tác|du lịch|bay ra|\bghé\b|\bđùa\b|\bcũ\b|\bđừng\b"
)
_CLAUSE_SPLIT = re.compile(r"\s*[,;:]\s*|\s+(?:chứ|nhưng|mặc dù|dù|thay vì|tuy)\s+")
_HYPOTHETICAL_START = re.compile(r"^(?:nếu|giả sử|lỡ)\b")

_LIVE_BEFORE = re.compile(r"(?:\bở|\bsống|\btại|chuyển (?:về|đến|tới)|\bsang|\blà)\s*$")
_LIVE_AFTER = re.compile(r"^\s*là nơi (?:mình |tôi |em )?(?:đang |hiện )?(?:sống|ở)\b")
_LIVE_MARKER_FALLBACK = re.compile(
    r"(?:sống ở|sống tại|đang ở|hiện ở|chuyển về|chuyển đến|chuyển tới|nơi ở(?: hiện tại)? là)\s+"
)

_ROLE_EN = (
    "engineer", "developer", "manager", "designer", "scientist", "analyst", "architect", "researcher",
    "consultant", "tester", "intern", "lead", "administrator", "admin", "officer", "specialist", "founder",
)
_ROLE_VI = (
    "kỹ sư", "lập trình viên", "giáo viên", "giảng viên", "bác sĩ", "y tá", "kế toán", "luật sư",
    "nhà thiết kế", "nhà nghiên cứu", "nhân viên", "sinh viên", "dược sĩ", "kiến trúc sư",
)
_ROLE_VI_PATTERN = re.compile(r"\b(" + "|".join(_ROLE_VI) + r")\b")
_ROLE_EN_PATTERN = re.compile(r"\b(" + "|".join(_ROLE_EN) + r")\b", re.I)
_JOB_MARKER = re.compile(r"\b(?:làm|là|nghề|nghề nghiệp|chuyển sang)\s+(?:một\s+|1\s+)?$")
_VI_ROLE_STOP = {"cho", "ở", "tại", "và", "của", "nữa", "rồi", "mà", "thì", "hiện", "vẫn", "nhé", "đó", "từ"}

_NAME_MARKERS = (
    re.compile(r"\b(?:mình|tôi|em|tớ)\s+tên(?:\s+là)?\s+", re.I),
    re.compile(r"\btên\s+(?:của\s+)?(?:mình|tôi|em|tớ)\s+(?:vẫn\s+)?là\s+", re.I),
    re.compile(r"(?:^|[:,]\s*)tên\s+(?:là\s+)?", re.I),
    re.compile(r"\b(?:gọi mình là|gọi tôi là)\s+", re.I),
    re.compile(r"\b(?:mình|tôi)\s+là\s+", re.I),
)

_DRINK = re.compile(
    r"đồ uống (?:yêu thích|ưa thích|ruột)(?: của (?:mình|tôi))?(?: vẫn)? (?:là|:)\s*([^,.;!?]+)"
    r"|(?:mình|tôi) (?:thích|hay|thường) uống\s+([^,.;!?]+)",
    re.I,
)
_FOOD = re.compile(
    r"món(?: ăn)? (?:yêu thích|ưa thích|ruột)(?: của (?:mình|tôi))?(?: vẫn)? (?:là|:)\s*([^,.;!?]+)"
    r"|(?:mình|tôi) (?:thích|hay) ăn(?: nhất)?(?: là)?\s+([^,.;!?]+)",
    re.I,
)
_PET = re.compile(r"(?:mình|tôi|em) (?:có )?nuôi (?:một |1 )?(?:bé |con |chú |em )?([^,.;!?]+)", re.I)
_VALUE_CUT = re.compile(r"\s+(?:nhưng|và đang|mỗi|vì|để|nhé)\b.*$", re.I)

_STYLE_TOPIC = re.compile(r"trả lời|câu trả lời|giải thích|style|trình bày|phong cách")
_STYLE_PREF = re.compile(r"\b(?:muốn|(?<!giải )thích|hãy|ưu tiên|giữ|nên|mong)\b")
_STYLE_DESCRIPTORS = (
    (re.compile(r"ngắn gọn|\bgọn\b|bullet ngắn|trả lời ngắn|câu trả lời ngắn|\bngắn và\b"), "ngắn gọn"),
    (re.compile(r"(?:không|đừng)[^.]{0,25}lan man"), "không lan man"),
    (re.compile(r"\brõ ý\b"), "rõ ý"),
    (re.compile(r"có cấu trúc"), "có cấu trúc"),
    (re.compile(r"ví dụ thực tế"), "có ví dụ thực tế"),
    (re.compile(r"ví dụ thực chiến"), "có ví dụ thực chiến"),
    (re.compile(r"trade-off"), "nhấn trade-off"),
    (re.compile(r"định lượng|số liệu"), "có số liệu"),
    (re.compile(r"chi tiết"), "chi tiết"),
)
_BULLET_COUNT = re.compile(r"(\d+)\s*bullet")

_INTEREST_TRIGGER = re.compile(
    r"(?<!không )(?<!giải )(?<!yêu )\b(?:thích|quan tâm(?: nhiều)?(?: đến| tới| về)?|đam mê)\s+"
)
# Từ tiếng Việt không dấu hay gặp: không coi là tên công nghệ dù toàn ký tự ASCII.
_PLAIN_VI_WORDS = {
    "nghe", "xem", "tin", "cho", "con", "anh", "chi", "ban", "theo", "trong", "khi", "nhanh", "sinh",
    "minh", "mua", "choi", "kinh", "nhau", "ngoai", "the", "nhu", "kieu", "phim", "sach", "style",
    "sang", "la", "lam", "va", "thi", "nay", "hay", "nhom", "mot",
}
_RECALL_REQUEST = re.compile(
    r"^(?:bạn\s+)?(?:hãy\s+|thử\s+)?(?:nhắc lại|tóm tắt|nhớ lại|kể lại)\s+(?:giúp|cho|ngắn|về|xem)"
)
_INTEREST_CUT = re.compile(r"\s+(?:vì|để|hơn|cho|khi|nên)\b.*$")


def is_question(sentence: str) -> bool:
    text = normalize_text(sentence)
    if text.endswith("?"):
        return True
    return bool(_QUESTION_END.search(_fold(text).rstrip(" .!…")))


def _clauses(sentence: str) -> list[str]:
    return [c for c in _CLAUSE_SPLIT.split(sentence) if c.strip()]


def _is_ascii_word(word: str) -> bool:
    return bool(word) and all(ord(ch) < 128 for ch in word) and any(ch.isalpha() for ch in word)


def _capitalized_run(text: str, max_words: int = 4) -> str:
    words: list[str] = []
    for raw in text.split():
        word = raw.strip(",.;:!?\"'()")
        if not word or not word[0].isupper():
            break
        words.append(word)
        if raw[-1:] in ",.;:!?" or len(words) >= max_words:
            break
    return " ".join(words)


def _extract_name(sentence: str) -> str | None:
    for pattern in _NAME_MARKERS:
        for match in pattern.finditer(sentence):
            rest = sentence[match.end():]
            name = _capitalized_run(rest)
            if not name:
                continue
            after = rest[len(name):].strip().split(" ", 1)[0].casefold() if rest[len(name):].strip() else ""
            # "Mình là MLOps engineer" là nghề, không phải tên.
            if _ROLE_EN_PATTERN.fullmatch(after or "-") or _ROLE_EN_PATTERN.search(name):
                continue
            return name
    return None


def _location_candidates(clause: str) -> list[tuple[str, int, int]]:
    found = [(name, pos, pos + len(name)) for name, pos in find_known_locations(clause)]
    for match in _LIVE_MARKER_FALLBACK.finditer(clause):
        name = _capitalized_run(clause[match.end():], max_words=3)
        if name and not any(start <= match.end() < end for _, start, end in found):
            found.append((name, match.end(), match.end() + len(name)))
    return sorted(found, key=lambda item: item[1])


def _extract_location(sentence: str) -> str | None:
    folded_sentence = _fold(sentence)
    if _HYPOTHETICAL_START.search(folded_sentence):
        return None
    # "từ X sang Y" -> Y là giá trị mới.
    chosen: str | None = None
    for clause in _clauses(normalize_text(sentence)):
        folded = _fold(clause)
        if _NEGATIVE_CLAUSE.search(folded):
            continue
        for name, start, end in _location_candidates(clause):
            before = _fold(clause[max(0, start - 30):start])
            after = _fold(clause[end:end + 40])
            if _LIVE_BEFORE.search(before) and not before.rstrip().endswith("từ") or _LIVE_AFTER.search(after):
                chosen = name
    return chosen


def _role_spans(clause: str) -> list[tuple[str, int]]:
    spans: list[tuple[str, int]] = []
    words = clause.split()
    offsets: list[int] = []
    cursor = 0
    for word in words:
        cursor = clause.index(word, cursor)
        offsets.append(cursor)
        cursor += len(word)
    for idx, raw in enumerate(words):
        word = raw.strip(",.;:!?")
        if _ROLE_EN_PATTERN.fullmatch(word):
            start = idx
            while start - 1 >= 0 and idx - start < 3:
                prev = words[start - 1].strip(",.;:!?")
                if (
                    not _is_ascii_word(prev)
                    or _ROLE_EN_PATTERN.fullmatch(prev)
                    or prev.casefold() in _PLAIN_VI_WORDS
                ):
                    break
                start -= 1
            title = " ".join(w.strip(",.;:!?") for w in words[start:idx + 1])
            spans.append((title, offsets[start]))
    for match in _ROLE_VI_PATTERN.finditer(_fold(clause)):
        tail = clause[match.end():].split()
        extra: list[str] = []
        for raw in tail[:2]:
            word = raw.strip(",.;:!?")
            if not word or _fold(word) in _VI_ROLE_STOP:
                break
            extra.append(word)
            if raw[-1:] in ",.;:!?":
                break
        title = " ".join([clause[match.start():match.end()], *extra])
        spans.append((title, match.start()))
    return spans


def _extract_profession(sentence: str) -> str | None:
    if _HYPOTHETICAL_START.search(_fold(sentence)):
        return None
    chosen: str | None = None
    for clause in _clauses(normalize_text(sentence)):
        if _NEGATIVE_CLAUSE.search(_fold(clause)):
            continue
        for title, start in _role_spans(clause):
            before = _fold(clause[max(0, start - 40):start])
            if _JOB_MARKER.search(before):
                chosen = title
    return chosen


def _extract_style(sentence: str) -> str | None:
    folded = _fold(sentence)
    if not (_STYLE_TOPIC.search(folded) and _STYLE_PREF.search(folded)):
        return None
    labels: list[str] = []
    for match in _BULLET_COUNT.finditer(folded):
        labels.append(f"{match.group(1)} bullet")
    if not labels and "bullet" in folded:
        labels.append("dạng bullet")
    for pattern, label in _STYLE_DESCRIPTORS:
        if pattern.search(folded) and label not in labels:
            labels.append(label)
    return MULTI_VALUE_SEP.join(labels) or None


def _extract_interests(sentence: str) -> str | None:
    folded = _fold(sentence)
    if _DRINK.search(sentence) or _FOOD.search(sentence) or _STYLE_TOPIC.search(folded) and "thích" not in folded:
        return None
    items: list[str] = []
    for match in _INTEREST_TRIGGER.finditer(folded):
        start = match.end()
        stop = re.search(r"[.;!?]", sentence[start:])
        segment = sentence[start:start + stop.start()] if stop else sentence[start:]
        for raw in re.split(r",\s*|\s+và\s+", segment):
            item = _INTEREST_CUT.sub("", raw.strip()).strip()
            if item.startswith("và "):
                item = item[3:]
            first = item.split(" ", 1)[0] if item else ""
            looks_technical = _is_ascii_word(first) and (
                any(ch.isupper() for ch in first) or (len(first) >= 4 and first.casefold() not in _PLAIN_VI_WORDS)
            )
            if looks_technical and len(item.split()) <= 4:
                items.append(item)
    return MULTI_VALUE_SEP.join(items) or None


def _clean_value(value: str | None) -> str | None:
    if not value:
        return None
    value = _VALUE_CUT.sub("", normalize_text(value)).strip(" .,:;")
    if not value or _fold(value) in {"gì", "gì đó", "con gì", "là gì"}:
        return None
    return value


def extract_profile_updates(message: str) -> dict[str, str]:
    """Chuyển câu người dùng thành fact ổn định theo `PROFILE_FIELDS`.

    - Bỏ câu hỏi (kết thúc `?` hoặc từ để hỏi cuối câu).
    - Tách mệnh đề; bỏ mệnh đề phủ định/quá khứ/nhiễu ("không còn", "chỉ là nơi đi họp", "câu đùa").
    - Với nơi ở/nghề, giá trị khẳng định cuối cùng trong câu thắng (xử lý "không còn X, giờ Y").
    - Câu sau trong cùng message ghi đè câu trước.
    """

    updates: dict[str, str] = {}
    for sentence in split_sentences(message):
        if is_question(sentence) or _RECALL_REQUEST.search(_fold(sentence)):
            continue
        candidates = {
            "name": _extract_name(sentence),
            "location": _extract_location(sentence),
            "profession": _extract_profession(sentence),
            "response_style": _extract_style(sentence),
            "interests": _extract_interests(sentence),
        }
        drink = _DRINK.search(sentence)
        food = _FOOD.search(sentence)
        pet = _PET.search(sentence)
        candidates["favorite_drink"] = _clean_value(drink and (drink.group(1) or drink.group(2)))
        candidates["favorite_food"] = _clean_value(food and (food.group(1) or food.group(2)))
        candidates["pet"] = _clean_value(pet and pet.group(1))
        for key, value in candidates.items():
            if value:
                updates[key] = merge_fact(key, updates.get(key, ""), value)
    return updates


# ---------------------------------------------------------------------------
# Trả lời offline từ fact (dùng chung cho Baseline và Advanced)
# ---------------------------------------------------------------------------

_RECALL_VERB = re.compile(r"nhắc lại|tóm tắt|nhớ lại|cho mình biết|kể lại|là ai")
_FIELD_QUERIES = {
    "name": re.compile(r"\btên\b|là ai"),
    "location": re.compile(r"ở đâu|nơi ở|\bsống\b|đang ở|còn ở"),
    "profession": re.compile(r"\bnghề|làm gì|công việc"),
    "response_style": re.compile(r"style|kiểu trả lời|cách trả lời|trả lời như thế nào|phong cách|trả lời mình thích"),
    "interests": re.compile(r"quan tâm"),
    "favorite_drink": re.compile(r"đồ uống|uống gì|thức uống"),
    "favorite_food": re.compile(r"món ăn|ăn gì|món gì"),
    "pet": re.compile(r"\bnuôi\b|thú cưng|con gì"),
}
_OVERVIEW_FIELDS = ("name", "location", "profession", "interests")


def requested_fields(message: str) -> list[str]:
    """Các field mà message đang hỏi lại; rỗng nếu message không phải câu hỏi/yêu cầu nhắc lại."""

    folded = _fold(message)
    if not (any(is_question(s) for s in split_sentences(message)) or _RECALL_VERB.search(folded)):
        return []
    fields = [key for key, pattern in _FIELD_QUERIES.items() if pattern.search(folded)]
    if not fields and re.search(r"là ai|về mình|tóm tắt|biết .+ không", folded):
        fields = list(_OVERVIEW_FIELDS)
    return fields


def compose_offline_reply(message: str, facts: dict[str, str], learned: dict[str, str]) -> str:
    """Response offline xác định: trả lời từ `facts` nếu là câu hỏi recall, nếu không thì xác nhận."""

    fields = requested_fields(message)
    if fields:
        parts = []
        for key in fields:
            value = facts.get(key)
            parts.append(f"{PROFILE_FIELDS[key]}: {value}" if value else f"{PROFILE_FIELDS[key]}: chưa có thông tin")
        return "; ".join(parts) + "."
    if learned:
        return "Đã ghi nhận " + "; ".join(f"{PROFILE_FIELDS.get(k, k)}: {v}" for k, v in learned.items()) + "."
    return "Đã ghi nhận."


# ---------------------------------------------------------------------------
# Compact memory
# ---------------------------------------------------------------------------

_SNIPPET_WORDS = 10


def _snippet(text: str, words: int = _SNIPPET_WORDS) -> str:
    parts = normalize_text(text).split()
    return " ".join(parts[:words]) + (" …" if len(parts) > words else "")


def _render_summary(facts: dict[str, str], notes: list[str]) -> str:
    lines: list[str] = []
    if facts:
        lines.append("Fact: " + "; ".join(f"{PROFILE_FIELDS.get(k, k)}={v}" for k, v in facts.items()))
    if notes:
        lines.append("Đã bàn: " + " | ".join(notes))
    return "\n".join(lines)


def _digest(messages: list[dict[str, str]], facts: dict[str, str], notes: list[str], max_items: int) -> None:
    """Gộp message cũ vào facts (mới đè cũ) + ghi chú ngắn của user (giữ tối đa `max_items`)."""

    for message in messages:
        if message.get("role") != "user":
            continue  # câu trả lời của agent suy ra được từ fact, không cần mang theo
        content = message.get("content", "")
        for key, value in extract_profile_updates(content).items():
            facts[key] = merge_fact(key, facts.get(key, ""), value)
        notes.append(_snippet(content))
    del notes[:-max_items or len(notes)]


def summarize_messages(messages: list[dict[str, str]], max_items: int = 6) -> str:
    """Summary heuristic: fact ổn định trích từ message + tối đa `max_items` ghi chú 10 từ đầu."""

    facts: dict[str, str] = {}
    notes: list[str] = []
    _digest(messages, facts, notes, max_items)
    return _render_summary(facts, notes)


@dataclass
class CompactMemoryManager:
    """Compact memory cho thread dài.

    - Giữ nguyên `keep_messages` message gần nhất.
    - Khi `summary + messages` vượt `threshold_tokens` và còn message cũ hơn phần recent,
      chuyển phần cũ vào summary (kế thừa fact/ghi chú của summary trước) và tăng counter.
    """

    threshold_tokens: int
    keep_messages: int
    state: dict[str, dict[str, object]] = field(default_factory=dict)
    max_notes: int = 6

    def _thread(self, thread_id: str) -> dict[str, object]:
        return self.state.setdefault(
            thread_id, {"messages": [], "summary": "", "compactions": 0, "facts": {}, "notes": []}
        )

    def context_tokens(self, thread_id: str) -> int:
        ctx = self.context(thread_id)
        return estimate_tokens(ctx["summary"]) + sum(estimate_tokens(m["content"]) for m in ctx["messages"])

    def append(self, thread_id: str, role: str, content: str) -> None:
        thread = self._thread(thread_id)
        messages: list[dict[str, str]] = thread["messages"]  # type: ignore[assignment]
        messages.append({"role": role, "content": content})
        keep = max(0, int(self.keep_messages))
        if len(messages) <= keep or self.context_tokens(thread_id) <= self.threshold_tokens:
            return
        cut = len(messages) - keep
        old, recent = messages[:cut], messages[cut:]
        _digest(old, thread["facts"], thread["notes"], self.max_notes)  # type: ignore[arg-type]
        thread["messages"] = recent
        thread["summary"] = _render_summary(thread["facts"], thread["notes"])  # type: ignore[arg-type]
        thread["compactions"] = int(thread["compactions"]) + 1

    def context(self, thread_id: str) -> dict[str, object]:
        thread = self.state.get(thread_id)
        if thread is None:
            return {"messages": [], "summary": "", "compactions": 0}
        return {
            "messages": [dict(m) for m in thread["messages"]],  # type: ignore[union-attr]
            "summary": str(thread["summary"]),
            "compactions": int(thread["compactions"]),
        }

    def compaction_count(self, thread_id: str) -> int:
        thread = self.state.get(thread_id)
        return int(thread["compactions"]) if thread else 0
