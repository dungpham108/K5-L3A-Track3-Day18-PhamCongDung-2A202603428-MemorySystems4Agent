from __future__ import annotations

import hashlib
import math
import re
from dataclasses import dataclass, field
from pathlib import Path

from config import DEFAULT_CONFIDENCE_THRESHOLD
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

# Field nhiều giá trị: fact mới được hợp (union) với giá trị cũ thay vì ghi đè.
LIST_FIELDS = ("interests", "response_style")
LIST_SEPARATOR = "; "
# Hậu tố key cho yêu cầu bỏ mục khỏi field danh sách ("đừng dùng bullet nữa").
REMOVE_SUFFIX = "_remove"
MAX_LIST_ITEMS = 8


# ---------------------------------------------------------------------------
# Token estimator (dùng chung cho mọi agent và benchmark)
# ---------------------------------------------------------------------------


def estimate_tokens(text: str) -> int:
    """Ước lượng token xác định: ceil(số ký tự sau khi chuẩn hoá khoảng trắng / 4).

    - Chuỗi rỗng hoặc chỉ có khoảng trắng → 0.
    - Chuỗi có nội dung → số nguyên dương (tối thiểu 1).
    Đây là ước lượng thô, không phải tokenizer của model thật.
    """

    cleaned = normalize_text(text or "")
    if not cleaned:
        return 0
    return max(1, math.ceil(len(cleaned) / 4))


# ---------------------------------------------------------------------------
# Persistent profile: một User.md cho mỗi user
# ---------------------------------------------------------------------------

_SAFE_USER_ID = re.compile(r"[a-z0-9_-]{1,64}")
_WINDOWS_RESERVED = {"con", "prn", "aux", "nul", *(f"com{i}" for i in range(10)), *(f"lpt{i}" for i in range(10))}
_FACT_LINE = re.compile(r"^- (?P<label>[^\n\[]*?) \[(?P<key>[a-z_]+)\]: (?P<value>[^\n]*)$", re.M)
PROFILE_HEADER = "# User Profile\n"


@dataclass
class UserProfileStore:
    """Persistent storage for `User.md`.

    - Mỗi user id ánh xạ tới `<root_dir>/<thư mục user>/User.md`.
    - ID "an toàn" (chữ thường, số, `_`, `-`) dùng trực tiếp làm tên thư mục.
    - ID khác (có `/`, `..`, chữ hoa, dấu tiếng Việt, ...) được slug hoá và gắn thêm
      hash SHA-256 của ID gốc, tiền tố `@` (không thuộc tập ký tự an toàn) nên không thể
      trùng với ID an toàn nào và cũng không thoát được khỏi `root_dir`.
    """

    root_dir: Path

    def path_for(self, user_id: str) -> Path:
        if not isinstance(user_id, str) or not user_id:
            raise ValueError("user_id must be a non-empty string")
        if _SAFE_USER_ID.fullmatch(user_id) and user_id not in _WINDOWS_RESERVED:
            folder = user_id
        else:
            slug = re.sub(r"[^a-z0-9]+", "-", normalize_text(user_id).casefold()).strip("-")[:32] or "user"
            digest = hashlib.sha256(user_id.encode("utf-8")).hexdigest()[:16]
            folder = f"@{slug}-{digest}"
        root = Path(self.root_dir).resolve()
        path = (root / folder / "User.md").resolve()
        if not path.is_relative_to(root):  # phòng thủ lớp hai
            raise ValueError(f"unsafe user id: {user_id!r}")
        return path

    def read_text(self, user_id: str) -> str:
        path = self.path_for(user_id)
        if not path.exists():
            return ""
        return path.read_bytes().decode("utf-8")

    def write_text(self, user_id: str, content: str) -> Path:
        path = self.path_for(user_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        # Ghi bytes để giữ nguyên ký tự xuống dòng (không đổi \n → \r\n trên Windows).
        path.write_bytes(content.encode("utf-8"))
        return path

    def edit_text(self, user_id: str, search_text: str, replacement: str) -> bool:
        if not search_text:
            return False
        content = self.read_text(user_id)
        if search_text not in content:
            return False
        self.write_text(user_id, content.replace(search_text, replacement, 1))
        return True

    def file_size(self, user_id: str) -> int:
        path = self.path_for(user_id)
        return path.stat().st_size if path.exists() else 0

    # ---- helper có cấu trúc -------------------------------------------------

    def facts(self, user_id: str) -> dict[str, str]:
        """Đọc các dòng fact `- Nhãn [key]: value` trong User.md."""

        return parse_profile_facts(self.read_text(user_id))

    def upsert_facts(self, user_id: str, updates: dict[str, str]) -> dict[str, str]:
        """Ghi các fact mới vào User.md và trả về những field thực sự thay đổi.

        Dòng của field đã có được thay bằng `edit_text` (đúng một lần); field mới được thêm
        vào cuối. Nội dung không phải fact (ghi chú tay) được giữ nguyên.
        """

        current = self.facts(user_id)
        merged = merge_facts(current, updates)
        changed = {k: v for k, v in merged.items() if current.get(k) != v}
        removed = [k for k in current if k not in merged]
        if not changed and not removed:
            return {}
        for key in removed:
            self.remove_fact(user_id, key)
        content = self.read_text(user_id)
        if changed and not content.strip():
            content = PROFILE_HEADER
            self.write_text(user_id, content)
        for key, value in changed.items():
            new_line = _fact_line(key, value)
            if key in current:
                old_line = _find_fact_line(self.read_text(user_id), key)
                if old_line is not None and self.edit_text(user_id, old_line, new_line):
                    continue
            text = self.read_text(user_id)
            if not text.endswith("\n"):
                text += "\n"
            self.write_text(user_id, text + new_line + "\n")
        return {**changed, **{f"{key}{REMOVE_SUFFIX}": current[key] for key in removed}}

    def remove_fact(self, user_id: str, key: str) -> bool:
        """Xoá dòng fact của `key` khỏi User.md (dùng edit_text). Trả về True nếu có xoá."""

        line = _find_fact_line(self.read_text(user_id), key)
        if line is None:
            return False
        return self.edit_text(user_id, line + "\n", "") or self.edit_text(user_id, line, "")


def _fact_line(key: str, value: str) -> str:
    label = PROFILE_FIELDS.get(key, key)
    return f"- {label} [{key}]: {value}"


def _find_fact_line(text: str, key: str) -> str | None:
    for match in _FACT_LINE.finditer(text):
        if match.group("key") == key:
            return match.group(0)
    return None


def parse_profile_facts(text: str) -> dict[str, str]:
    facts: dict[str, str] = {}
    for match in _FACT_LINE.finditer(text or ""):
        facts[match.group("key")] = match.group("value").strip()
    return facts


def _split_list(value: str) -> list[str]:
    return [item.strip() for item in value.split(";") if item.strip()]


def _matches_removal(item: str, removal: str) -> bool:
    item_cf, removal_cf = item.casefold(), removal.casefold()
    if removal_cf == "dạng bullet":
        return item_cf.endswith("bullet")
    return item_cf == removal_cf or item_cf.startswith(removal_cf + " ")


def merge_facts(current: dict[str, str], updates: dict[str, str]) -> dict[str, str]:
    """Gộp fact: field đơn → fact mới thay fact cũ (correction); field danh sách → hợp.

    Key dạng `<field>_remove` (chỉ cho field danh sách) xoá các mục tương ứng; nếu danh sách
    rỗng thì field bị xoá khỏi kết quả.
    """

    merged = dict(current)
    for key, value in updates.items():
        value = normalize_text(value)
        if not value:
            continue
        if key.endswith(REMOVE_SUFFIX):
            base = key[: -len(REMOVE_SUFFIX)]
            if base in LIST_FIELDS and merged.get(base):
                removals = _split_list(value)
                items = [i for i in _split_list(merged[base]) if not any(_matches_removal(i, r) for r in removals)]
                if items:
                    merged[base] = LIST_SEPARATOR.join(items)
                else:
                    merged.pop(base)
            continue
        if key in LIST_FIELDS and merged.get(key):
            items = _split_list(merged[key])
            seen = {item.casefold() for item in items}
            for item in _split_list(value):
                if item.casefold() not in seen:
                    items.append(item)
                    seen.add(item.casefold())
            if key == "response_style" and any(re.fullmatch(r"\d+ bullet", i) for i in items):
                items = [i for i in items if i != "dạng bullet"]
            merged[key] = LIST_SEPARATOR.join(items[-MAX_LIST_ITEMS:])
        else:
            merged[key] = value
    return merged


# ---------------------------------------------------------------------------
# Trích fact từ câu người dùng
# ---------------------------------------------------------------------------

_PRONOUN = r"(?:mình|tôi|tớ|em|tao)"
_QUESTION_TAIL = re.compile(
    # Không dùng re.I: "AI" viết hoa cuối câu là từ viết tắt, không phải đại từ nghi vấn "ai".
    r"(?:\b(?:là gì|gì|ở đâu|đâu|nào|không|chưa|bao nhiêu|sao|ai)|phải không)\s*[.!…]*$"
)
_QUESTION_HEAD = re.compile(r"^(?:có phải|phải chăng|liệu|bạn có biết|bạn biết)\b", re.I)
_HEDGE = re.compile(r"\b(?:hình như|có lẽ|chắc là|không chắc|có thể là|đoán là|nghe đâu)\b", re.I)
_CONDITIONAL = re.compile(r"^(?:nếu|giả sử|lỡ|khi nào)\b", re.I)
_CLAUSE_SPLIT = re.compile(r"[,;:]|\s(?:chứ|nhưng|mà|dù|mặc dù|tuy)\s", re.I)
_NEGATION = re.compile(
    r"\b(?:không|chưa|chẳng|đừng|lúc đầu|ban đầu|trước đây|trước đó|đã từng|từng|cũ)\b", re.I
)
_NOISE = re.compile(
    r"\b(?:chỉ là|đi họp|bay ra|công tác|du lịch|ghé|thăm|đùa|giỡn|nói vui|ví dụ|hay là)\b", re.I
)
_LOCATION_CUE = re.compile(
    r"(?:\bở|\bsống tại|\btại|\bsang|\bđến|\bvề|\bvào|\bnơi ở(?: hiện tại)? là)\s*$", re.I
)
_ROLE_NOUNS = (
    r"engineer|developer|manager|scientist|designer|analyst|architect|researcher|consultant|tester"
)
_ROLE_EN = re.compile(
    rf"(?<![\w])((?:[A-Za-z][A-Za-z0-9+#./-]*\s+){{0,3}}(?:{_ROLE_NOUNS}))(?![\w])", re.I
)
_ROLE_VI = re.compile(
    r"(?<![\w])((?:kỹ sư|lập trình viên|giáo viên|giảng viên|bác sĩ|y tá|kế toán|luật sư|nhà thiết kế"
    r"|nhà nghiên cứu|sinh viên|nhân viên)(?:\s+[\w-]+){0,2})",
    re.I,
)
# Từ gợi ý nghề phải đứng ngay trước chức danh ("đang làm X", "vẫn là X", "chuyển sang X").
_ROLE_CUE = re.compile(r"\b(?:làm|là|nghề(?: nghiệp)?|sang|thành)(?:\s+một)?\s*$", re.I)
# Từ tiếng Việt không dấu có thể bị regex chức danh tiếng Anh nuốt vào phần modifier.
_VI_ASCII_WORDS = {"sang", "cho", "con", "ban", "la", "lam", "mot", "va", "o"}
_STRONG_ROLE_CUE = re.compile(r"\b(?:vẫn là|nghề(?: của mình| nghiệp)?(?: hiện tại)?(?: vẫn)? là|thực ra)\b", re.I)
_INTERROGATIVE_VALUES = {"gì", "ai", "đâu", "nào", "bao nhiêu"}


def _is_question(sentence: str) -> bool:
    s = sentence.strip()
    return s.endswith("?") or bool(_QUESTION_TAIL.search(s)) or bool(_QUESTION_HEAD.search(s))


def _clauses(sentence: str) -> list[str]:
    return [c.strip() for c in _CLAUSE_SPLIT.split(sentence) if c and c.strip()]


def _clean_value(value: str) -> str:
    value = re.split(r"[.,;!?]|\s(?:nhưng|và|để|vì|như cũ)\s", value, maxsplit=1)[0]
    value = normalize_text(value).strip(" -:")
    if value.casefold() in _INTERROGATIVE_VALUES:
        return ""
    return value


def _capitalized_run(text: str) -> str:
    words = []
    for raw in re.split(r"\s+", text.strip()):
        word = raw.strip("\"'“”")
        stop = bool(re.search(r"[,.;:!?]$", word))
        word = word.rstrip(",.;:!?")
        if not word or not word[0].isupper() or not re.fullmatch(r"[\w-]+", word):
            break
        words.append(word)
        if stop or len(words) >= 4:
            break
    return " ".join(words)


def _extract_name(sentence: str) -> str:
    match = re.search(
        rf"(?:\btên (?:của )?{_PRONOUN} là|\b{_PRONOUN} tên là|\bgọi {_PRONOUN} là|^{_PRONOUN} là"
        rf"|\bđổi tên (?:thành|sang)|\btên mới (?:của {_PRONOUN} )?là)\s+(.+)",
        sentence,
        re.I,
    )
    return _capitalized_run(match.group(1)) if match else ""


def _extract_location(sentence: str) -> str:
    if _CONDITIONAL.search(sentence):
        return ""
    found = ""
    for clause in _clauses(sentence):
        for name, start in find_known_locations(clause):
            prefix = normalize_text(clause)[:start]
            suffix = normalize_text(clause)[start + len(name):]
            if not _LOCATION_CUE.search(prefix):
                continue
            if _NEGATION.search(prefix) or _NOISE.search(prefix) or _NOISE.search(suffix[:40]):
                continue
            found = name
    return found


def _extract_profession(sentence: str) -> str:
    if _CONDITIONAL.search(sentence):
        return ""
    joke_sentence = bool(re.search(r"\b(?:đùa|giỡn|nói vui)\b", sentence, re.I))
    found = ""
    for clause in _clauses(sentence):
        for pattern in (_ROLE_EN, _ROLE_VI):
            for match in pattern.finditer(clause):
                role_start = match.start(1)
                role = match.group(1)
                while True:
                    head, _, rest = role.partition(" ")
                    if rest and head.casefold() in _VI_ASCII_WORDS:
                        role_start += len(head) + 1
                        role = rest.lstrip()
                    else:
                        break
                prefix = clause[:role_start]
                if not _ROLE_CUE.search(prefix):
                    continue
                if _NEGATION.search(prefix) or _NOISE.search(clause):
                    continue
                if joke_sentence and not _STRONG_ROLE_CUE.search(prefix):
                    continue
                found = normalize_text(role)
    return found


_STYLE_CUE = re.compile(r"\b(?:trả lời|giải thích|style|trình bày|câu trả lời|bullet)\b", re.I)
_STYLE_NEGATION = re.compile(r"\b(?:không cần|đừng|không muốn|bỏ|thôi)\b", re.I)
_STYLE_DESCRIPTORS = (
    (re.compile(r"\b(?:ngắn gọn|gọn|ngắn)\b", re.I), "ngắn gọn"),
    (re.compile(r"\brõ ý\b", re.I), "rõ ý"),
    (re.compile(r"\bcó cấu trúc\b", re.I), "có cấu trúc"),
    (re.compile(r"\bví dụ thực tế\b", re.I), "có ví dụ thực tế"),
    (re.compile(r"\bví dụ thực chiến\b", re.I), "có ví dụ thực chiến"),
    (re.compile(r"\btrade-off\b", re.I), "nhấn trade-off"),
)


def _style_items(clause: str) -> list[str]:
    items: list[str] = []
    numbered = re.search(r"\b(\d+)\s*bullet", clause, re.I)
    if numbered:
        items.append(f"{numbered.group(1)} bullet")
    elif re.search(r"\bbullet\b", clause, re.I):
        items.append("dạng bullet")
    for pattern, label in _STYLE_DESCRIPTORS:
        if pattern.search(clause):
            items.append(label)
    return items


def _extract_style(sentence: str) -> tuple[str, str]:
    """Trả về (thuộc tính style cần thêm, thuộc tính cần bỏ).

    Mệnh đề phủ định ("đừng dùng bullet nữa", "không cần ví dụ thực tế") → mục cần bỏ.
    """

    if not _STYLE_CUE.search(sentence):
        return "", ""
    add: list[str] = []
    remove: list[str] = []
    for clause in _clauses(sentence):
        (remove if _STYLE_NEGATION.search(clause) else add).extend(_style_items(clause))
    add = [item for item in dict.fromkeys(add) if item not in remove]
    return LIST_SEPARATOR.join(add), LIST_SEPARATOR.join(dict.fromkeys(remove))


_INTEREST_CUE = re.compile(
    rf"\b{_PRONOUN}\s+(?:vẫn\s+|rất\s+|cũng\s+|còn\s+)*(?:thích|quan tâm(?: nhiều)?(?: đến| tới| về)?|đam mê|đang học(?: thêm)?(?: về)?|học thêm(?: về)?)\s+(.+)",
    re.I,
)


_INTEREST_NEGATION = re.compile(
    r"\b(?:không|hết|chẳng|thôi)\s+(?:còn\s+)?(?:thích|quan tâm(?: đến| tới| về)?)\s+(.+)", re.I
)


def _interest_items(tail: str) -> list[str]:
    tail = re.split(r"[.!?]", tail, maxsplit=1)[0]
    items = []
    for part in re.split(r",|\svà\s|\shoặc\s", tail):
        part = re.sub(r"\s+(?:nữa|lắm)$", "", normalize_text(part), flags=re.I)
        words = part.split()
        if not words or len(words) > 4:
            continue
        # Mối quan tâm kỹ thuật: có ít nhất một từ Latin viết hoa (Python, AI, RAG, MLOps...).
        if any(re.fullmatch(r"[A-Z][A-Za-z0-9+#.-]*", w) for w in words):
            items.append(part)
    return list(dict.fromkeys(items))


def _extract_interests(sentence: str) -> tuple[str, str]:
    """Trả về (mối quan tâm cần thêm, mối quan tâm cần bỏ — "không còn thích X")."""

    negated = _INTEREST_NEGATION.search(sentence)
    if negated:
        return "", LIST_SEPARATOR.join(_interest_items(negated.group(1)))
    match = _INTEREST_CUE.search(sentence)
    if not match:
        return "", ""
    return LIST_SEPARATOR.join(_interest_items(match.group(1))), ""


def _extract_favorite(sentence: str, noun: str) -> str:
    match = re.search(
        rf"\b{noun}\s+(?:yêu thích|ưa thích|ruột)(?: nhất)?(?: của {_PRONOUN})?\s+(?:vẫn\s+)?là\s+(.+)",
        sentence,
        re.I,
    )
    return _clean_value(match.group(1)) if match else ""


def _extract_pet(sentence: str) -> str:
    match = re.search(
        rf"\b{_PRONOUN}\s+(?:đang\s+)?nuôi\s+(?:một|1|hai|2)?\s*(?:bé|con|chú|em)?\s*(.+)", sentence, re.I
    )
    return _clean_value(match.group(1)) if match else ""


def extract_profile_candidates(message: str) -> list[tuple[str, str, float]]:
    """Trích fact kèm độ tin cậy: list (field, value, confidence).

    - Bỏ câu hỏi; bỏ mệnh đề phủ định/đính chính cũ ("không còn ở X") và nhiễu
      ("chỉ là nơi đi họp", "chỉ là câu đùa").
    - Câu có từ rào đón ("hình như", "có lẽ"...) cho confidence 0.5; còn lại 0.9.
    """

    candidates: list[tuple[str, str, float]] = []
    for sentence in split_sentences(message or ""):
        if _is_question(sentence):
            continue
        confidence = 0.5 if _HEDGE.search(sentence) else 0.9
        style_add, style_remove = _extract_style(sentence)
        interests_add, interests_remove = _extract_interests(sentence)
        extracted = {
            "name": _extract_name(sentence),
            "location": _extract_location(sentence),
            "profession": _extract_profession(sentence),
            "response_style": style_add,
            f"response_style{REMOVE_SUFFIX}": style_remove,
            "interests": interests_add,
            f"interests{REMOVE_SUFFIX}": interests_remove,
            "favorite_drink": _extract_favorite(sentence, r"đồ uống"),
            "favorite_food": _extract_favorite(sentence, r"món(?: ăn)?"),
            "pet": _extract_pet(sentence),
        }
        for key, value in extracted.items():
            if value:
                candidates.append((key, value, confidence))
    return candidates


def extract_profile_updates(message: str) -> dict[str, str]:
    """Chuyển lời người dùng thành fact ổn định (dict field → value).

    Chỉ giữ fact có confidence >= ngưỡng mặc định. Trong cùng một message, fact xuất hiện
    sau thắng (correction), field danh sách được hợp lại.
    """

    return facts_from_candidates(extract_profile_candidates(message), DEFAULT_CONFIDENCE_THRESHOLD)


def facts_from_candidates(candidates: list[tuple[str, str, float]], threshold: float) -> dict[str, str]:
    """Gộp các ứng viên đạt ngưỡng; key `_remove` được giữ lại để áp lên hồ sơ đã lưu."""

    facts: dict[str, str] = {}
    for key, value, confidence in candidates:
        if confidence < threshold:
            continue
        if key.endswith(REMOVE_SUFFIX):
            facts = merge_facts(facts, {key: value})  # bỏ mục đã thêm trước đó trong cùng message
            previous = _split_list(facts.get(key, ""))
            facts[key] = LIST_SEPARATOR.join(dict.fromkeys(previous + _split_list(value)))
        else:
            facts = merge_facts(facts, {key: value})
            removal = facts.get(f"{key}{REMOVE_SUFFIX}")
            if removal:  # mục được thêm lại sau khi bị bỏ trong cùng message → không bỏ nữa
                kept = [r for r in _split_list(removal) if not any(_matches_removal(i, r) for i in _split_list(value))]
                if kept:
                    facts[f"{key}{REMOVE_SUFFIX}"] = LIST_SEPARATOR.join(kept)
                else:
                    facts.pop(f"{key}{REMOVE_SUFFIX}")
    return facts


# ---------------------------------------------------------------------------
# Compact memory
# ---------------------------------------------------------------------------

NOTE_CHARS = 80


def _note_for(message: dict[str, str]) -> str:
    sentences = split_sentences(message.get("content", ""))
    first = sentences[0] if sentences else ""
    if len(first) > NOTE_CHARS:
        first = first[:NOTE_CHARS].rsplit(" ", 1)[0] + "…"
    return f"{message.get('role', 'user')}: {first}" if first else ""


MAX_TOPICS = 12
# Cụm tên riêng Latin: ≥ 2 từ viết hoa/số liên tiếp ("Artemis III", "British Columbia", "El Nino")
# hoặc một từ có ≥ 2 chữ hoa/chữ số ("NASA", "WMO", "X-59", "MLOps").
_TOPIC = re.compile(r"(?<![\w])[A-Z][A-Za-z0-9.-]*(?:\s+[A-Z0-9][A-Za-z0-9.-]*)*(?![\w])")


def extract_topics(text: str) -> list[str]:
    topics = []
    for match in _TOPIC.finditer(normalize_text(text)):
        phrase = match.group(0).rstrip(".-")
        if " " in phrase or sum(ch.isupper() or ch.isdigit() for ch in phrase) >= 2:
            topics.append(phrase)
    return list(dict.fromkeys(topics))


def _merge_topics(counts: dict[str, int], topics: list[str]) -> dict[str, int]:
    merged = dict(counts)
    for topic in topics:
        merged[topic] = merged.pop(topic, 0) + 1  # pop để chủ đề nhắc lại được coi là mới nhất
    if len(merged) > MAX_TOPICS:
        # Giữ các chủ đề nhắc nhiều nhất; hoà thì ưu tiên chủ đề mới hơn.
        order = list(merged)
        keep = sorted(order, key=lambda t: (merged[t], order.index(t)), reverse=True)[:MAX_TOPICS]
        merged = {t: merged[t] for t in order if t in keep}
    return merged


def _render_summary(facts: dict[str, str], notes: list[str], topics: dict[str, int] | None = None) -> str:
    lines = []
    if facts:
        lines.append("Facts: " + " | ".join(f"{PROFILE_FIELDS.get(k, k)}={v}" for k, v in facts.items()))
    if topics:
        lines.append("Topics: " + ", ".join(topics))
    if notes:
        lines.append("Earlier turns:")
        lines.extend(f"- {note}" for note in notes)
    return "\n".join(lines)


def _summary_parts(
    messages: list[dict[str, str]], max_items: int
) -> tuple[dict[str, str], list[str], dict[str, int]]:
    facts: dict[str, str] = {}
    notes: list[str] = []
    topics: dict[str, int] = {}
    for message in messages:
        if message.get("role") == "user":
            content = message.get("content", "")
            facts = merge_facts(facts, extract_profile_updates(content))
            topics = _merge_topics(topics, extract_topics(content))
        note = _note_for(message)
        if note:
            notes.append(note)
    return facts, notes[-max_items:] if max_items > 0 else [], topics


def summarize_messages(messages: list[dict[str, str]], max_items: int = 6) -> str:
    """Tóm tắt heuristic: fact ổn định trích từ lời user + các chủ đề (tên riêng) đã nhắc +
    câu đầu (cắt ngắn) của tối đa `max_items` message gần nhất trong phần bị nén."""

    facts, notes, topics = _summary_parts(messages, max_items)
    return _render_summary(facts, notes, topics)


@dataclass
class CompactMemoryManager:
    """Compact memory cho thread dài.

    - Giữ nguyên `keep_messages` message gần nhất.
    - Khi tổng token (summary + messages) vượt `threshold_tokens` và còn message cũ hơn phần
      recent, chuyển phần cũ vào summary; summary kế thừa fact/ghi chú của summary trước.
    - Đếm số lần compact theo từng thread.
    """

    threshold_tokens: int
    keep_messages: int
    state: dict[str, dict[str, object]] = field(default_factory=dict)
    summary_max_items: int = 6

    def _thread(self, thread_id: str) -> dict[str, object]:
        if thread_id not in self.state:
            self.state[thread_id] = {
                "messages": [],
                "summary": "",
                "compactions": 0,
                "summary_facts": {},
                "summary_notes": [],
                "summary_topics": {},
            }
        return self.state[thread_id]

    def context_tokens(self, thread_id: str) -> int:
        ctx = self.context(thread_id)
        return estimate_tokens(ctx["summary"]) + sum(estimate_tokens(m["content"]) for m in ctx["messages"])

    def append(self, thread_id: str, role: str, content: str) -> None:
        thread = self._thread(thread_id)
        thread["messages"].append({"role": role, "content": content})
        keep = max(0, int(self.keep_messages))
        messages = thread["messages"]
        if len(messages) > keep and self.context_tokens(thread_id) > self.threshold_tokens:
            cut = len(messages) - keep
            old, recent = messages[:cut], messages[cut:]
            facts, notes, _ = _summary_parts(old, self.summary_max_items)
            topics = [t for m in old if m.get("role") == "user" for t in extract_topics(m.get("content", ""))]
            thread["summary_facts"] = merge_facts(thread["summary_facts"], facts)
            thread["summary_topics"] = _merge_topics(thread["summary_topics"], topics)
            thread["summary_notes"] = (thread["summary_notes"] + notes)[-self.summary_max_items:]
            thread["summary"] = _render_summary(
                thread["summary_facts"], thread["summary_notes"], thread["summary_topics"]
            )
            thread["messages"] = recent
            thread["compactions"] += 1

    def context(self, thread_id: str) -> dict[str, object]:
        thread = self.state.get(thread_id)
        if thread is None:
            return {"messages": [], "summary": "", "compactions": 0}
        return {
            "messages": [dict(m) for m in thread["messages"]],
            "summary": thread["summary"],
            "compactions": thread["compactions"],
        }

    def compaction_count(self, thread_id: str) -> int:
        thread = self.state.get(thread_id)
        return int(thread["compactions"]) if thread else 0


# ---------------------------------------------------------------------------
# Sinh câu trả lời offline xác định (dùng chung cho Baseline và Advanced)
# ---------------------------------------------------------------------------

_FIELD_QUERIES = (
    ("name", re.compile(r"\btên\b|\blà ai\b", re.I)),
    ("profession", re.compile(r"\bnghề\b|\blàm gì\b|\bcông việc\b", re.I)),
    ("location", re.compile(r"\bở đâu\b|\bnơi ở\b|\bnơi\b.{0,15}\bsống\b|\bđang ở\b|\bđang sống\b|\bsống ở\b|\bcòn ở\b|\bsống đâu\b", re.I)),
    ("response_style", re.compile(r"\bstyle\b|\bkiểu trả lời\b|\bcách trả lời\b|\btrả lời như thế nào\b", re.I)),
    ("interests", re.compile(r"\bquan tâm\b|\bsở thích\b|\bthích gì\b", re.I)),
    ("favorite_drink", re.compile(r"\bđồ uống\b|\buống gì\b", re.I)),
    ("favorite_food", re.compile(r"\bmón ăn\b|\băn gì\b|\bmón\b", re.I)),
    ("pet", re.compile(r"\bnuôi\b|\bthú cưng\b", re.I)),
)
_ABOUT_ME = re.compile(r"\blà ai\b|\btóm tắt\b|\bmô tả\b.*\bmình\b", re.I)
_RECALL_REQUEST = re.compile(r"\b(?:nhắc lại|tóm tắt|mô tả|cho mình biết|kể lại)\b", re.I)


def is_recall_request(message: str) -> bool:
    """Câu hỏi (có `?` hoặc từ nghi vấn cuối câu) hoặc yêu cầu nhắc lại/tóm tắt."""

    sentences = split_sentences(message or "")
    return any(_is_question(s) for s in sentences) or bool(_RECALL_REQUEST.search(message or ""))


def requested_fields(message: str) -> list[str]:
    fields = [key for key, pattern in _FIELD_QUERIES if pattern.search(message or "")]
    if _ABOUT_ME.search(message or ""):
        for key in ("name", "profession", "location", "interests"):
            if key not in fields:
                fields.append(key)
    order = [key for key, _ in _FIELD_QUERIES]
    return sorted(fields, key=order.index)


def compose_offline_response(message: str, facts: dict[str, str], updates: dict[str, str]) -> str:
    """Trả lời xác định từ một tập fact (không đọc đáp án benchmark).

    - Câu hỏi/yêu cầu nhắc lại → liệt kê đúng các field được hỏi, chỉ giá trị hiện hành.
    - Câu khẳng định → xác nhận những fact vừa trích được.
    Nếu style đã lưu có "bullet" thì trình bày dạng bullet.
    """

    if is_recall_request(message):
        fields = requested_fields(message)
        if not fields:
            return "Mình chưa rõ bạn muốn hỏi thông tin nào, bạn nói cụ thể hơn giúp mình nhé."
        parts = []
        for key in fields:
            label = PROFILE_FIELDS[key]
            value = facts.get(key)
            parts.append(f"{label}: {value}" if value else f"{label}: chưa có thông tin")
        if "bullet" in facts.get("response_style", ""):
            return "\n".join(f"- {part}" for part in parts)
        return "; ".join(parts) + "."
    if updates:
        noted = []
        for key, value in updates.items():
            if key.endswith(REMOVE_SUFFIX):
                label = PROFILE_FIELDS.get(key[: -len(REMOVE_SUFFIX)], key)
                noted.append(f"bỏ khỏi {label}: {value}")
            else:
                noted.append(f"{PROFILE_FIELDS.get(key, key)}: {value}")
        return f"Đã ghi nhận: {'; '.join(noted)}."
    return "Đã ghi nhận."
