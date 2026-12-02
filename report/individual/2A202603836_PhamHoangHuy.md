# Báo cáo cá nhân — Day18 Track3: Memory Systems for AI Agent

## Thông tin và cách tái hiện

- Họ và tên: Phạm Hoàng Huy
- MSSV: 2A202603836
- Link repo: https://github.com/justcoffeee/K5-L3B-Track3-Day18-PhamHoangHuy-2A202603836-MemorySystems4Agent
- Commit code đã chạy: commit nộp bài trên nhánh `main`, ngay sau commit đề `fab9df1` (các log trong `lab/results/` sinh ra từ đúng mã nguồn của commit này).
- Môi trường: Windows 11, Python 3.14.8, venv chỉ cài bộ offline (`pytest 8.4.2`, `python-dotenv 1.0.1`, `tabulate 0.9.0`), không API key, không mạng khi chạy.

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r lab/config/requirements.txt
python lab/tools/check_frozen.py
python lab/tools/test_lab.py -q
python lab/src/benchmark.py
```

## Thiết kế CP1–CP3

**Ba lớp memory tách biệt** (`lab/src/memory_store.py`, `lab/src/agent_advanced.py`):

| Lớp | Nơi lưu | Vòng đời | Vai trò |
|---|---|---|---|
| Short-term | `CompactMemoryManager.state[...]["messages"]` | RAM, theo (user, thread) | giữ `keep_messages` message gần nhất nguyên văn |
| Compact | `summary` + `facts`/`notes` nội bộ của thread | RAM, theo thread | nén phần lịch sử cũ khi vượt ngưỡng |
| Persistent | `state/profiles/<user_id>/User.md` | đĩa, qua mọi instance/thread | fact ổn định của user |

- **Estimator** `estimate_tokens`: `ceil(len(text.strip())/4)`, chuỗi rỗng/khoảng trắng = 0. Dùng chung cho Baseline, Advanced, compact và benchmark để hai agent đo cùng thước.
- **Hồ sơ `User.md`** (`UserProfileStore`): CRUD theo hợp đồng (`read_text` trả `""` khi chưa có file, `write_text` ghi bytes UTF‑8 để `file_size` khớp nội dung trên Windows, `edit_text` thay đúng 1 lần và trả `False` khi không thấy). Mỗi fact là một dòng `- **Nhãn** (`key`): value`; `upsert_fact` dùng `edit_text` thay đúng dòng của key nên không phá nội dung khác (kể cả hồ sơ viết tay không theo format). `apply_updates` xử lý field đơn trị (tên, nơi ở, nghề, đồ uống, món ăn, thú cưng) bằng **ghi đè** — đây là cơ chế correction; field preference (`response_style`, `interests`) được **cộng dồn**, giá trị nhắc lại chuyển về cuối và giới hạn 10 mục để file không phình vô hạn.
- **Bảo vệ đường dẫn** (`path_for`): user ID phải khớp `^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$`, không có `/`, `\`, `..`, `:`; ID khác ném `ValueError`, sau đó còn kiểm tra `resolve().is_relative_to(root)`. Hai ID hợp lệ khác nhau luôn ra hai thư mục khác nhau.
- **Trích fact** (`extract_profile_updates`): tách câu bằng `split_sentences`, bỏ câu hỏi (`?` hoặc từ hỏi cuối câu như *gì/đâu/không/phải không*) và câu yêu cầu nhắc lại (*"Nhắc lại giúp mình…"*). Với nơi ở/nghề, câu được tách thành mệnh đề theo `, ; :` và *chứ / nhưng / dù / thay vì*; mệnh đề có dấu hiệu phủ định, quá khứ hoặc nhiễu (*không còn, không sống, lúc đầu, trước đó, chỉ là, họp, công tác, bay ra, đùa, đừng*) bị bỏ; trong các mệnh đề còn lại, giá trị **khẳng định cuối cùng** thắng. Ví dụ *"Mình không còn ở Đà Nẵng, giờ mình chuyển sang sống ở Huế"* → `Huế`; *"Hà Nội chỉ là nơi đi họp"* → không có fact; *"Product manager chỉ là câu đùa, nghề của mình vẫn là backend engineer"* → `backend engineer`. Nơi ở cần động từ cư trú ngay trước địa danh (*ở / sống / tại / sang / là*) để câu như *"đọc về Hà Nội"* không thành fact. Nghề nghiệp nhận chức danh tiếng Anh (`… engineer/developer/manager/…`) hoặc tiếng Việt (*kỹ sư, giáo viên…*) ngay sau *làm / là / nghề / chuyển sang*. Style trả lời được chuẩn hóa thành nhãn (*ngắn gọn, 3 bullet, có ví dụ thực chiến, nhấn trade-off…*) chỉ khi câu vừa nói về cách trả lời vừa có động từ mong muốn.
- **Compact** (`CompactMemoryManager.append`): sau khi append, nếu `summary + messages` > `threshold_tokens` **và** còn message cũ hơn phần recent, phần cũ được đưa qua `_digest`: fact của message user được gộp vào `facts` (mới đè cũ, kế thừa summary trước), mỗi message user để lại một ghi chú 10 từ, giữ tối đa 6 ghi chú. Câu trả lời của agent không đưa vào summary vì suy ra lại được từ fact. Counter chỉ tăng khi thật sự có message bị nén; mỗi thread có state riêng.
- **Baseline** (`agent_baseline.py`): `SessionState` theo khóa (user, thread); fact chỉ suy ra từ lịch sử của thread đó nên thread mới bắt đầu trắng. Prompt mỗi lượt = toàn bộ lịch sử thread (đã gồm message hiện tại một lần). Không ghi file.
- **Advanced** (`agent_advanced.py`), thứ tự trong `_reply_offline`: trích fact → `apply_updates` vào `User.md` → append user → đo prompt (`User.md` + summary + recent) → sinh response từ `profile_store.facts()` đọc lại từ đĩa → append assistant → cộng counter. Compact memory dùng khóa `user + thread` để hai user trùng tên thread không thấy lịch sử của nhau; counter công khai vẫn theo `thread_id` như interface.
- **Response offline** (`compose_offline_reply`, dùng chung hai agent): nếu message là câu hỏi/yêu cầu nhắc lại, xác định field được hỏi bằng từ khóa (*tên, ở đâu/nơi ở, nghề, style, quan tâm, đồ uống, món ăn, nuôi*) và trả `Nhãn: giá trị` từ fact; thiếu thì ghi *chưa có thông tin*. Ngược lại trả xác nhận ngắn. Agent không bao giờ nhận `expected_contains`.

## Hai bảng benchmark CP4

Kết quả từ `python lab/src/benchmark.py` (log đầy đủ: [`lab/results/benchmark.txt`](../../lab/results/benchmark.txt)), config mặc định `compact_threshold_tokens=600`, `compact_keep_messages=4`.

**Standard** (10 conversations / 101 turns / 14 recall questions)

| Agent | Agent tokens only | Prompt tokens processed | Cross-session recall | Response quality | Memory growth (bytes) | Compactions |
|---|---:|---:|---:|---:|---:|---:|
| Baseline | 2641 | 11561 | 0.000 | 1.00 | 0 | 0 |
| Advanced | 2649 | 25226 | 1.000 | 4.93 | 643 | 0 |

**Long-Context Stress** (1 conversation / 16 turns / 3 recall questions)

| Agent | Agent tokens only | Prompt tokens processed | Cross-session recall | Response quality | Memory growth (bytes) | Compactions |
|---|---:|---:|---:|---:|---:|---:|
| Baseline | 2689 | 21818 | 0.000 | 1.00 | 0 | 0 |
| Advanced | 2713 | 9193 | 1.000 | 5.00 | 417 | 10 |

**Cách đo:**

- *Cross-session recall*: chuẩn hóa NFC + `casefold()` cho cả response và chuỗi kỳ vọng; đủ mọi chuỗi = 1, một phần = 0.5, không có hoặc expected rỗng = 0; lấy trung bình trên các câu recall.
- *Response quality* (heuristic 0–5, **không** phải đánh giá ngữ nghĩa của model thật): `3 × recall + 1 (nếu 1..60 token) + 1 (nếu không thừa nhận thiếu thông tin như "chưa có thông tin", "không biết")`, response rỗng = 0. Baseline được 1.0 vì trả lời ngắn nhưng toàn "chưa có thông tin". Advanced Standard 4.93 vì một câu recall tổng hợp (conv-10, 5 field + style dài) vượt 60 token.
- *Agent tokens only*: tổng `estimate_tokens(user) + estimate_tokens(assistant)` của mọi lượt, gồm cả lượt recall.
- *Prompt tokens processed*: tổng context từng lượt. Baseline = toàn bộ lịch sử thread. Advanced = `User.md` + summary + recent. Message hiện tại được tính đúng một lần, không có system prompt trong offline.
- *Memory growth*: tổng `file_size` của mọi user trong suite sau trừ trước. *Compactions*: tổng trên mọi thread training + recall.
- *Giao thức*: mỗi agent của mỗi suite chạy trong `tempfile.TemporaryDirectory` riêng (`dataclasses.replace(config, state_dir=...)`), agent mới, `force_offline=True`. Các turn của một conversation vào thread `…:train`; ngay sau đó mỗi câu recall dùng thread mới `…:recall:<i>`. Hồ sơ được giữ giữa các conversation trong cùng suite.
- *Lặp lại*: chạy benchmark hai lần liên tiếp, `diff` hai output không có khác biệt (state tạm tự dọn, không dùng `state/` của máy).

## Phân tích và test CP5

- **Recall qua instance mới**: Advanced đọc fact từ `User.md` trên đĩa ở mỗi lượt (`_offline_response` gọi `profile_store.facts()`), không giữ bản sao trên RAM. Vì vậy agent mới tạo từ cùng `state_dir` trả lời được ở thread mới. Baseline có recall 0 vì mọi câu recall đều ở thread mới. Đây đúng là phép đối chứng mong muốn, không phải lỗi.
- **Correction**: hồ sơ chỉ giữ giá trị hiện tại của field đơn trị nên câu trả lời không liệt kê cả cũ lẫn mới. Hồ sơ cuối của suite Standard có `Nơi ở hiện tại: Huế` và `Nghề nghiệp hiện tại: MLOps engineer`, không còn Đà Nẵng hay backend engineer. Suite Stress có `Đà Nẵng` và `MLOps engineer`, bỏ qua nhiễu Hà Nội / product manager.
- **Vì sao Advanced tốn prompt hơn ở hội thoại ngắn (Standard: 25 226 so với 11 561)**: mỗi thread Standard chỉ khoảng 10 lượt ngắn (khoảng 300 token), chưa bao giờ chạm ngưỡng 600 nên compact không kích hoạt (0 lần). Advanced vẫn phải nạp `User.md` (khoảng 160 token khi đầy) vào **mọi** lượt, kể cả lượt chỉ xác nhận. Ở hội thoại ngắn, chi phí cố định của persistent memory lớn hơn phần lịch sử tiết kiệm được. Bù lại, recall tăng từ 0 lên 1.
- **Thread dài (Stress)**: mỗi turn khoảng 150–200 token, Baseline cộng dồn lịch sử nên prompt tăng gần bậc hai (21 818). Advanced compact 10 lần và giữ prompt quanh `User.md + summary + 4 recent`, chỉ còn 9 193 (giảm khoảng 58%) mà recall vẫn 1.0. *Agent tokens only* gần như bằng nhau (2 689 so với 2 713) vì compact không đổi nội dung hội thoại, chỉ đổi lượng context xử lý lại. Đây là khác biệt giữa token hội thoại và token prompt.
- **Memory growth**: 643 byte (Standard) và 417 byte (Stress) là chi phí lưu trữ thật và cũng được trả lại ở mọi lượt dưới dạng prompt. Field preference có giới hạn 10 mục để không phình mãi.
- **Rủi ro và giới hạn**: (1) trích fact bằng regex có thể sai với cách nói lạ. Một fact sai ghi vào `User.md` sẽ lặp lại ở mọi phiên sau, nguy hiểm hơn lỗi trong summary. (2) Summary dạng heuristic chỉ giữ fact có schema và 10 từ đầu của 6 message user gần nhất, nên mất các chi tiết như số liệu tin tức trong Stress. (3) Recall so khớp chuỗi không bắt được câu đúng ý nhưng khác chữ, và một câu liệt kê cả giá trị cũ vẫn có thể đạt điểm. Vì vậy test correction kiểm tra cả chuỗi **không** được xuất hiện. (4) Token là ước lượng `chars/4`, không phải hóa đơn API. Tiếng Việt có dấu thường tốn token thật nhiều hơn.

**Test cá nhân** ([`lab/tests/student/test_agents.py`](../../lab/tests/student/test_agents.py), log [`lab/results/pytest-student.txt`](../../lab/results/pytest-student.txt), 14 passed). Dữ liệu dùng tên và địa danh ngoài dataset (Quốc Bảo, Cần Thơ, Vũng Tàu, Bangkok, Thu Hà):

1. `test_user_markdown_read_write_edit`: đọc user chưa có file, ghi/đọc lại, `edit_text` chỉ thay lần đầu, trả `False` khi không thấy, `file_size` khớp bytes, `upsert_fact` thay giá trị cũ mà không đụng user khác, ID không an toàn ném `ValueError`.
2. `test_compact_trigger`: chưa vượt ngưỡng thì không compact. Sau nhiều message dài: compact ≥ 2 lần, 2 message recent giữ nguyên văn đúng thứ tự, summary vẫn có *Quốc Bảo / Cần Thơ* từ message đầu và ngắn hơn phần bị thay, thread khác trống.
3. `test_cross_session_recall`: Baseline nhớ trong thread cũ, quên ở thread mới. Advanced khởi động lại vẫn nhớ tên, nơi ở và nghề. Sau correction Cần Thơ → Vũng Tàu, nhiễu Bangkok (công tác) và một câu hỏi chứa địa danh cũ, câu trả lời chỉ có Vũng Tàu.
4. `test_compact_reduces_prompt_load_on_long_thread`: 31 lượt dài cho prompt Advanced < ½ Baseline, token hội thoại lệch < 10%, và vẫn nhớ tên trong cùng thread sau compact.
5. Ca bổ sung: trích fact ngoài dataset (kỹ sư phần mềm, frontend developer → data scientist, mèo tên Mướp, bún bò), câu hỏi và nhiễu không thành fact, benchmark chạy hai lần cho kết quả bằng nhau.

Log autograder: [`lab/results/pytest-core.txt`](../../lab/results/pytest-core.txt) (27 passed). Toàn bộ `python lab/tools/test_lab.py -q`: 61 passed. `check_frozen.py`: 39/39 file khóa khớp.

**Lỗi đã tìm và sửa**: lần chạy benchmark đầu cho Standard recall 0.893. Hai câu conv-06 trả `backend engineer` thay vì `MLOps engineer`. Khi debug `_role_spans` với câu *"giờ chuyển sang MLOps engineer"*, chức danh trích ra là `sang MLOps engineer` vì *"sang"* là từ tiếng Việt không dấu, toàn ký tự ASCII nên bị coi như một phần chức danh tiếng Anh. Từ đó `_JOB_MARKER` không còn thấy *"chuyển sang"* đứng ngay trước. Cách sửa: thêm danh sách từ tiếng Việt không dấu hay gặp (`_PLAIN_VI_WORDS`: *sang, la, lam, nghe, tin…*) và chặn chúng khi mở rộng chức danh. Cùng nguyên nhân đó cũng sinh ra interest sai như *"nghe lo-fi"* và *"tin này"*. Kiểm lại: recall Standard lên 1.000, và test ngoài dataset `frontend developer → data scientist` pass.

## Bonus và tự đánh giá

Không thực hiện bonus (B1 confidence threshold, B2 memory decay, B3 live mode). Live path trong hai agent ném `NotImplementedError`, core chạy hoàn toàn offline.

| Mã | Tiêu chí | Tự chấm |
|---|---|---:|
| C1 | Estimator dùng chung | 5/5 |
| C2 | CRUD hồ sơ, đường dẫn | 10/10 |
| C3 | Compact có tác dụng | 15/15 |
| C4 | Baseline và counter | 10/10 |
| C5 | Persistent recall | 15/15 |
| C6 | Correction, nhiễu, tách user | 9/10 (extraction bằng luật nên vẫn có cách diễn đạt chưa bắt được) |
| C7 | Định nghĩa chỉ số | 10/10 |
| C8 | Giao thức benchmark | 10/10 |
| C9 | Test cá nhân | 5/5 |
| C10 | Báo cáo và bằng chứng | 9/10 |
| | **Bắt buộc** | **98/100** |
| | **Bonus** | **0/10** |

Phần còn thiếu: extraction phụ thuộc từ khóa tiếng Việt, summary heuristic không giữ chi tiết định lượng, chưa đo với LLM thật.

## AI, tài liệu tham khảo và khó khăn

- **Công cụ AI**: Claude Code (model Claude Opus 5.5). AI đọc đề, đề xuất thiết kế, sinh phần lớn code trong `memory_store.py`, hai agent, `benchmark.py`, test cá nhân và bản nháp báo cáo này. Tôi chạy toàn bộ test, benchmark hai lần, đọc hồ sơ `User.md` sinh ra và từng câu trả lời recall để đối chiếu. Mọi số liệu trong báo cáo lấy từ log chạy thật trong `lab/results/`.
- **Tài liệu**: `docs/contracts.md`, `docs/CHECKPOINTS.md`, `docs/student_guide.md`, `docs/RUBRIC.md`, helper `lab/src/vi_text.py`. Không dùng dịch vụ hay thư viện ngoài.
- **Khó khăn / quyết định tự giải thích**: (1) phân biệt fact hiện tại với correction/nhiễu, giải quyết bằng tách mệnh đề và chọn khẳng định cuối cùng. (2) Field preference nên cộng dồn thay vì ghi đè, vì người dùng nói style qua nhiều câu (*ngắn gọn*, rồi *bullet*, rồi *trade-off*). Ghi đè sẽ làm mất *ngắn gọn*. (3) Ngưỡng compact là điều kiện kích hoạt chứ không phải trần: với message rất dài, thread compact ở hầu hết các lượt (Stress 10 lần / 19 thread). Chấp nhận điều này vì recent vẫn giữ nguyên văn.
