# Báo cáo cá nhân — Day18 Track3: Memory Systems for AI Agent

## Thông tin và cách tái hiện

- Họ và tên: Phạm Công Dũng
- MSSV: 2A202603428
- Link repo và commit code đã chạy: https://github.com/dungpham108/K5-L3A-Track3-Day18-PhamCongDung-2A202603428-MemorySystems4Agent — commit `8140381635909abf0fbfc126447757a8af01ea17` (code, test và các file log trong `lab/results/` cùng nằm ở commit này; báo cáo được cập nhật ở commit sau, không sửa code). Bản nộp đầu là commit `9099602`; commit `4329a56` sửa các lỗi tìm thấy khi rà soát lại và thêm bonus B2 (xem mục "Lỗi đã tìm và sửa"); commit `8140381` thêm bonus B3 (live mode). Phần live không làm đổi kết quả offline: `lab/results/benchmark.txt` giống từng byte trước và sau khi thêm.
- Môi trường: Windows 11 Home (10.0.26200), Python 3.13.3, venv mới chỉ cài `lab/config/requirements.txt` (pytest 8.4.2, python-dotenv 1.0.1, tabulate 0.9.0). Phần bắt buộc không dùng API key. Riêng bonus B3 dùng một venv **khác**, cài `lab/config/requirements-live.txt` (langchain 1.5.2, langchain-google-genai 4.5.4, google-genai 3.6.1).
- Lệnh đã chạy từ root (Git Bash, có `set -o pipefail`, mã thoát đều bằng 0):

```bash
python -m venv .venv && source .venv/Scripts/activate
python -m pip install -r lab/config/requirements.txt
python lab/tools/check_frozen.py                      # FROZEN OK: 39/39
python lab/tools/test_lab.py lab/tests/autograder -q  # 27 passed  → lab/results/pytest-core.txt
python lab/tools/test_lab.py lab/tests/student -q     # 16 passed  → lab/results/pytest-student.txt
python lab/src/benchmark.py                           # → lab/results/benchmark.txt
python lab/tools/test_lab.py -q                       # 63 passed (27 autograder + 16 cá nhân + 20 hạ tầng)
```

## Thiết kế CP1–CP3

**Ba lớp memory tách biệt.**

1. *Short-term / within-session*: Baseline giữ toàn bộ message trong `SessionState` theo khóa `(user_id, thread_id)`; Advanced giữ message gần nhất trong `CompactMemoryManager` với khóa nội bộ `user_id + "\x1f" + thread_id`. Vì khóa gồm cả user nên hai user dùng trùng tên thread không thấy lịch sử của nhau. Các counter công khai vẫn tra theo `thread_id` đúng interface. Riêng Baseline, `token_usage`/`prompt_token_usage` cộng mọi session có cùng `thread_id`.
2. *Persistent `User.md`*: `UserProfileStore` (`lab/src/memory_store.py`) ánh xạ mỗi user tới `<state_dir>/profiles/<thư mục user>/User.md`. Hồ sơ là markdown, mỗi fact một dòng `- Nhãn [key]: value`, ví dụ (lấy từ một lần chạy thật trên conversation đầu của Stress):

   ```text
   # User Profile
   - Tên [name]: DũngCT Stress
   - Nơi ở hiện tại [location]: Đà Nẵng
   - Nghề nghiệp hiện tại [profession]: MLOps engineer
   - Style trả lời mong muốn [response_style]: 3 bullet; ngắn gọn; nhấn trade-off; có ví dụ thực chiến; có cấu trúc
   - Mối quan tâm kỹ thuật [interests]: Python; AI ứng dụng; MLOps
   ```

   `upsert_facts()` đọc các dòng fact, gộp bằng `merge_facts()` rồi ghi field đã tồn tại bằng `edit_text()`, tức thay đúng dòng cũ một lần. Field mới được thêm cuối file. Dòng không theo định dạng fact, như ghi chú tay, được giữ nguyên. Hồ sơ chỉ được ghi khi giá trị thực sự đổi, nên memory không phình khi user nhắc lại fact cũ.
3. *Compact memory*: `CompactMemoryManager.append()` thêm message, rồi đo `estimate(summary) + Σ estimate(message)`. Nếu tổng vượt `threshold_tokens` và số message lớn hơn `keep_messages`, phần cũ được nén vào summary, giữ nguyên `keep_messages` message cuối đúng nội dung và thứ tự, và `compactions` tăng 1. Summary gồm ba phần, đều kế thừa từ lần nén trước: `Facts:` là fact trích từ lời user (gộp bằng `merge_facts`, nên fact từ lần nén đầu không mất); `Topics:` là tối đa 12 cụm tên riêng Latin đã nhắc (ví dụ "Artemis III", "X-59", "WMO", "British Columbia"), ưu tiên cụm nhắc nhiều và mới; `Earlier turns:` là câu đầu, cắt còn 80 ký tự, của tối đa 6 message cũ gần nhất. `threshold_tokens` chỉ là điều kiện kích hoạt; nếu một message đơn lẻ dài hơn ngưỡng thì vẫn được giữ trong phần recent.

**Estimator** (`estimate_tokens`): `ceil(len(normalize_text(text)) / 4)`. Chuỗi rỗng hoặc chỉ có khoảng trắng trả 0; chuỗi có nội dung trả số nguyên ≥ 1. Cả hai agent và benchmark dùng chung hàm này.

**Trích fact** (`extract_profile_candidates`/`extract_profile_updates`). Message được tách câu bằng `split_sentences`. Các câu sau bị bỏ:

- câu hỏi: kết thúc bằng `?`, có đuôi nghi vấn như "là gì", "không", "ở đâu", hoặc bắt đầu bằng "bạn có biết";
- câu điều kiện "Nếu…": bỏ đối với location và profession.

Mỗi câu lại được tách mệnh đề tại `, ; :`, "chứ", "nhưng", "mà" và "dù". Quy tắc theo từng field:

- **location**: chỉ nhận địa danh trong `find_known_locations` khi đứng *ngay sau* một từ gợi ý nơi ở ("ở", "sống tại", "tại", "sang", "đến", "về", "vào", "nơi ở hiện tại là"). Địa danh bị loại nếu phần trước nó trong mệnh đề có phủ định hoặc mốc quá khứ ("không còn", "chưa", "đừng", "lúc đầu", "trước đó", "cũ"…). Nó cũng bị loại nếu mệnh đề có tín hiệu nhiễu: "chỉ là", "đi họp", "bay ra", "công tác", "du lịch", "thăm", "đùa", "ví dụ"…
- **profession**: nhận chức danh tiếng Anh (`… engineer/developer/manager/scientist…`) hoặc tiếng Việt ("kỹ sư", "giáo viên"…) khi đứng ngay sau "làm/là/nghề/sang/thành". Chức danh bị loại nếu mệnh đề có phủ định hoặc nhiễu. Nếu cả câu có "đùa", chỉ nhận chức danh đi sau cụm khẳng định mạnh như "vẫn là" hoặc "nghề của mình vẫn là". Nhờ vậy "chuyển sang product manager… chỉ là câu đùa" không ghi đè nghề thật.
- **name** dùng "tên là / tên mình là / gọi mình là / đổi tên thành / tên mới là" cộng chuỗi từ viết hoa. **favorite_drink/food** dùng "đồ uống / món ăn yêu thích … là X". **pet** dùng "mình nuôi …".
- **response_style** và **interests** là field danh sách, được hợp (union) thay vì ghi đè. Style là các thuộc tính chuẩn hóa ("ngắn gọn", "3 bullet", "có ví dụ thực chiến", "nhấn trade-off"…) lấy từ câu có "trả lời / giải thích / style / trình bày / bullet". Interests chỉ giữ mục có từ Latin viết hoa, như Python, AI ứng dụng, RAG hay MLOps, để "cà phê sữa đá" không lọt vào mối quan tâm kỹ thuật. Mệnh đề phủ định ("đừng dùng bullet nữa", "không còn thích Rust") sinh key `response_style_remove` / `interests_remove`; `merge_facts` xoá các mục đó, và `upsert_facts` xoá hẳn dòng nếu danh sách rỗng.
- Với field đơn, fact sau ghi đè fact trước. Đó là cơ chế correction.

**Advanced** (`agent_advanced.py::_reply_offline`) chạy theo đúng thứ tự: trích fact (lọc theo `config.confidence_threshold`) → `upsert_facts` vào `User.md` → append user vào compact memory → đo prompt → sinh response → append assistant → cộng counter. Prompt được đo bằng `estimate(SYSTEM_PROMPT) + estimate(User.md) + estimate(summary) + Σ estimate(recent)`; message hiện tại đã nằm trong recent nên chỉ được tính một lần. Response offline (`compose_offline_response`) xác định các field được hỏi bằng từ khóa trong câu hỏi, rồi chỉ in *giá trị hiện hành* đọc từ `User.md`, không in giá trị cũ. Nếu style đã lưu có "bullet", câu trả lời trình bày dạng bullet. Agent không đọc `expected_contains`.

**Baseline** (`agent_baseline.py`) dùng cùng hàm trích fact và cùng hàm trả lời, nhưng fact chỉ được dựng lại từ các message user *trong chính thread đó*. Baseline không ghi file. Prompt của nó là `system + toàn bộ lịch sử thread`, nên nó nhớ trong thread cũ nhưng quên ở thread mới.

**Bảo vệ đường dẫn** (`UserProfileStore.path_for`). ID an toàn (`[a-z0-9_-]{1,64}`, không phải tên dành riêng của Windows như `con` hay `nul`) được dùng trực tiếp làm tên thư mục. ID khác, ví dụ `../../outside`, `C:/x`, chữ hoa hay có dấu, được slug hóa và gắn 16 ký tự hex SHA-256 của ID gốc, với tiền tố `@`. Ký tự `@` không thuộc tập an toàn, nên ID dạng này không trùng ID hợp lệ khác. Sau đó hàm `resolve()` đường dẫn và kiểm tra `is_relative_to(root)` như một lớp phòng thủ thứ hai. Chữ hoa cũng đi qua nhánh hash để tránh "Alice" và "alice" chung file trên hệ thống file không phân biệt hoa thường.

## Hai bảng benchmark CP4

Số liệu dưới đây được chép nguyên từ [`lab/results/benchmark.txt`](../../lab/results/benchmark.txt). Log đó còn có câu trả lời và điểm của từng câu recall. Ngưỡng compact dùng mặc định của config: 600 token, giữ 4 message.

**Standard**: `lab/raw-data/conversations.json`, 10 conversation, 101 lượt, 14 câu recall.

| Agent    |   Agent tokens only |   Prompt tokens processed |   Cross-session recall |   Response quality |   Memory growth (bytes) |   Compactions |
|----------|---------------------|---------------------------|------------------------|--------------------|-------------------------|---------------|
| Baseline |                2677 |                     14002 |                      0 |                  1 |                       0 |             0 |
| Advanced |                2666 |                     25606 |                      1 |                  5 |                     541 |             0 |

**Long-Context Stress**: `lab/raw-data/advanced_long_context.json`, 1 conversation, 16 lượt, 3 câu recall.

| Agent    |   Agent tokens only |   Prompt tokens processed |   Cross-session recall |   Response quality |   Memory growth (bytes) |   Compactions |
|----------|---------------------|---------------------------|------------------------|--------------------|-------------------------|---------------|
| Baseline |                2742 |                     22756 |                      0 |                  1 |                       0 |             0 |
| Advanced |                2761 |                      9322 |                      1 |                  5 |                     365 |            12 |

(Tabulate in recall `1.000` thành `1`, quality `5.00` thành `5`.)

**Cách tính** (`lab/src/benchmark.py`):

- **Recall** (`recall_points`): chuẩn hóa Unicode NFC và `casefold()` cho cả câu trả lời và chuỗi kỳ vọng. Chứa đủ mọi chuỗi được 1, chứa một phần được 0.5, không chứa được 0; `expected` rỗng được 0. Điểm của suite là trung bình các câu recall.
- **Quality** (`heuristic_quality`), trong khoảng 0–5: `quality = 3 × coverage + 1 × concise + 1 × committed`. Trong đó:
  - `coverage` là tỉ lệ chuỗi kỳ vọng có trong câu trả lời;
  - `concise = 1` nếu câu trả lời ≤ 80 token ước lượng, ngược lại bằng `80 / tokens`;
  - `committed = 1` nếu câu trả lời không chứa "chưa có thông tin", "không biết", "không rõ" hay "chưa rõ".
  - Câu trả lời rỗng được 0.

  Đây là heuristic chuỗi, **không** phải đánh giá ngữ nghĩa của một model thật. Baseline được 1 điểm là nhờ trả lời ngắn, dù có nói "chưa có thông tin".
- **Agent tokens only**: Σ `estimate(user) + estimate(response)` của mọi lượt, gồm cả lượt recall; không cộng lịch sử lặp lại.
- **Prompt tokens processed**: Σ ngữ cảnh thực sự dùng ở từng lượt (system + profile + summary + recent/lịch sử, message hiện tại tính đúng một lần) trên toàn bộ training thread và recall thread.
- **Memory growth**: Σ (kích thước file memory của user sau − trước) của mọi user trong suite: `User.md`, cộng `memory_meta.json` khi bật decay (benchmark không bật). Baseline luôn bằng 0.
- **Compactions**: Σ số lần compact trên mọi training thread và recall thread.

**Giao thức.** Mỗi conversation được nạp vào thread `user::id::train`. Ngay sau conversation đó, mỗi câu recall được hỏi trong một thread mới `user::id::recall-k`. Agent chỉ nhận `question`. Hồ sơ được giữ qua các conversation trong cùng suite. Mỗi suite tạo một `tempfile.TemporaryDirectory` mới, với thư mục con riêng cho từng agent, và `dataclasses.replace(config, state_dir=…)`. Cả hai agent đều được tạo với `force_offline=True` và nhận cùng conversation theo cùng thứ tự. Thư mục tạm tự dọn khi chạy xong.

**Đối chiếu hai lần chạy.** Benchmark được chạy hai lần liên tiếp: lần đầu ghi vào `lab/results/benchmark.txt`, lần sau ghi vào file tạm. Lệnh `cmp` báo hai file **giống nhau từng byte**. Như vậy kết quả lặp lại được khi bắt đầu từ state sạch.

## Phân tích và test CP5

**Recall qua instance mới.** Advanced đạt recall 1.0 ở cả hai suite vì mọi câu recall chạy trong thread mới, không có message nào, và chỉ có thể trả lời từ `User.md` trên đĩa. Test `test_advanced_recalls_after_instance_restart` (autograder) và `test_cross_session_recall` (cá nhân) tạo lại `AdvancedAgent` từ cùng `state_dir` rồi hỏi lại, nên chúng chứng minh dữ liệu không chỉ nằm trong RAM. Baseline đạt 0 vì thread recall trống. Đây là kết quả mong đợi của một đối chứng chỉ có within-session memory.

**Correction.** Trong log Standard, `conv-05` (trước correction) trả lời "Nghề nghiệp hiện tại: backend engineer". Sau `conv-06`, các câu ở `conv-06`, `conv-09` và `conv-10` trả lời "MLOps engineer" và **không** nhắc "backend engineer". Ở Stress, nơi ở chuyển từ Huế sang Đà Nẵng. Câu "Nếu ai đó nhắc Huế, Hà Nội hay product manager…" được trả lời "MLOps engineer / Đà Nẵng", không lặp lại Huế, Hà Nội hay product manager. Lý do là `User.md` chỉ giữ một giá trị cho mỗi field đơn, và câu trả lời chỉ in giá trị hiện hành.

**Vì sao Advanced tốn prompt hơn ở hội thoại ngắn.** Ở Standard, Advanced xử lý 25606 token prompt, còn Baseline xử lý 14002 (+83%). Mỗi conversation chỉ khoảng 10 lượt ngắn, nên lịch sử chưa bao giờ vượt ngưỡng 600 token: Compactions = 0, và compact không tiết kiệm được gì. Ngược lại, Advanced phải mang `User.md` vào *mọi* lượt, kể cả 14 lượt recall. Hồ sơ lại lớn dần qua 10 conversation trong suite. Ví dụ, ở conversation đầu (đo riêng thread training), Advanced tốn 1940 token prompt, Baseline tốn 1345. Đây là chi phí cố định của persistent memory, và chi phí đó đổi lấy recall 1.0.

**Compact ở thread dài.** Ở Stress, mỗi lượt user dài khoảng 150–200 token. Prompt của Baseline tăng gần như bậc hai theo số lượt, đạt 22756 token. Advanced compact 12 lần, prompt mỗi lượt bị chặn bởi summary, 4 message recent và profile, nên tổng chỉ là 9322 token (−59%). Test `test_compact_reduces_prompt_load_on_long_thread` (cá nhân) kiểm tra thêm hai điều: prompt mỗi lượt của Advanced không tăng tuyến tính, và sau nhiều lần compact agent vẫn trả lời đúng tên và nơi ở nói ở lượt đầu. Agent tokens only gần như bằng nhau ở cả hai suite (2666 so với 2677; 2761 so với 2742) vì input giống hệt. Phần chênh nhỏ chỉ đến từ độ dài khác nhau của câu xác nhận "Đã ghi nhận: …" và câu trả lời dạng bullet.

**Memory growth.** `User.md` tăng 541 byte qua 10 conversation Standard và 365 byte ở Stress. Mức tăng có giới hạn nhờ ba điều: (1) chỉ ghi khi giá trị đổi, (2) field đơn được thay tại chỗ bằng `edit_text`, (3) field danh sách giới hạn 8 mục. Style và interests được hợp qua nhiều phiên (style ở Standard cuối cùng có 7 thuộc tính); user có thể bỏ một mục bằng câu phủ định ("đừng dùng bullet nữa"), và bonus B2 cho phép preference mềm tự hết hạn nếu lâu không được nhắc lại.

**Rủi ro fact sai và summary mất thông tin.**

- Extraction dựa trên quy tắc và danh sách địa danh `KNOWN_LOCATIONS`. Địa danh ngoài danh sách sẽ không được ghi. Cách nói chưa gặp, ví dụ "dọn nhà ra Hà Nội", có thể bị bỏ sót.
- Nếu một câu khẳng định sai được ghi, nó tồn tại qua mọi phiên cho tới khi có correction.
- Summary giữ fact có cấu trúc, danh sách chủ đề (tên riêng) và câu đầu của 6 message cũ gần nhất. Ở Stress, sau khi sửa, summary còn `Topics: … NASA, Mach 1.1, El Nino, British Columbia, Power Smart 2.0, …, Artemis III, X-59, WMO, BC`. Tuy vậy các *diễn giải* user muốn giữ (readiness, externality, uncertainty, efficiency) là từ thường nên vẫn **không** còn sau compact. Chỉ giữ được *tên* chủ đề, chưa giữ được ý. Dataset không có câu recall về các tin này nên benchmark không đo được phần này.
- Recall chỉ so khớp chuỗi. Một câu trả lời liệt kê cả giá trị cũ lẫn mới vẫn được 1 điểm. Test `test_benchmark_recall_rejects_answer_listing_old_and_new_value` ghi lại giới hạn này. Vì vậy test correction phải kiểm tra thêm rằng giá trị cũ *không* xuất hiện.
- Kết quả 1.0 trên hai dataset không có nghĩa là quy tắc tổng quát hóa hoàn hảo. Quy tắc được viết theo các mẫu câu tiếng Việt phổ biến, và tôi đã thử thêm các cách nói ngoài dataset (dưới đây), nhưng người chấm hoàn toàn có thể tìm ra cách diễn đạt khiến nó sai.

**Bốn test cá nhân** (`lab/tests/student/test_agents.py`), tất cả dùng `tmp_path`, `make_config` (ngưỡng 80 token, giữ 2 message) và tên, user, địa danh khác dataset:

1. `test_user_markdown_read_write_edit` kiểm tra các điểm sau:
   - user chưa có file thì đọc ra chuỗi rỗng và kích thước 0;
   - ghi rồi đọc lại đúng nội dung;
   - `edit_text` chỉ thay lần xuất hiện đầu và trả False khi không tìm thấy chuỗi;
   - `file_size` khớp số byte UTF-8;
   - ID `../Khánh/../../etc` vẫn nằm trong thư mục profile và không trùng file với user khác;
   - `upsert_facts` thay dòng location cũ mà không nhân đôi dòng.
2. `test_compact_trigger` kiểm tra các điểm sau:
   - dưới ngưỡng thì chưa compact;
   - với 12 message dài, compact ≥ 2 lần và giữ đúng 2 message cuối;
   - fact "Quốc Bảo / Vinh" từ lần nén đầu vẫn có trong summary sau khi ghi chú nguyên văn đã trôi đi;
   - summary ngắn hơn phần lịch sử bị thay;
   - thread khác không bị ảnh hưởng.
3. `test_cross_session_recall` kiểm tra các điểm sau:
   - correction theo hai chiều: "không còn ở X, giờ chuyển vào Y" và "ở Y chứ không còn ở X";
   - nhiễu: nơi đi du lịch và câu đùa về product manager không ghi đè fact thật;
   - câu hỏi chứa địa danh cũ không làm đổi hồ sơ;
   - một user thứ hai không lẫn vào hồ sơ;
   - Baseline nhớ trong cùng thread nhưng quên ở thread mới;
   - Advanced sau khi restart vẫn trả lời đúng mà không có giá trị cũ hoặc giá trị của user khác.
4. `test_compact_reduces_prompt_load_on_long_thread` kiểm tra rằng với 31 lượt dài, Advanced compact và tổng prompt nhỏ hơn một nửa Baseline. Test này cũng kiểm tra prompt mỗi lượt bị chặn, và tên cùng nơi ở nói ở lượt đầu vẫn được recall.

File bổ sung `lab/tests/student/test_extra_cases.py` chứa:

- các cách nói ngoài dataset: "chuyển về Cần Thơ", "không ở Huế nữa mà đã chuyển vào Sài Gòn", "đi công tác ở Tokyo";
- Baseline không dùng chung thread giữa hai user;
- giới hạn của recall chuỗi;
- bỏ preference và đổi tên: "đừng dùng bullet nữa", "không còn thích Rust", "đổi tên thành Hoàng Nam", kiểm tra cả `User.md` lẫn câu trả lời sau restart;
- summary giữ chủ đề ("Kubernetes 1.31", "PostgreSQL") sau khi ghi chú nguyên văn đã trôi đi;
- test bonus B1 và B2 (decay bật/tắt).

File `lab/tests/student/test_live_wiring.py` kiểm tra đường live của bonus B3 bằng một chat model giả, không gọi mạng và không cần key:
- Advanced đưa `User.md` vào system prompt;
- fact vẫn được ghi bằng extractor luật, không phụ thuộc câu trả lời của LLM;
- prompt ước lượng khớp đúng phần văn bản gửi đi;
- Baseline gửi đủ lịch sử của thread;
- lỗi tạm thời được thử lại và key bị che trong thông báo lỗi;
- khi `force_offline=True` thì không bao giờ tạo model live.

**Kiểm tra test có bắt lỗi** (mutation test thủ công). Tôi cố ý sửa code thành phiên bản sai, chạy nhóm test cá nhân, rồi khôi phục bản gốc. Cả 5 biến thể đều bị bắt:

1. Baseline dùng chung một session cho mọi thread: 3 test fail.
2. Advanced bỏ qua `User.md` khi trả lời: 3 test fail.
3. Compact làm mất fact của summary cũ: 1 test fail.
4. Bỏ kiểm tra phủ định khi trích nơi ở: 1 test fail.
5. Tắt compaction: 2 test fail.

Ở lần thử đầu, biến thể 3 và 4 **không** bị bắt: test compact chỉ có 6 message nên ghi chú nguyên văn còn giữ tên, còn câu correction đặt địa danh mới ở cuối nên "fact sau thắng" che lỗi. Tôi đã sửa test (12 message, thêm câu "ở Cần Thơ chứ không còn ở Hải Phòng") rồi chạy lại để xác nhận cả hai bị bắt.

Với các phần thêm ở lần rà soát sau, ba biến thể nữa cũng bị bắt: (6) bỏ xử lý key `_remove`: 1 test fail; (7) bỏ dòng `Topics:` khỏi summary: 1 test fail; (8) tắt decay: 1 test fail.

**Lỗi đã tìm và sửa trong quá trình làm.**

- Câu "Mình ở Đà Nẵng và đang làm backend engineer cho startup AI." ban đầu không trích được fact nào. Nguyên nhân: regex đuôi câu hỏi dùng `re.I`, nên "AI." ở cuối câu bị hiểu là đại từ nghi vấn "ai", và cả câu bị coi là câu hỏi. Cách sửa: bỏ `re.I` ở `_QUESTION_TAIL`, vì từ nghi vấn ở cuối câu luôn viết thường. Bằng chứng kiểm lại: `test_extraction_out_of_dataset_phrasings` có ca "Mình ở Huế và làm kỹ sư AI.", và hồ sơ ở conversation đầu ghi đúng Đà Nẵng / backend engineer.
- Câu "giờ chuyển sang MLOps engineer" không được nhận. Nguyên nhân: regex chức danh tiếng Anh nuốt cả từ không dấu "sang" vào chức danh, nên mất từ gợi ý đứng trước. Cách sửa: bỏ các từ tiếng Việt không dấu khỏi đầu chức danh.
- Test autograder `test_advanced_recalls_after_instance_restart` fail ở lần chạy đầu. Câu hỏi "nơi mình đang sống" không khớp từ khóa location, nên câu trả lời chỉ có tên. Cách sửa: thêm mẫu `nơi … sống` và `đang sống`. Sau khi sửa, cả 27 test autograder pass.
- Khi rà soát lại bản đã nộp (`9099602`), tôi thử thêm các ca biên và tìm ra bốn lỗi, đã sửa ở commit `4329a56`:
  1. "Đừng dùng bullet nữa…" bị bỏ qua, và agent còn xác nhận lại "dạng bullet". Nay mục đó bị xoá khỏi `User.md` và câu trả lời không còn dạng bullet.
  2. "Mình không còn thích Rust nữa." không xoá được Rust khỏi mối quan tâm. Nay đã xoá được.
  3. "Mình vừa đổi tên thành Hoàng Nam." không được nhận, nên agent trả lời "chưa có thông tin" về tên. Nay đã nhận.
  4. Summary làm mất tên các chủ đề dài sau khi ghi chú trôi đi. Nay summary có thêm dòng `Topics:`.

  Bằng chứng: các test tương ứng trong `test_extra_cases.py`. Recall trên hai dataset vẫn là 1.0. Số prompt của Advanced đổi nhẹ: Stress tăng từ 9135 lên 9322 vì summary có thêm dòng `Topics:`; Standard giảm từ 25811 xuống 25606 vì câu xác nhận giờ chỉ nhắc fact vừa trích, không in lại cả danh sách đã gộp.

Log: [`lab/results/pytest-core.txt`](../../lab/results/pytest-core.txt) (27 passed), [`lab/results/pytest-student.txt`](../../lab/results/pytest-student.txt) (16 passed).

## Bonus và tự đánh giá

- **B1 — Confidence threshold (đã làm).** `extract_profile_candidates` gán confidence 0.5 cho câu có từ rào đón ("hình như", "có lẽ", "chắc là", "không chắc", "có thể là"…) và 0.9 cho câu khẳng định thường. Advanced chỉ ghi fact có confidence ≥ `config.confidence_threshold` (mặc định 0.7). Phép đối chứng nằm trong `test_confidence_threshold_controls_profile_writes`: cùng câu "Hình như mình sống ở Đà Lạt." với ngưỡng 0.7 thì `User.md` không được tạo (0 byte) và câu trả lời không có Đà Lạt; với ngưỡng 0.4 thì hồ sơ được ghi và câu trả lời có Đà Lạt. Lợi ích là tránh ghi fact không chắc chắn. Rủi ro là danh sách từ rào đón cố định, chưa hiệu chỉnh trên dữ liệu thật, và có thể bỏ sót một fact đúng nói kiểu dè dặt.
- **B2 — Memory decay (đã làm, tắt mặc định).** Đặt `agent.decay_ttl_seconds = N` để bật. Mỗi lần user nhắc tới một field, thời điểm xác nhận của field đó được lưu lại trong `memory_meta.json` cạnh `User.md`. Field thuộc nhóm "mềm" (`interests`, `response_style`, `favorite_drink`, `favorite_food`, `pet`) không được nhắc lại quá N giây sẽ bị xoá khỏi `User.md` trước khi agent trả lời. Tên, nơi ở và nghề **không bao giờ** decay, vì đó là fact định danh và chỉ đổi khi có correction tường minh. Đồng hồ `agent.clock` thay được, nên test xác định hoàn toàn. Phép đối chứng nằm trong `test_memory_decay_expires_unconfirmed_soft_facts`, với TTL 100 giây:
  - đồ uống không được nhắc lại sau 150 giây thì bị quên;
  - món ăn được nhắc lại ở giây thứ 80 nên vẫn được nhớ;
  - tên và nơi ở vẫn còn sau 9000 giây;
  - `test_memory_decay_disabled_by_default` kiểm tra rằng khi tắt decay, fact còn nguyên và không có file meta.

  Tác động lên recall: benchmark chạy với decay tắt nên số liệu không đổi. Nếu bật decay với TTL ngắn hơn khoảng cách giữa các phiên, recall của preference sẽ giảm. Rủi ro chính là quên một fact vẫn còn đúng chỉ vì user không nhắc lại, ví dụ món ăn yêu thích ít khi được nói tới. Vì vậy decay chỉ áp cho preference mềm và mặc định tắt.
- **B3 — Live mode (đã làm, Gemini).**

  **Cách bật.** Copy `lab/config/env.example` thành `.env` ở root và điền:

  ```
  LAB_FORCE_OFFLINE=0
  LLM_PROVIDER=gemini
  LLM_MODEL=gemini-3.5-flash-lite
  GEMINI_API_KEY=...
  ```

  `.env` đã nằm trong `.gitignore` và không được commit. Model `gemini-2.5-flash` không dùng được vì Google báo 404 *no longer available to new users*, nên tôi chọn `gemini-3.5-flash-lite` theo gợi ý trong thông báo lỗi đó.

  **Lệnh chạy** (trong venv live):

  ```bash
  python lab/src/benchmark.py --live --suite stress   > lab/results/benchmark-live-stress.txt
  python lab/src/benchmark.py --live --suite standard > lab/results/benchmark-live-standard.txt
  ```

  **Thiết kế.**
  - Agent khởi tạo model qua `build_chat_model(config.model)` khi `config.live_mode` bật và `force_offline=False`.
  - Ba lớp memory (recent, `User.md`, summary) vẫn do agent tự quản lý, nên offline và live dùng chung một pipeline. Chỉ bước sinh câu trả lời khác nhau: Advanced đưa `User.md` và summary vào system prompt, còn Baseline gửi toàn bộ lịch sử của thread.
  - `User.md` vẫn được ghi bằng extractor luật, không để LLM tự ghi memory bền vững. Lý do: LLM có thể ghi sai, và cách này giúp so sánh offline/live trên cùng nội dung hồ sơ.
  - `invoke_live` thử lại khi gặp lỗi tạm thời (429/503) và che key trong mọi thông báo lỗi.
  - Tôi đã quét toàn bộ file log, code và báo cáo: không file nào chứa key.

  **Kết quả so sánh offline/live**, chép từ hai file log live. Mỗi suite chạy live **một lần**. Model bỏ qua `temperature` nên kết quả live **không** lặp lại từng byte như offline.

  | Suite | Agent | Agent tokens | Prompt tokens (ước lượng) | Recall | Quality | Compactions | Provider input / output tokens | Latency TB |
  |---|---|---:|---:|---:|---:|---:|---:|---:|
  | Stress | Baseline offline | 2742 | 22756 | 0 | 1 | 0 | – | – |
  | Stress | Advanced offline | 2761 | 9322 | 1 | 5 | 12 | – | – |
  | Stress | Baseline live | 4861 | 37781 | 0 | 1.33 | 0 | 41514 / 2862 | 8.17 s |
  | Stress | Advanced live | 4677 | 14040 | 1 | 5 | 28 | 15985 / 2570 | 2.83 s |
  | Standard | Baseline offline | 2677 | 14002 | 0 | 1 | 0 | – | – |
  | Standard | Advanced offline | 2666 | 25606 | 1 | 5 | 0 | – | – |
  | Standard | Baseline live | 5891 | 25843 | 0.036 | 1.86 | 0 | 28966 / 4850 | 2.71 s |
  | Standard | Advanced live | 11830 | 52616 | 1 | 5 | 37 | 63328 / 12495 | 3.15 s |

  **Nhận xét.**
  - **Recall.** Advanced live vẫn đạt 1.0 ở cả hai suite. LLM đọc đúng hồ sơ và trả lời theo style bullet đã lưu. Baseline live gần như bằng 0. Ca duy nhất được 0.5 (Standard, conv-05) là vì câu trả lời lặp lại chữ "DũngCT" có sẵn trong câu hỏi, trong khi câu đó nói rằng nó không biết DũngCT. Đây là ví dụ thật cho giới hạn của recall so khớp chuỗi.
  - **Correction khi chạy live.** Câu trả lời live cho câu hỏi "Nếu ai đó nhắc Huế, Hà Nội hay product manager…" đúng (Đà Nẵng, MLOps engineer) nhưng có thêm dòng "Huế, Hà Nội, Product manager: Chưa biết". Recall vẫn được 1, dù câu trả lời lặp lại giá trị cũ. Offline không mắc lỗi này vì chỉ in giá trị hiện hành.
  - **Chi phí.** Câu trả lời live dài hơn nhiều: agent tokens tăng khoảng 1.7–4.4 lần so với offline. Vì câu trả lời được đưa lại vào lịch sử, Advanced live compact nhiều hơn (Standard 37 lần so với 0, Stress 28 lần so với 12). Prompt của Advanced live ở Standard lên tới 52616 token, gấp đôi Baseline live. Ở hội thoại ngắn, chi phí cố định của hồ sơ cộng với câu trả lời dài khiến Advanced đắt hơn. Ở Stress, Advanced live vẫn chỉ dùng 38% input token của Baseline live (15985 so với 41514), và nhanh hơn (2.83 s so với 8.17 s mỗi lượt).
  - **Độ lệch của estimator.** Token do provider báo về cao hơn ước lượng `len/4` khoảng 10–20% (ví dụ 41514 so với 37781, hay 63328 so với 52616). Vì vậy ước lượng offline chỉ dùng để so sánh giữa hai agent, không dùng để tính hóa đơn.
  - **Giá.** Tôi không ghi số tiền vì không có bảng giá đã kiểm chứng. Chi phí thực bằng số token ở trên nhân với đơn giá trên trang giá của Google tại thời điểm chạy.
  - **Rủi ro.**
    - Gửi hồ sơ người dùng lên dịch vụ bên ngoài. Tôi chỉ dùng dữ liệu mẫu của đề, không dùng dữ liệu cá nhân thật.
    - Câu trả lời live không lặp lại được từng byte.
    - Có giới hạn tần suất gọi (một lần thử lại ở Baseline live trên Standard) và độ trễ cao (lần gọi đầu mất khoảng 15 s).
    - Model có thể bị Google ngừng cung cấp.
    - Phần bắt buộc vẫn chạy được hoàn toàn offline; người chấm không cần key.

**Tự chấm** (TA chấm chính thức):

| Mã | Tiêu chí | Tự chấm | Ghi chú |
|---|---|---:|---|
| C1 | Estimator | 5/5 | test `cp1` pass |
| C2 | CRUD + path | 10/10 | gồm isolation, ID không an toàn |
| C3 | Compact | 14/15 | giữ recent, kế thừa fact và chủ đề, giảm prompt; summary vẫn mất phần diễn giải dài |
| C4 | Baseline | 10/10 | |
| C5 | Persistent recall | 15/15 | |
| C6 | Correction/nhiễu/tách user | 9/10 | quy tắc có thể sai với cách nói lạ |
| C7 | Định nghĩa chỉ số | 10/10 | |
| C8 | Giao thức benchmark | 10/10 | test spy pass, hai lần chạy giống nhau |
| C9 | Test cá nhân | 5/5 | đã qua mutation test |
| C10 | Báo cáo/bằng chứng | 9/10 | |
| | **Bắt buộc** | **97/100** | |
| B1 | Confidence threshold | 2/3 | có đối chứng; ngưỡng/từ rào đón chưa hiệu chỉnh |
| B2 | Memory decay | 2/3 | test thời gian xác định, có đối chứng bật/tắt; TTL chưa hiệu chỉnh |
| B3 | Live mode | 3/4 | có code dùng provider config, log đã che secret, so sánh offline/live, chi phí và rủi ro; mỗi suite chỉ chạy live một lần |
| | **Bonus** | **7/10** | |

## AI, tài liệu tham khảo và khó khăn

- **Công cụ AI**: Claude Code (model Claude Opus 5.5) chạy trong repo này. AI đã đọc đề và hợp đồng, sinh phần lớn code của bốn module `lab/src/*.py`, viết test cá nhân, chạy test và benchmark (gồm cả lần chạy live với Gemini), và soạn báo cáo này. Mọi số liệu trong báo cáo được chép từ log do code ở commit đã nêu sinh ra; không có số liệu ước đoán.
- **Cách kiểm chứng**: chạy `check_frozen.py` (39/39 khớp, không sửa file khóa hay manifest); chạy autograder, test cá nhân và toàn suite; chạy benchmark hai lần rồi so `cmp`; chạy mutation test thủ công như mô tả ở CP5; đọc từng câu trả lời recall trong `benchmark.txt` và đối chiếu với nội dung `User.md`.
- **Tài liệu tham khảo**: chỉ dùng tài liệu trong repo đề (`docs/contracts.md`, `docs/CHECKPOINTS.md`, `docs/student_guide.md`, `docs/RUBRIC.md`) và helper `lab/src/vi_text.py`. Không dùng ví dụ Mem0/LangGraph trong `docs/references/` cho phần core.
- **Khó khăn**:
  - Phân biệt nơi ở hiện tại với địa danh xuất hiện trong correction, câu hỏi hoặc nhiễu, khi cả hai cùng nằm trong một câu. Cách giải quyết là tách mệnh đề, yêu cầu từ gợi ý đứng ngay trước địa danh, và loại mệnh đề có phủ định.
  - Câu đùa về nghề trong Stress nằm ở mệnh đề khác với cụm "chỉ là câu đùa", nên phải xét ở mức cả câu.
  - Đánh đổi chính: Advanced tốn prompt hơn ở hội thoại ngắn nhưng tiết kiệm mạnh ở thread dài, và đổi lấy recall qua phiên.
- **Ghi chú về repo**: tên repo hiện là `K5-L3A-Track3-Day18-…`. Mẫu trong `docs/SUBMISSION.md` yêu cầu dạng `K5-L34-Track3-DAY18-HoVaTen-MSSV-MemorySystems4Agent`; tôi không đổi tên repo trên GitHub.
