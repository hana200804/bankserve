# Trạng thái triển khai

Repo này bắt đầu từ bản chụp mã nguồn ngày 31/12/2026. Mã commit và số PR trong tài liệu thuộc repo phát triển ban đầu, không mở công khai.

Chỉ Lead chuyển một dòng sang VERIFIED, sau khi tự chạy lại. Cập nhật 31/12/2026.

| ID | Phụ thuộc | Owner | Vùng ghi | Trạng thái | Lệnh và bằng chứng | Bước tiếp |
|---|---|---|---|---|---|---|
| G0 | – | Lead | file gốc, contracts, cli, conftest | VERIFIED | `uv run python -m pytest -q` 29 passed, `uv run ruff check .` sạch | – |
| G1-DATA | G0 | Data | `src/bankserve/data/`, `tests/data/` | VERIFIED | `python -m bankserve prepare`: loại 374/29/407, 7.814/1.379/2.378. Lead dựng lại từ parquet, giao nhau 0 theo VI và EN. `pytest tests/data` 18 passed. LinearSVC dev macro-F1 0,877829 | lệnh CLI cho baseline |
| G1-API | G0 | API | `src/bankserve/api/`, `tests/api/` | VERIFIED | Lead đọc mã và chạy lại `pytest tests/api` 58 passed, backend giả | chạy lại với `OrtBackend` thật ở G2-DEMO |
| G1-CI | G0 | Release | `.github/workflows/`, `infra/images/`, `tests/release/` | VERIFIED | Lead đối chiếu SHA action với GitHub, `pytest tests/release` 3 passed, image `bankserve-api:dev` 485 MB, uid 10001, không có torch/mlflow/sklearn. CI từ xa đạt cả ba job ở lượt đầu, run 52773479276 | chạy API thật trong container ở G2 |
| G2-TRAIN | G1-DATA | Training | `src/bankserve/train/{mlp,metrics}.py`, `tests/train/` | VERIFIED | Dev macro-F1 seed 42/43/44: 0,88374 / 0,87878 / 0,88321. Coverage 84,4% / 83,2% / 83,2% với accuracy nhóm suggest 95,0%. Lead tính lại từ `dev_logits.npy`, khớp. `pytest tests/train` 12 passed | train lại ba seed sau khi đóng băng mã, vì `code_sha256` của seed 43 khác |
| G2-TEACHER | G1-DATA | Training | `src/bankserve/train/teacher*.py`, `notebooks/`, `tests/train/` | VERIFIED | Phần mã: Lead đọc mã và notebook, chạy lại 25 test. Agent thử resume với XLM-R tí hon trên CPU trong container, lệch 0,0. Tokenizer thật cắt 1/7.814 câu train, 0/1.379 câu dev ở 128 token. **Chưa chạy GPU** | người dùng chạy notebook |
| G2-RUNTIME | G0 | Runtime | `src/bankserve/runtime/`, `tests/runtime/` | VERIFIED | Dev, seed 42: FP32 lệch PyTorch tối đa 4,77e-6, không đổi top-1. INT8 macro-F1 0,8821 / 0,8816 / 0,8830 ở B=1/8/32 so với 0,8837, đổi 2–3 top-1, 0–1 route. 4.238.964 → 1.063.571 byte. Lead đo lại bằng phiên ORT riêng, khớp. `pytest tests/runtime` 39 passed. Client Triton mới thử với server giả | Triton thật ở G3 |
| G2-RELEASE | G2-RUNTIME | Release (Codex qua Orca) | `src/bankserve/release/`, `tests/release/` | VERIFIED | Lead đọc mã, chạy lại trên Windows với fixture giả: bundle 6, registry 3, deploy 4 passed. v1 → v2 → v1, bản hỏng bị chặn, lỗi sau khi đổi con trỏ và alias được khôi phục, API vẫn trả lời khi không có MLflow | nhánh Linux chờ CI, chạy với model thật ở G2-DEMO |
| REVIEW-G1 | G1 | Reviewer (Gemini qua Orca) | chỉ đọc | VERIFIED | 8 phát hiện. Lead tái hiện 6 ca lỗi của mục 1 và 2, rồi sửa mục 1, 2, 3, 6, 7 kèm test hồi quy. Mục 5 mới thêm kiểm import, smoke HTTP trong CI để ở G2-DEMO. Mục 4 chấp nhận: 64 request 1000 ký tự Unicode đặc biệt cùng lúc chặn event loop khoảng 0,1 s. Mục 8 không sửa vì manifest và hash cùng một ranh giới tin cậy | review tiếp G2 |
| G2-DEMO | G2-RELEASE | Codex qua Orca | `cli.py`, `tests/e2e/`, job image trong CI | VERIFIED | Lead chạy `python -m bankserve demo` thật: 42 s từ khi chưa có registry, trả lời giống hệt sau restart, `smoke` đạt, dừng sạch cổng. `pytest tests/e2e` 5 passed, 1 skipped (test image, chạy trong CI) | – |
| G4-PROBE | G2-DEMO | Codex qua Orca | `benchmarks/probe*`, `tests/benchmarks/` | VERIFIED | Kết quả trước khi có luật V2-A2. 40 câu tự viết, khóa SHA-256 trước khi chạy, 0 câu trùng dataset. ce-s42 FP32 và INT8 như nhau: đúng nhãn 9/20, đúng route 19/40, 9/15 gợi ý bị sai. Không dấu/viết tắt: đúng nhãn 1/8 nhưng 8/8 chuyển nhân viên. Sai nặng nhất: phủ định và đa ý định, điểm tới 0,978 | định tính, không dùng để chỉnh mô hình |
| G3-INT8 | G2 | Runtime | runtime | VERIFIED | Chất lượng và độ nhạy theo batch trong `export_report.json`. Lượt đo chính thức: INT8 nhanh hơn FP32 khoảng 10% ở 32 yêu cầu đồng thời, khoảng đo không chồng lấn. Bản phát hành là INT8 | – |
| G3-TRITON | G2 | Claude qua Orca | `infra/triton/`, `compose.yaml`, `runtime/triton_backend.py`, test tương ứng | VERIFIED | Triton 2.76.0 thật trên CPU, image 335 MB dựng tại máy, không đẩy lên registry. Lead chạy lại với release 2: REST 200, logits khớp ORT tuyệt đối, tắt Triton trả 503, nối lại 0,11 s, tỷ số ghép batch 3,33 (2.000 µs, 32 kết nối). Agent đo tắt batching 1,00, 500 µs tới 2,28. Kiểm chức năng, không phải benchmark. Sửa lỗi test treo ngẫu nhiên, 12/12 lượt đạt | – |
| G3-TEACHER | G2-TEACHER | Lead trên Colab của người dùng | `private/teacher_bundle*` | VERIFIED | T4, cùng gói mã, chỉ khác số epoch. 4 epoch: 610 s, dev macro-F1 0,7159, train accuracy 0,809. 10 epoch: 1.605 s, dev macro-F1 0,9010, dev accuracy 0,8992, train accuracy 0,975. Cả hai bundle khớp hash, split và ID, đã vào MLflow. GPU đã trả | 10 epoch vượt mức 4 epoch của CLAUDE.md theo quyết định của người dùng ngày 2026-12-30 |
| G3-BENCH | G2-DEMO, G3-TRITON | Claude qua Orca | `benchmarks/`, `tests/benchmarks/` | VERIFIED | Bộ đo: Lead đọc công thức, tính lại 28 lượt thăm dò từ mẫu thô, khớp hết. 15 test. Số thăm dò không công bố vì máy bận. `python -m bankserve bench` đã nối | lượt chính thức ở G5 khi máy rảnh. Mỗi stack có 3 CPU. Khi bão hòa, tiến trình API dùng hơn 1 CPU trong khi Triton còn dư, nên phải ghi rõ đó là giới hạn của API khi công bố |
| G4-KD-PRUNE | G2-TEACHER | Training, Lead | `train/{mlp,experiments}.py` | VERIFIED | Train lại toàn bộ 2 lượt bằng một mã (`98f492d4…`), 12/12 bộ logits không dùng teacher giống hệt từng bit. Lead tính lại từ logits, khớp. Dev macro-F1 FP32 trung bình 3 seed (chênh với ce theo seed 42/43/44): ce 0,8819; ce-continued 0,8825 (−0,0009/+0,0034/−0,0007); pruned 0,8805 (−0,0071/+0,0009/+0,0020); small96 0,8844 (−0,0004/+0,0056/+0,0023); kd teacher 10 epoch 0,8779 (−0,0101/+0,0006/−0,0024); kd teacher 4 epoch 0,8735 (−0,0121/−0,0059/−0,0073). Kết quả âm: KD không hơn CE dù teacher đạt 0,9010 | – |
| G4-DRILL | G2-DEMO, G3-TRITON | Codex qua Orca | `release/`, `release.yml` | VERIFIED | Lead tự chạy lại drill trên Triton thật với bundle giả, exit 0: v1 → v2 → v1, bundle hỏng bị từ chối, lỗi trước và sau đổi con trỏ, tiến trình điều phối chết (phục hồi 36 s), API chết (20 s), registry tắt. `tests/release` 25 passed, 2 skipped (cần Docker). Đã chạy lại trên mã sau FIX-TRITON-RELEASE, đủ các bước | – |
| REVIEW-TRAIN | G4-KD-PRUNE | Gemini qua Orca | chỉ đọc | VERIFIED | 6 phát hiện, 11/42 đột biến lọt qua test. Số trong `g4_dev.json` tính lại khớp 100%. Giới hạn giữ lại: scheduler của teacher vẫn bước khi GradScaler bỏ qua một bước FP16 | FIX-TRAIN |
| FIX-TRAIN | REVIEW-TRAIN | Claude qua Orca | `train/`, `notebooks/`, `tests/train/` | VERIFIED | F2 đến F5 đã sửa, F1 ghi thành giới hạn, F6 bỏ qua có chủ ý. Lead đọc diff và chạy lại `tests/train`: 55 passed. Worker báo 11 đột biến đều bị bắt, Lead chưa cấy lại | – |
| REVIEW-SERVE | – | Gemini qua Orca | chỉ đọc | VERIFIED | 8 phát hiện, 10/19 đột biến lọt qua test tại `8e7cbf5`. Lead đối chiếu với mã: nhận F1, F2, F3, F4, F6, F7. Không sửa F5 (build Docker đã dừng khi hash sai) và F8 (`server.json` ghi nguyên tử) | FIX-SERVE |
| FIX-SERVE | REVIEW-SERVE | Gemini qua Orca, Lead kiểm nốt | `release/`, `api/`, `runtime/triton_backend.py`, `model_repository.py`, `code_sha256` | VERIFIED | Commit `fd82735`. Toàn bộ test liên quan đạt, 7/7 đột biến Lead cấy bị bắt. Một test từng gửi tín hiệu dừng ra console của người chạy khi nó đỏ, đã cô lập. Triton thật với release 2: ready đúng hash, hash sai bị từ chối, 3 test live đạt | – |
| REVIEW-BENCH-DRILL | G3-BENCH, G4-DRILL | Gemini qua Orca | chỉ đọc | VERIFIED | Tính lại 40/40 lượt thăm dò, khớp. 20/25 đột biến lọt qua test offline. Lỗi chính: ngân sách CPU Triton 3 và ORT 1, lượt Triton hỏng 100% làm sập bộ đo, khôi phục Triton có thể lệch con trỏ khi chính nó lỗi | FIX-BENCH, FIX-TRITON-RELEASE |
| FIX-BENCH | REVIEW-BENCH-DRILL | Gemini qua Orca | `benchmarks/`, `compose.yaml` | VERIFIED | Commit `61897f1`. Hai stack cùng 3 CPU và 1,5 GB. 16 test đạt, 2/2 đột biến Lead cấy bị bắt. Chạy thử 16 lượt trên Docker, không lượt nào bị loại, target gRPC chỉ tính CPU của Triton. Không sửa M3, M4, L3, có lý do trong spec | – |
| FIX-TRITON-RELEASE | FIX-SERVE | Gemini qua Orca | `release/deploy.py` | VERIFIED | Commit `b70ea64`. 19 test offline và drill Triton thật đạt trên mã mới, phục hồi sau khi tiến trình phát hành chết 24,2 s. 6/6 đột biến Lead cấy bị bắt. `docs/ROLLBACK.md` đã cập nhật | – |
| DOCS | G3-TRITON | Gemini qua Orca | `README.md`, `docs/{MODEL_CARD,DATA,ROLLBACK,DEMO}.md` | VERIFIED | Lead đối chiếu tự động 56 số với file kết quả, khớp hết; 0 câu trích từ dataset. Số chưa đo ghi `CHƯA ĐO` | điền số hiệu năng, KD, test và phần Triton ở G5, chạy thử lệnh trong DEMO |
| REVIEW-G2G4 | G3-BENCH, G4-* | Gemini qua Orca, phiên mới | chỉ đọc | VERIFIED | Review toàn bộ mã đóng băng tại `ce63010`: không có lỗi chặn, 6 lỗi nhỏ (3 MEDIUM, 3 LOW). Lead đã sửa cả 6: kiểm split của bundle khi chấm test, `stop` báo khi còn phát hành Triton dở dang, percentile không lấy từ một phần số lượt, bỏ kết nối rảnh quá 4 s, chạy pin không tính là lượt chính thức, sửa contract | chưa review: Docker thật và test split, Lead tự kiểm ở G5 |
| G5 | REVIEW-G2G4 | Lead, Performance, Reviewer | `docs/`, `benchmarks/` | VERIFIED | Checkout sạch tại `7050b8b`, thư mục có dấu cách và `&`: cài từ lockfile 10 s, `demo` từ con số không 1 phút 50 giây, 200/422/`human_review` đúng, 309 test đạt, 6 bỏ qua vì cần Docker. Logits dev trùng từng bit với repo chính. Lượt đo chính thức đầu tiên bị dừng sau 2/12 cụm vì máy hết RAM, không dùng số của lượt đó. Bộ đo giờ chạy tiếp được bằng `--resume`. File ONNX từng chứa đường dẫn máy cục bộ, đã bỏ ở `7175a9f`, nên kích thước còn 4.236.509 / 1.062.775 byte (128 ẩn) và 3.177.941 / 798.030 byte (96 ẩn), chất lượng không đổi. Lượt đo thứ hai cũng bỏ: Lead mở agent và tạo worktree trong lúc đo, p95 ở 400 req/s tăng từ 3 ms lên hơn 100 ms đúng thời điểm đó. Lượt đo thứ ba trên mã cuối `b357f8c` hợp lệ: 54 lượt, 0 lỗi. Đã chọn `small96` INT8, phát hành, quay lui và chấm test một lần | – |

## Ràng buộc môi trường đã xác minh

- Smart App Control bật. `uv run pytest`, `mlflow`, `uvicorn` lỗi 4551, dạng `python -m` chạy được. PyArrow bị chặn nạp DLL, nên dùng `mlflow-skinny` và DuckDB. Đăng ký, đặt alias và tải lại ONNX qua SQLite đã thử được.
- Image `nvcr.io/nvidia/tritonserver:26.05-py3` nặng 8,06 GB nén, 26.12-py3 nặng 9,40 GB. Ổ C còn 27 GB, ổ D còn 190 GB. Docker nằm ở ổ C.
- Docker 29.8.2, 8,2 GB RAM, 12 CPU. Có 46 container của dự án khác, không được đụng tới.
- Có RTX 3050 4 GB cục bộ, nhưng PyTorch của dự án là bản CPU. Teacher chạy trên Colab.
- ONNX Runtime bản chính thức gửi telemetry mặc định. Đã tắt bằng `ORT_DISABLE_TELEMETRY=1` trong `bankserve/__init__.py` và Dockerfile.
- `docs/PLAN_V2.md` do phiên khác tạo. Người dùng chốt ngày 30/12/2026: hoàn thành v1 (G0–G5) trước, sau đó mới làm v2.

## Quy tắc chọn model ở G5

Ghi ngày 2026-12-30, trước khi có kết quả KD với teacher 10 epoch, bộ đo chính thức và điểm test. Kết quả pruning và KD với teacher 4 epoch đã biết trước khi ghi.

1. Ứng viên: `ce`, `ce-continued`, `pruned`, `small96`, `kd` (teacher 10 epoch), `kd` (teacher 4 epoch), mỗi loại FP32 và INT8. Tất cả train lại bằng cùng một mã đã đóng băng.
2. Loại ứng viên có macro-F1 dev trung bình 3 seed dưới 0,85 hoặc thấp hơn `ce` FP32 quá 0,005.
3. Một biến thể chỉ được coi là tốt hơn `ce` khi thắng ở cả 3 seed. Nếu không, coi là ngang nhau.
4. Trong nhóm tốt nhất hoặc ngang nhau, chọn theo số phản hồi thành công mỗi giây trong giới hạn p95 50 ms, rồi tới bộ nhớ. Nếu khoảng đo chồng lấn, chọn bản nhỏ và đơn giản hơn. INT8 chỉ được chọn khi route không đổi theo cách ghép batch, hoặc khi chạy từng câu một.
5. Bản phát hành luôn dùng seed 42, không chọn seed đẹp nhất.
6. Khóa hash và ngưỡng, rồi chấm test đúng một lần cho `LinearSVC`, `ce` FP32 và bản được chọn.

**Áp dụng quy tắc (2026-12-30):** không biến thể nào thắng `ce` ở cả 3 seed. `kd` với teacher 4 epoch bị loại vì thấp hơn `ce` 0,0084. Các bản còn lại coi là ngang nhau về chất lượng, nên chọn theo hiệu năng và kích thước ở bước 4. Chỉ có hai cỡ mạng (128 và 96 ẩn) và hai định dạng, nên đo `ce` và `small96`, FP32 và INT8, seed 42.

**Bổ sung trước lượt đo chính thức (2026-12-31):** bản được chọn phải đạt accuracy nhóm suggest ≥ 95% và coverage ≥ 50% trên dev, seed 42, chạy từng câu, với đúng ngưỡng nằm trong bundle. Đây là tiêu chí có sẵn trong CLAUDE.md, trước đó chưa ghi vào quy tắc. Ngưỡng của bundle INT8 là ngưỡng của bản FP32 cùng run. Lúc ghi đã thấy: chất lượng trên dev, các lượt thăm dò, và 2 cụm (`ce` FP32, INT8) của lượt chính thức bị dừng.

**Ngưỡng tính cả luật chuyển nhân viên (2026-12-31, trước lượt đo chính thức):** ngưỡng được chọn trên những câu dev mà `needs_person` cho đi qua, coverage vẫn tính trên toàn bộ dev. Nếu giữ ngưỡng cũ, `ce` FP32 chỉ đạt 1.056/1.112 = 94,96%. Đã huấn luyện lại 30 run: trọng số, logits và file ONNX giống hệt bản cũ, 16 run đổi ngưỡng. Seed 42, chạy từng câu: `ce` FP32 và INT8 1.055/1.110 = 95,05%, `small96` FP32 1.057/1.112 = 95,05%, INT8 1.056/1.110 = 95,14%, coverage 80,5–80,6%.

**Phạm vi sử dụng (2026-12-31):** 6/14 câu bắt buộc vẫn bị gợi ý sai, nên theo mục 5.2 của PLAN_V2 hệ thống chỉ được giới thiệu là gợi ý cho nhân viên xem lại. Không sửa luật theo 60 câu này. Nếu sửa thì phải viết bộ mới.

**Rút gọn lượt đo (2026-12-31):** từ 8 xuống 3 mức tải (32 yêu cầu đồng thời, 50 req/s, 400 req/s), theo lựa chọn của chủ dự án vì máy là laptop dùng hằng ngày. Giữ nguyên 6 cấu hình, 15 s làm nóng, 60 s × 3 lượt xen kẽ. Chưa quét tới mức bão hòa theo tốc độ gửi cố định, nên không công bố mức tải bền vững cao nhất.

**Chốt model (2026-12-31, trước khi chấm test):** chọn `small96` INT8, seed 42. Hai lượt đo chính thức `20261230T200303Z-release` (`ce`) và `20261230T205005Z-release` (`small96`), không có yêu cầu lỗi. Ở 32 yêu cầu đồng thời, số phản hồi mỗi giây (trung vị, khoảng của 3 lượt):

| Cấu hình | Phản hồi/giây | p95 | RAM toàn stack | Bundle |
|---|---:|---:|---:|---:|
| `ce` FP32 | 1.277 (1.264–1.278) | 30,6 ms | 75,0 MB | 4.452.159 byte |
| `ce` INT8 | 1.417 (1.415–1.425) | 27,8 ms | 63,4 MB | 1.278.425 byte |
| `small96` FP32 | 1.310 (1.300–1.317) | 29,7 ms | 70,8 MB | 3.393.605 byte |
| `small96` INT8 | 1.438 (1.424–1.442) | 27,5 ms | 62,8 MB | 1.013.694 byte |

Ở mức tải này, hai bản INT8 nhanh hơn hai bản FP32, khoảng đo không chồng lấn. Giữa hai bản INT8 khoảng đo chồng lấn rất ít, nên theo mục 4 lấy bản nhỏ hơn. API gửi từng câu một nên route không phụ thuộc cách ghép batch. Hai model được đo ở hai lượt liền nhau, không xen kẽ, nên chênh lệch nhỏ giữa chúng không chắc chắn.

Khóa: bundle `6ce38285f34512f8fb58e5587d7e48f7512755b6e076f85b1fe81c1a805e0c2b`, ngưỡng 0,64766. Đối chứng `ce` FP32: bundle `6a1eb7abefa12b61f7f270008b1a8e88e8f2e2ea5183092476fbd2bc7da52818`, ngưỡng 0,61005.

## V2

Kế hoạch ở [PLAN_V2.md](PLAN_V2.md). Chủ dự án duyệt ngày 2026-12-31. Mỗi phần là một nhánh và một pull request, agent kia hoặc Lead review, Lead gộp khi test và CI đạt. Không thay bộ tạo tải bằng k6 vì bộ hiện tại đã được tính lại từ mẫu thô. Không làm shadow traffic và hiệu chỉnh xác suất.

| ID | Việc | Nhánh | Người làm | Người review | Phụ thuộc | Trạng thái và bằng chứng |
|---|---|---|---|---|---|---|
| V2-A1 | 60 câu khó viết riêng để kiểm tra | `v2/hard-cases`, PR #4 | Gemini | Lead | – | VERIFIED. SHA-256 khóa trước khi có luật, 0 câu trùng train và dev. Với luật: `ce` FP32 đúng hướng 40/60, `small96` FP32 42/60, cả hai chuyển đúng 8/14 câu bắt buộc |
| V2-A2 | Chuyển câu phủ định và câu hai yêu cầu cho nhân viên, metric phân bố điểm và tài nguyên | `v2/review-guard`, PR #3 | Codex, Lead sửa cách chọn ngưỡng | Lead | V2-D | VERIFIED. Luật khóa ở `d928f4f` trước khi chấm 60 câu khó. Khớp 61/1.379 câu dev. Câu dài cố ý mất nhiều nhất 4,7 ms |
| V2-B | Tải đột biến và chạy dài | `v2/stress`, PR #8 | Codex, bản đầu của Gemini bị bỏ | Lead, Gemini | – | VERIFIED. Đo trên bản được chọn: 50 → 250 yêu cầu/giây trả lời hết, 400 → 2.000 trả lời khoảng một nửa, từ chối phần lớn còn lại bằng 429, bộ tạo tải bỏ 66–129 câu, ổn định lại sau 1–6 giây, 20 phút ở 50 yêu cầu/giây thành công 60.000/60.000 |
| V2-C | Prometheus và Grafana | `v2/monitoring` PR #2, `v2/dashboard` PR #5 | Gemini, Lead | Lead | – | VERIFIED. Bài chạy thật với Triton và ORT đạt, 12 biểu đồ có dữ liệu, đã mở Grafana xem |
| V2-D | Phục vụ model thứ hai khác kích thước | `v2/second-model`, PR #1 | Codex | Lead | – | VERIFIED. Model tổng hợp 64 → 3 chạy qua ORT trong test, và Lead chạy tay qua API cùng Triton thật trong Docker ngày 2026-12-31: `top_k=5` trả 3 nhãn đúng thứ tự, Triton đếm 2 lần suy luận, câu không có từ nào quen thì chuyển nhân viên |
| V2-E | Cổng phát hành PASS/FAIL/INCONCLUSIVE, quét Trivy | `v2/release-gate`, PR #6. Sửa lỗi sau review ở PR #7 và #9 | Codex, Lead | Gemini | V2-A2 | VERIFIED. Chạy trên bản được chọn: 10/11 kiểm tra đạt. Nhóm câu bắt buộc chuyển nhân viên chỉ đúng 8/14 nên phạm vi là `staff_review`. Gate không chống được người cố ý sửa file bằng chứng trên máy |
| V2-F | Đo chính thức, chọn model, chấm test, `docs/RESULTS.md`, chốt tài liệu | `v2/results`, PR #10 | Lead | Codex và Gemini | tất cả | VERIFIED. Codex đối chiếu 1.104 con số với file gốc: 2 lỗi làm tròn và vài câu nói quá bằng chứng, đã sửa. Gemini làm theo README trên bản sao sạch, thư mục có dấu cách và `&`: 403 test đạt, 10 bỏ qua, `demo` từ đầu 32 giây, phát hành, quay lui và Docker ORT đều đạt, hai file ONNX trùng hash với bản chính. `release-delivery` đạt trên GitHub ở `4ae8c6c`. Lead chạy tiếp trên bản sao đó: diễn tập phát hành và phục hồi với Triton thật, 20 test đạt, và một lượt đo thăm dò 8 mức tải của ORT INT8 và Triton, 0 lỗi. Phần giám sát chưa chạy lại trên bản sao sạch |
