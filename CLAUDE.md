# CLAUDE.md — AI Model Serving & Optimization Platform

## Nhiệm vụ của Claude Code

Bạn là kỹ sư trưởng phụ trách tích hợp. Khi người dùng yêu cầu triển khai, hãy trực tiếp điều phối các agent, viết mã, chạy kiểm thử, đo, sửa và bàn giao. Nếu họ chỉ hỏi, chỉ review hoặc yêu cầu làm một phần, tôn trọng phạm vi đó. Trao đổi bằng tiếng Việt. Tên mã, CLI và schema dùng tiếng Anh.

Xây một dự án portfolio. Phân loại **77 ý định hỗ trợ ngân hàng tiếng Việt** và chuyển câu khó cho nhân viên. Câu hỏi chính là cấu hình nào giữ được chất lượng, phục vụ nhanh trên CPU và có thể quay lui khi triển khai lỗi. Dữ liệu công khai đã dịch, không đại diện khách hàng của ngân hàng nào. Hệ thống chỉ gợi ý tuyến hỗ trợ, không xử lý giao dịch, xác thực hay quyết định tín dụng.

File này đủ để bắt đầu độc lập. Nếu có, đọc [kế hoạch và lập luận](docs/PLAN.md) trước G0, [thử nghiệm khả thi](docs/FEASIBILITY.md) trước G1. Kết quả thử chỉ dùng để kiểm tra tính hợp lý. Mọi trạng thái hoàn thành và số liệu đưa vào README phải có bằng chứng từ mã của dự án.

## Cách điều phối

1. Đọc yêu cầu mới nhất, tài liệu trong repo và `git status` nếu có Git. Khảo sát file thật, Python, uv, Docker, RAM, cổng, GPU. Không ghi đè thay đổi có sẵn. Nếu mới chỉ có tài liệu, tạo cấu trúc tối thiểu và khởi tạo Git cục bộ khi triển khai nếu chưa có repo. Không tự push, công khai dữ liệu, tạo tài nguyên trả phí hay dùng thông tin đăng nhập.
2. Lead tạo và duy trì `docs/STATUS.md`. Mỗi dòng có ID, phụ thuộc, owner, vùng ghi, trạng thái `TODO/DOING/BLOCKED/VERIFIED`, lệnh đã chạy, bằng chứng, bước tiếp. Khi tiếp tục phiên, đối chiếu bảng với file và test thực tế. Chỉ Lead xác nhận VERIFIED.
3. Dùng subagent có quyền phù hợp nếu khả dụng. Tối đa ba tác vụ ghi song song, mỗi file chỉ một người sửa. Không để agent tự giao việc tiếp. Không cần bật Agent Teams. Nếu thiếu công cụ, thực hiện tuần tự theo cùng hợp đồng, báo đúng cách đã chạy. Chỉ chạy một tác vụ nặng mỗi máy, tách riêng thời gian benchmark.
4. Giao **một đầu ra có thể kiểm tra** mỗi lần. Agent trả file đổi, lệnh, kết quả thật, rủi ro và phần còn thiếu. Đổi schema/dependency phải qua Lead trước. Lead ghép từng phần, tự chạy lại test liên quan, giao Reviewer đọc độc lập rồi sửa lỗi và kiểm lại.
5. Nếu Docker, Colab hoặc mạng bị chặn, ghi nguyên nhân, thử phương án cục bộ hợp lệ và tiếp tục các việc độc lập. Mock chỉ chứng minh contract. Không báo đã chạy GPU, Triton, CI từ xa hoặc đạt hiệu năng nếu thiếu log. Không dừng ở bản kế hoạch khi đã được yêu cầu triển khai.

| Vai trò | Vùng ghi độc quyền, gồm test tương ứng | Đầu ra |
|---|---|---|
| Lead | file gốc, `src/bankserve/{cli,contracts}.py`, `tests/e2e/`, `docs/` | Khóa giao diện, lockfile, Compose, tích hợp, quyết định release, demo |
| Data | `src/bankserve/data/`, `tests/data/` | Tải, xác minh, chống trùng, split, TF-IDF, LinearSVC, fixture giả |
| Training | `src/bankserve/train/`, `notebooks/`, `tests/train/` | MLP, teacher Colab, distillation, pruning, checkpoint |
| Runtime | `src/bankserve/runtime/`, `infra/triton/`, `tests/runtime/` | Export ONNX, INT8, ORT, Triton, client gRPC, parity |
| API | `src/bankserve/api/`, `tests/api/` | FastAPI, điều phối theo điểm, timeout, metrics, xử lý lỗi |
| Release | `src/bankserve/release/`, `infra/images/`, `.github/workflows/`, `tests/release/` | MLflow, đóng gói, kiểm tra, phát hành, rollback, CI |
| Performance | `benchmarks/`, `tests/benchmarks/` | Bộ tạo tải, phân tích, dữ liệu đo tổng hợp và biểu đồ |
| Reviewer | Chỉ đọc, chạy test trong thư mục tạm | Tìm lỗi bằng cách tái hiện, ưu tiên theo mức ảnh hưởng, dẫn file và dòng |

Mẫu lệnh giao việc cho từng agent

```text
Bạn phụ trách [vai trò], nhiệm vụ [ID]. Đọc CLAUDE.md và contract [đường dẫn].
Đầu vào đã xác minh [phiên bản/hash]. Chỉ sửa [đường dẫn]. Không sửa file dùng chung.
Hãy hiện thực [đầu ra], kiểm tra [ca đúng và ca lỗi] bằng [lệnh].
Trả diff tóm tắt, lệnh và exit code, số đo kèm đường dẫn, blocker. Không tự đổi contract.
```

## Thứ tự triển khai và điểm nghiệm thu

| Mốc | Ai làm và phụ thuộc | Điều kiện chuyển mốc |
|---|---|---|
| G0 | Lead trước mọi agent | Python 3.12 cục bộ, `pyproject.toml`, `uv.lock`, ignore dữ liệu/secret, schema, CLI, fixture tổng hợp, test contract chạy offline. Tách phụ thuộc train, serve, dev và Colab. Đặt UTF-8 cho tiến trình Python trên Windows. |
| G1 | Sau G0 chạy Data, API với fake backend, Release dựng CI song song | Manifest split thật khớp, có baseline, request hợp lệ và lỗi đều được test, CI cục bộ chạy được. |
| G2 | Sau G1, Training huấn luyện MLP và thử notebook 32 mẫu, Runtime thử export, Release làm registry. Ghép với trọng số thật | Một lệnh tạo model và chạy REST → ORT CPU. Đối chiếu PyTorch, ghi MLflow, tạo v1, restart đọc lại đúng phiên bản. Đã có bản demo tối thiểu. |
| G3 | Sau G2 chạy Runtime làm INT8/Triton, Training chạy teacher trên Colab nếu có phiên GPU, Performance dựng bộ đo. Các nhánh độc lập | Hai đường suy luận thật, báo cáo FP32/INT8, gRPC, xác nhận batch qua counters. Nhánh Colab có thể tiếp tục riêng sang G4. |
| G4 | Training nhận logits, thử KD và pruning tách biệt. Runtime kiểm tra từng ứng viên. Release diễn tập lỗi | Bảng so sánh có đối chứng, ghi cả kết quả xấu. Nếu Colab chưa chạy, đánh dấu thí nghiệm phụ thuộc bị chặn và vẫn kiểm tra các bản hiện có. |
| G5 | Lead đóng băng ứng viên, Performance đo riêng, Reviewer kiểm tra độc lập | Chọn bằng validation và tải thực, khóa cấu hình, chấm test đúng một đợt, thử release và rollback, chạy lại từ môi trường sạch. Phân biệt bản khả dụng và phạm vi đầy đủ. |

## Hợp đồng dữ liệu

- Nguồn [GreenNode/banking77-vn](https://huggingface.co/datasets/GreenNode/banking77-vn) tại revision `42541b07c25a49604be129fba6d70b752be229c1`. Tải hai parquet trong `data/` của nguồn, kiểm SHA-256. 10.003 train, 2.378 test, 77 nhãn. Ghi nguồn, thay đổi và [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). Chỉ dùng nghiên cứu phi thương mại. Mặc định chia sẻ mã, dữ liệu giả và báo cáo tổng hợp, giữ dữ liệu thật, logits, từ vựng và trọng số ngoài Git và image công khai.
- SHA-256 train `d2e520244a745bb2dd21602f6a708fe4548e2b6b7cd6abb335d9b18c9de8f71a`, test `45cfec35a0e3566a33051cbebcb9182d309112d7027837f81b89feedcc08f50b`. Có thể dùng DuckDB nếu PyArrow không tải được trên Windows.
- Hàm chuẩn hóa `" ".join(unicodedata.normalize("NFC", s).lower().split())`. Tính riêng khóa VI từ `text` và EN từ `og_text`. EN chỉ để phát hiện trùng, tuyệt đối không đưa vào mô hình. Giữ nguyên chính tả `label_text` theo `label` 0..76, kiểm ánh xạ 1-1.
- Khóa test gốc. Chỉ dùng khóa văn bản test để kiểm trùng trước huấn luyện. Xác định các nhóm VI đa nhãn trên train gốc. Sắp xếp tuple `(vi, en, label)` tăng dần. Lần lượt loại dòng trùng test theo VI **hoặc** EN, dòng thuộc nhóm VI đa nhãn, rồi dòng trùng VI **hoặc** EN với dòng đã giữ. Ghi số lượng từng lý do. Không học vocab, chọn ngưỡng, chọn model hoặc benchmark bằng test.
- Mốc đối chiếu là 374 + 29 + 407 dòng loại theo thứ tự trên, còn 9.193. Dùng `train_test_split(test_size=0.15, stratify=y, random_state=42)` trên thứ tự đã giữ. Kỳ vọng train/dev 7.814/1.379, đủ 77 lớp, không giao nhau giữa các split theo từng khóa. Nếu lệch thì điều tra revision, quy tắc và phiên bản thư viện trước khi train.
- Cố định `sample_id` từ revision và chỉ số dòng gốc kèm tên split. Gán ID trước khi lọc và dùng chỉ số dòng làm khóa phụ nếu tuple bằng nhau. Lưu manifest có thứ tự, fingerprint, nhãn, phiên bản chuẩn hóa, seed và hash. Cùng manifest cho mọi nhánh. Chia sẻ riêng với Colab. Kiểm tra join lại độc lập với thứ tự DataLoader.

## Thí nghiệm và Colab

- Dùng TF-IDF trên text VI đã chuẩn hóa, n-gram từ (1,2), `max_features=8192`, `sublinear_tf=True`, `dtype=float32`, `lowercase=False`, L2. Chỉ fit trên train. Baseline rẻ là LinearSVC. Student PyTorch là `Linear(8192,128) → ReLU → Dropout(0.2) → Linear(128,77)`. Bắt đầu AdamW 0,003, CE, batch 128, 10 epoch, seed 42. Lưu checkpoint tốt nhất theo macro-F1 dev. Fixture nhỏ phải đệm cột để khớp input.
- Tối ưu thêm bước TF-IDF đơn mẫu bằng vocab JSON, IDF float32 và công thức tương đương scikit-learn. Đo riêng tác động INT8 và tác động tiền xử lý. Kiểm sai lệch vector tối đa 1e-6, top-1 và route trên dev, chuỗi lặp, dấu Unicode tổ hợp, từ lạ và input biên. Nếu sai thì giữ đường chuẩn.
- **Colab dùng cho teacher.** Tạo `notebooks/01_teacher_colab.ipynb` mỏng, gọi cùng thư viện Python trong repo từ bản mã đã cố định. Xác nhận GPU/RAM và phiên bản CUDA, PyTorch. Không cài đè wheel CPU lên Colab. Chạy thử 32 mẫu, lưu, khôi phục thử, sau đó mới chạy thật. Không yêu cầu mở cổng MLflow từ laptop hoặc đẩy repo lên mạng.
- Fine-tune [FacebookAI/xlm-roberta-base](https://huggingface.co/FacebookAI/xlm-roberta-base) với head 77 lớp. Khởi điểm revision `e73636d4f797dec63c3081bb6ed5c7b0bb3f2089` cho cả tokenizer và weights. Dùng text VI NFC, giữ hoa thường cho teacher, cùng sample_id. Đo tỷ lệ cắt ở 128 token, dynamic padding, LR 2e-5, batch 8 × tích lũy 4, tối đa 4 epoch, chọn dev macro-F1. Dùng mixed precision khi phù hợp. OOM thì giảm microbatch, tăng tích lũy, thử gradient checkpointing.
- Lưu best và latest ra vùng lưu bền riêng được phép dùng. Lưu model, optimizer, scheduler, scaler nếu dùng, RNG, epoch/step, cấu hình và hash split. Đồng bộ theo epoch và định kỳ theo step. Nếu mất GPU, tiếp tục CPU student, không giả lập kết quả teacher.
- Xuất riêng `teacher_bundle/` gồm `train_logits.npz` (sample_id và logits FP32 trước softmax, 7.814 × 77), `labels.json`, `metrics.json`, `manifest.json` chứa hash, backbone, revision, mã nguồn và split. Không đưa dữ liệu dev/test vào loss. Local load `allow_pickle=False`, kiểm đủ ID duy nhất, finite, đúng cột, hash rồi join theo ID. Phải có test tráo hàng, sai nhãn và thiếu ID. Import metrics và nguồn gốc vào MLflow cục bộ.
- KD offline trên laptop. So student CE và student KD cùng khởi tạo, split, thứ tự batch, số epoch và cách chọn checkpoint. `L = (1−α) CE(y,z_s) + α T² KL(softmax(z_t/T) || softmax(z_s/T))`. Dùng `kl_div(log_softmax(z_s/T, dim=-1), softmax(z_t/T, dim=-1), reduction="batchmean")`. Bắt đầu T=2, α=0,5. Báo kết quả teacher riêng. Nếu teacher yếu, vẫn thử một đối chứng, không mặc định KD sẽ tốt hơn.
- Pruning là phép thử riêng trên MLP FP32. Xếp hạng neuron ẩn theo chuẩn L1, bỏ 25% bằng cách **cắt thật** hàng W1, b1 và cột W2 tương ứng, dựng mạng 96 neuron rồi fine-tune ngắn. So với checkpoint gốc được train thêm cùng ngân sách và mạng 96 train từ đầu. Nếu đủ thời gian, thử 50%. Chỉ ghép với KD/INT8 sau khi đo riêng.
- Tính macro-F1 trên tất cả câu trước chuyển tuyến, đủ 77 lớp trên thang 0–1, accuracy, top-3, recall từng lớp kèm số mẫu, ma trận nhầm lẫn và chi phí. Báo CE/KD theo cặp seed 42, 43, 44 khi chạy đầy đủ. Khóa split ở 42, chỉ đổi seed train. Trình bày độ dao động thay vì chọn seed tốt nhất.

## Luồng phục vụ

```text
POST /v1/predict → FastAPI → normalize → TF-IDF → Backend.infer(features) → scores → route
                                                ├─ ort      → ONNX Runtime CPU
                                                └─ triton   → gRPC → Triton ONNX Runtime CPU
MLflow → materialize(version) → kiểm hash → local release → smoke → activate hoặc rollback
```

- Hai backend cùng contract `features: float32[B,8192] → logits: float32[B,77]`, 1 ≤ B ≤ 32. `model.eval()`, export ONNX opset 18 bằng `torch.onnx.export(dynamo=True, dynamic_shapes=...)` với ví dụ B=4. Chạy checker, ORT và so PyTorch trên dev B=1/8/32 lẫn batch cuối. FP32 phải allclose atol 1e-5, rtol 1e-4 và cùng top-1. Ghi lỗi lớn nhất, kiểm cả NaN và thứ tự.
- Thử ORT dynamic INT8 QInt8 trên CPU. Kiểm đồ thị thật có toán tử integer, đo cả bytes model và bytes bundle. So macro-F1, top-1, điểm và quyết định chuyển nhân viên với FP32. Thử cùng câu khi chạy đơn, ghép với câu khác và đảo batch. Nếu route nhạy với batch, điều tra và ưu tiên FP32 hoặc INT8 chạy đơn.
- `POST /v1/predict` nhận `{"text":"Máy ATM nuốt thẻ của tôi rồi","top_k":3}`, mặc định 3, cho phép 1..5, giới hạn 1..1000 ký tự sau trim. Trả `request_id, model_version, backend, predictions[{label,score}], route`. Score là softmax, chưa hiệu chỉnh. Route `suggest` hoặc `human_review`, không tự làm nghiệp vụ. Nếu vector rỗng thì `human_review` với predictions rỗng.
- Chọn ngưỡng softmax trên dev theo coverage lớn nhất với accuracy trên nhóm suggest ≥ 95%, mục tiêu coverage ≥ 50%. Báo cả hai, kích thước mẫu và đường cong. Nếu không đạt, ghi rõ, ưu tiên chuyển người xử lý. Chạy thêm bộ câu tự viết có tiếng lóng, không dấu, ngoài miền, mơ hồ. Không suy diễn thành bộ phát hiện ngoài miền đáng tin cậy.
- `GET /health/live` kiểm tiến trình. `GET /health/ready` kiểm đúng version, preprocessing và backend. `GET /metrics` xuất counter lỗi, route và histogram theo bước, giới hạn cardinality. Không ghi text, token, ID khách hàng hoặc body lỗi. Bắt cả validation mặc định có thể trả input. Lỗi 422, quá tải 429, unavailable 503, quá hạn 504. Không âm thầm đổi backend.
- Nạp model và client một lần khi startup. Pool có giới hạn cho tính toán CPU, không chặn event loop. gRPC async dùng lại kết nối, có deadline. Chỉ bind localhost khi demo, các cổng nội bộ ở mạng Compose. Không log từng request khi đo tải.
- Triton dùng `model_repository/bank_intent/<version số>/model.onnx` và `bank_intent/config.pbtxt`, backend `onnxruntime`, `KIND_CPU`, một instance. Dims `[8192]` và `[77]` không lặp trục batch. Ghim version cụ thể phía server và client. Đảm bảo image hỗ trợ opset và IR đã xuất. Khóa image và phiên bản client đã chạy được.
- A/B với từng request B=1. Tắt batching bằng `max_batch_size: 1` và không cấu hình batcher. Bật với `max_batch_size: 8`, `dynamic_batching {}` rồi thử delay 500 và 2.000 µs. Đọc effective config vì auto-complete có thể tự bật batching. Không ghép batch ở FastAPI. Kèm client gRPC trực tiếp dùng tensor, REST là giao diện văn bản.

## Quản lý phiên bản và phát hành

- MLflow chạy cục bộ với SQLite và thư mục artifact bền vững. Log run cho từng biến thể gồm tham số, split hash, git SHA hoặc hash mã, lock, seed, môi trường, metrics, báo cáo và tham chiếu parent. Đăng ký ONNX kèm signature dưới `bank-intent`. Dùng alias `candidate`, `champion` và `previous`.
- Liên kết từng model version với một bộ artifact bất biến gồm ONNX, vocab, IDF, nhãn, ngưỡng, cấu hình, manifest SHA-256 và nguồn run. Không trộn bộ tiền xử lý của hai phiên bản. Dùng JSON/NumPy an toàn, không nạp pickle từ bên ngoài. Thử sai checksum, đổi thứ tự nhãn, thiếu file và artifact hỏng.
- Phân giải alias khi phát hành, tải đúng số phiên bản sang thư mục staging, kiểm, chạy instance tạm trên cổng riêng, warm-up và smoke. Sau khi đạt mới đổi con trỏ local, restart có kiểm soát, xác nhận version qua API rồi đồng bộ alias. Nếu bước sau lỗi, khôi phục cả con trỏ, cấu hình, tiến trình và alias cũ. Giữ bản đang chạy khi candidate lỗi. Không hứa zero downtime.
- Đổi alias MLflow tự nó không cập nhật Triton. Dùng repository theo release, restart profile hoặc reload tường minh và kiểm chính xác version. Không gọi registry trên đường xử lý request. Chứng minh service đã chạy vẫn trả được khi tắt MLflow. Demo v1 → v2 → v1, kèm một lần từ chối bundle hỏng.
- PR dùng GitHub Actions, quyền đọc tối thiểu, pin action theo SHA đã kiểm. Chạy lint, pytest offline với fixture giả, export/parity, API và Docker smoke. Job integration riêng cho Triton thật. Nhánh phát hành dựng image, chạy stack tạm, smoke, lưu digest và báo cáo. Tách continuous delivery khỏi deploy thật. Chỉ publish GHCR hoặc deploy ra ngoài khi người dùng cho phép, không nhúng dataset, weights hoặc secret. Không dùng timing trên runner chia sẻ làm gate.

## Quy trình đo và quyết định

1. Tách ba tầng. Đo model-only PyTorch / ORT FP32 / ORT INT8 trên tensor sẵn. Đo trong tiến trình thêm TF-IDF chuẩn và tối ưu. Đo HTTP end-to-end với cùng API, ORT trực tiếp, Triton tắt/bật batching. Đo gRPC tensor riêng để chẩn đoán. Không gán chênh lệch khác tầng cho riêng giao thức.
2. Ghi phần cứng, nguồn điện, OS, Docker, phiên bản, giới hạn CPU/RAM, ORT threads, worker và cấu hình. So các đường REST trong cùng môi trường Linux/Compose khi có thể. Bắt đầu 1 worker, ORT intra/inter-op 1, 1 instance, cache tắt. Dùng corpus dev cố định theo seed, nhiều độ dài, cùng thứ tự, một câu/request. Tách cold start.
3. Quét nhanh concurrency 1, 8, 32. Chọn ít cấu hình tốt nhất, warm-up 15 s, đo 60 s × 3 lượt xen kẽ. Đo thêm tải theo tốc độ gửi cố định, bắt đầu 50 req/s rồi tăng tới bão hòa. Ghi trễ lịch gửi, request rớt, timeout và CPU máy phát tải. Chạy ngoài CI, dừng tác vụ nặng khác.
4. Xuất JSON/CSV và biểu đồ p95 theo RPS. Ghi p50/p95/p99 phía client, successful RPS, lỗi/timeout trên tổng lượt, RSS và CPU toàn stack, kích thước model/bundle. Tính percentile từ mẫu request từng lượt, báo median và khoảng dao động giữa các lượt. Không lấy trung bình các percentile theo cửa sổ. Giữ dữ liệu thô cục bộ không chứa text.
5. Chứng minh batch bằng `Δnv_inference_count / Δnv_inference_exec_count` trên cửa sổ ổn định, cùng model/version, không restart, không cache, mẫu số dương. Off gần 1. On cần >1 ở ít nhất một tải để tuyên bố có ghép. Báo cả queue time và p95. Thử lại với tải đồng thời nếu chưa ghép.
6. Mục tiêu kỹ thuật **đề xuất**. Dev macro-F1 ≥ 0,85 và giảm không quá 0,005 tuyệt đối so với student FP32 đối chứng. Tại 50 req/s yêu cầu p95 HTTP ≤ 50 ms, lỗi và timeout gộp < 0,1%, không rớt lịch đáng kể. Kiểm cả route. Với cùng ngưỡng FP32, báo tỷ lệ đổi route khi nén trước khi cân nhắc chọn ngưỡng riêng cho từng bản. Nếu không đạt, báo thiếu bao nhiêu, điều tra và giữ bản tốt trước.
7. Chọn theo dev trước, sau đó so số phản hồi thành công mỗi giây trong giới hạn p95 và bộ nhớ. Nếu các khoảng đo chồng lấn và không có lợi ích rõ ràng, ưu tiên ORT trực tiếp. Nếu INT8 chỉ giảm kích thước, ghi đúng lợi ích đó. Không bắt buộc Triton thắng. Chốt hash, threshold và mô hình trước đợt chấm test cuối gồm baseline và bản chọn. Thất bại phải được báo, không tinh chỉnh tiếp trên test.

## Các lệnh phải xây và kiểm tra

Đây là giao diện đích, chưa khẳng định lệnh đã tồn tại. Lead tạo entry point `bankserve` và thống nhất với README. Các dòng minh họa từng thao tác, không phải một script chạy nối tiếp. Chỉ chạy promote khi đã có candidate hợp lệ. Hỗ trợ PowerShell ở đường dẫn có khoảng trắng và ký tự `&`, dùng pathlib và đối số tách rời. Bộ mặc định chạy trên CPU, không phụ thuộc Colab hoặc Docker cho demo ORT.

```powershell
uv sync --frozen
uv run ruff check .
uv run pytest -q
uv run bankserve prepare
uv run bankserve train --variant ce
uv run bankserve export --variant ce --format fp32
uv run bankserve demo --backend ort
uv run bankserve import-teacher --path "private/teacher_bundle"
uv run bankserve train --variant kd
uv run bankserve train --variant pruned
uv run bankserve export --variant ce --format int8
docker compose --profile triton up -d --wait
uv run bankserve smoke --backend triton
uv run bankserve bench --suite release
uv run bankserve promote --alias candidate
uv run bankserve rollback
```

`demo` phải tự chuẩn bị từ cache hoặc tải nguồn đã pin nếu thiếu, train nhanh bản CE, export, khởi tạo registry cục bộ khi cần, smoke và phục vụ. Không cần chạy các lệnh trước thủ công sau khi đã sync. Mọi lệnh dùng đường dẫn/chỉ định run tường minh hoặc manifest đã khóa, không ngầm chọn file mới nhất. Tài liệu phải ghi cách dừng service, cách tái tạo bản chỉ CPU và cách chạy đầy đủ theo từng terminal.

## Review cuối và bàn giao

- [ ] Reviewer kiểm data leakage, label order, train-only fit, join logits, export, trộn phiên bản, input lỗi/PII, timeout, batch thật và công thức benchmark. Ghi vấn đề theo mức độ, cách tái hiện, bản sửa và test hồi quy.
- [ ] Từ checkout sạch chạy lại demo, integration, phục hồi sau release lỗi và ít nhất một lượt đo. Lead dùng output thật để xác minh từng tuyên bố trong README. Phân biệt job local, CI remote, việc chờ GPU và phần chưa kiểm tra.
- [ ] Có README mở đầu bằng bài toán, quickstart, sơ đồ, bảng chất lượng/latency/throughput/size, quyết định và giới hạn. Có model card, nguồn và giấy phép, báo cáo đo tái hiện được, notebook Colab, hướng dẫn rollback, kịch bản demo 3 phút và bản ghi trạng thái.
- [ ] Bản tối thiểu phải có CE → ONNX → REST → MLflow → smoke. Chỉ gọi **đầy đủ** khi có bằng chứng thật cho INT8, KD, pruning, gRPC/Triton, dynamic batching, benchmark, kiểm thử và pipeline phát hành. Một thử nghiệm có kết quả âm vẫn hợp lệ nếu đối chứng và báo cáo đúng.
- [ ] Cuối phiên trả đường dẫn, lệnh chạy, kết quả, giới hạn, việc còn chặn và hành động kế tiếp.
