# Kế hoạch dự án AI Model Serving & Optimization Platform

**Rà soát ngày 30/12/2026**

**Nên làm.** Chọn một dịch vụ phân luồng hỗ trợ ngân hàng tiếng Việt làm bài toán xuyên suốt. Đặt câu hỏi có thể trả lời bằng số liệu. Khi lượng yêu cầu tăng, nên chạy ONNX trực tiếp hay qua Triton, và đổi từ FP32 sang INT8 có làm nhiều câu bị chuyển nhầm tuyến hơn không?

Đọc [CLAUDE.md](../CLAUDE.md) để giao việc cho Claude Code. Xem [thử nghiệm trên máy thật](FEASIBILITY.md) để kiểm tra dữ liệu, số đo và mã tái hiện. Thư mục ban đầu trống. Đây là thiết kế đã kiểm tra một phần bằng thử nghiệm, chưa phải dịch vụ hoàn chỉnh.

## 1. Phạm vi kỹ thuật

| Phần việc | Cách kiểm tra trực tiếp |
|---|---|
| Hiểu bài toán NLP ngân hàng | Xem hai câu dễ nhầm giữa chuyển khoản đang chờ và người nhận chưa nhận tiền, giải thích khi nào cần nhân viên xem lại |
| Làm mô hình và đọc kết quả | So LinearSVC, MLP và teacher, phân tích lớp ít mẫu, kiểm tra trùng train/test, đối chứng CE với KD |
| Thiết kế dịch vụ | Gửi cùng request qua REST, xem model version, theo dõi thời gian xử lý và kiểm thử gRPC nội bộ |
| Tối ưu có căn cứ | So kích thước, macro-F1, tỷ lệ chuyển nhân viên, p95 và RPS. Chỉ ra phần tốn thời gian nhất trước và sau tối ưu |
| Vận hành và kiểm thử | Tra model về đúng run, từ chối artifact lỗi, đổi phiên bản, rollback và chạy test từ môi trường sạch |

**Điểm quan trọng nhất** là cách chọn bản để triển khai. Nếu Triton tăng chi phí cho mô hình nhỏ ở tải thấp, hãy cho thấy mức tải nào bắt đầu có lợi hoặc vì sao giữ ORT. Một kết quả âm có đối chứng cũng trả lời được câu hỏi kỹ thuật.

## 2. Những gì đã kiểm tra trước khi chốt

Máy cục bộ có i5-11400H 6 nhân/12 luồng, RAM khoảng 16 GB, RTX 3050 Laptop 4 GB. Python 3.12, uv, Git và Claude Code có sẵn. Docker Desktop và WSL2 đã cài, Docker Engine đang dừng khi kiểm tra. PyTorch tại máy dùng CPU. Bạn có Colab để huấn luyện. Vì vậy, ưu tiên demo CPU chạy được kể cả khi Colab hết GPU. [Google Colab](https://research.google.com/colaboratory/faq.html) cho biết tài nguyên và thời gian phiên có thể thay đổi.

### Dữ liệu có một vấn đề đáng đưa vào báo cáo

[GreenNode/banking77-vn](https://huggingface.co/datasets/GreenNode/banking77-vn) có 77 nhãn. Bản tiếng Việt là bản dịch, có từ ngữ và sản phẩm khác với ngữ cảnh ngân hàng trong nước. Xem thêm [nghiên cứu gốc BANKING77](https://aclanthology.org/2020.nlp4convai-1.5/). Ghi công nguồn và thay đổi, tuân thủ [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). Không dùng dữ liệu khách hàng hay nhận diện thương hiệu ngân hàng trong demo.

- Sau khi chuẩn hóa Unicode, chữ thường và khoảng trắng, **287/2.378 dòng test** có nội dung tiếng Việt trùng với train. Có 255 câu trùng phân biệt. Còn có 19 nhóm câu train có nhiều nhãn.
- Giữ nguyên test, bỏ dòng train chồng lấn và xử lý xung đột trước khi tách validation. Kết quả là **7.814 train, 1.379 validation và 2.378 test**. Không học từ vựng trên tập validation. Xem [hướng dẫn về rò rỉ dữ liệu](https://scikit-learn.org/stable/common_pitfalls.html).
- Test chỉ được dùng để kiểm tra cấu trúc, tập nhãn và khóa trùng trong bước khảo sát. Chưa dùng test để chấm mô hình. Việc loại trùng thay đổi giao thức, nên không xếp hạng trực tiếp với nghiên cứu dùng split gốc.

### Thử nghiệm khả thi trên CPU

MLP PyTorch 10 epoch đạt macro-F1 validation **0,878118**, rất gần LinearSVC **0,877829**. ONNX FP32 và INT8 cùng top-1 với PyTorch trên cả 1.379 câu ở các batch đã kiểm tra của checkpoint này. File ONNX giảm từ 4.239.023 xuống 1.063.617 byte, khoảng **74,9%**. Dung lượng này chưa gồm từ vựng và cấu hình.

| Đo trong cùng tiến trình, batch 1 | FP32 p50 | INT8 p50 |
|---|---:|---:|
| Có sẵn tensor, chạy ORT và argmax | 102,0 µs | 36,1 µs |
| Từ câu đã chuẩn hóa qua TF-IDF scikit-learn | 499,8 µs | 385,5 µs |
| Từ câu đã chuẩn hóa qua TF-IDF tối ưu đơn mẫu | 157,9 µs | 83,8 µs |

Đây là trung vị của ba lượt đo ở lần chạy tham chiếu. Chỉ đổi FP32 sang INT8 trong luồng scikit-learn giúp p50 giảm khoảng 23%. Giữ INT8 và tối ưu TF-IDF giúp p50 giảm thêm khoảng 78%. **Chưa đo HTTP, gRPC, throughput hoặc Triton.** Không lấy nghịch đảo các con số này để công bố RPS.

Kết quả này đủ để chọn hướng nghiên cứu. MLP chưa chứng minh được lợi thế phân loại rõ rệt so với LinearSVC. Lý do giữ MLP là có thể dùng cùng một mô hình cho cả export, INT8, pruning và distillation, từ đó so sánh từng thay đổi. Khi chạy đầy đủ cần đo cả LinearSVC làm đối chứng chi phí.

## 3. Phạm vi hợp lý nhất

| Ưu tiên | Hạng mục | Bằng chứng để đóng việc |
|---|---|---|
| P0 | PyTorch, TF-IDF, ONNX, REST | Từ thư mục sạch đến một dự đoán qua HTTP trên CPU. Bộ test chỉ ra nếu nhãn, tiền xử lý hoặc tensor bị đổi |
| P0 | MLflow Tracking và Registry | Run, version, hash, alias, chuyển phiên bản và phục hồi lại được phiên bản cũ |
| P0 | INT8 và benchmark | Số đo FP32/INT8 cùng điều kiện. Giải thích chênh lệch giữa model-only và toàn API |
| P0 | Docker, automated tests và CI | Fixture giả, test offline, kiểm thử lỗi, build và smoke trong container |
| P1 | Triton, gRPC và dynamic batching | Có client gRPC gọi thật, biểu đồ p95/RPS, batch thực tế và queue time ở ít nhất ba mức tải |
| P1 | Colab và knowledge distillation | Teacher có checkpoint khôi phục được, so CE/KD trên đúng mẫu, cùng kiến trúc student và ngân sách |
| P1 | Continuous delivery | Workflow tạo ứng viên, kiểm thử trong môi trường tạm, xuất báo cáo và hướng dẫn phát hành có thể quay lui |
| P2 | Structured pruning | Giảm thật kích thước lớp ẩn, có đối chứng mạng nhỏ train từ đầu và số liệu sau fine-tune |

G2 cuối tuần 2 đủ cho demo luồng cơ bản. P0 có thêm INT8, Docker và benchmark, dự kiến trong tuần 3. Mục tiêu đầy đủ gồm P0, P1 và P2. Nếu phải cắt, cắt thử nghiệm mức pruning thứ hai, giao diện riêng và các biến thể mô hình trước. Tránh thêm Kubernetes, Kafka, cơ sở dữ liệu giao dịch hoặc chatbot. MLflow UI, OpenAPI và một biểu đồ tải đã đủ cho phần trình bày.

### Kiến trúc được chọn

```mermaid
flowchart TB
    D["Banking77-VN · split đã khóa"] --> L["Laptop · TF-IDF và student PyTorch"]
    D --> C["Colab GPU · XLM-R teacher"]
    C -->|logits train theo sample_id| L
    L --> E["ONNX FP32 và INT8"]
    E --> M["MLflow · run và model version"]
    M --> R["Kiểm tra và đóng gói release"]
    R -.->|model và preprocessing| O["ONNX Runtime CPU"]
    R -.->|model_repository| T["Triton CPU"]
    R -.->|vocab, nhãn, ngưỡng| A["FastAPI · tiền xử lý"]
    U["Yêu cầu tiếng Việt"] -->|REST| A
    A -->|backend ort| O
    A -->|gRPC nội bộ| T
    O --> P["Điểm, nhãn và chuyển tuyến"]
    T --> P
```

Hai nhánh là hai cấu hình thay thế cho cùng API. Mỗi request chỉ gọi một backend. Trong nhánh Triton, đặc trưng FP32 8.192 chiều cần 32 KiB cho mỗi câu trước khi tính phần đóng gói. RPC có thể tốn hơn phép tính của MLP. Đó là lý do phải giữ cả đường ORT trực tiếp và thí nghiệm đo gRPC riêng.

### Colab đảm nhiệm việc gì?

Dùng [XLM-R base](https://huggingface.co/FacebookAI/xlm-roberta-base) làm teacher có ngữ cảnh. Model hỗ trợ tiếng Việt và cho phép bắt đầu với tokenizer đi kèm. Chọn model này để giảm thêm một bước phụ thuộc tách từ riêng như khi dùng [PhoBERT](https://github.com/VinAIResearch/PhoBERT). Đây là giả thuyết cần kiểm tra trên validation.

1. **Laptop** chuẩn bị split duy nhất và gói mã nguồn có hash. Ghi chỉ số dòng từ parquet gốc trước khi sắp xếp. Gửi manifest riêng cho Colab. Không tái chia dữ liệu trong notebook.
2. **Colab** cấp GPU khi có, chạy 32 mẫu để thử cả lưu và resume. Bắt đầu batch 8, tích lũy 4, ngưỡng 128 token, tối đa 4 epoch. Lưu best và latest trên vùng lưu bền riêng. Đo VRAM thực tế rồi điều chỉnh. Xem [Hugging Face Trainer](https://huggingface.co/docs/transformers/en/main_classes/trainer).
3. **Bàn giao** 7.814 × 77 logits FP32 riêng cho train, xấp xỉ 2,3 MiB trước nén, kèm ID, nhãn, metric và hash. Không cần giữ GPU online khi student học. Từ chối bundle nếu sai nhãn, thiếu ID, dư ID hoặc khác split.
4. **Laptop** train CE và KD theo cùng ba seed. Báo thay đổi F1, lớp nào được cải thiện, lớp nào suy giảm. Với cùng kiến trúc, KD chủ yếu thay đổi chất lượng. Đo tốc độ của từng bản một cách độc lập.
5. **Khi Colab bị ngắt**, khôi phục checkpoint nếu có thể. Trong lúc chờ, nhánh CE, INT8, REST, Triton và CI vẫn chạy được. Có thể kiểm tra loader với fixture logits giả, ghi rõ đó chỉ là test.

## 4. Lịch làm dự kiến cho một người

Giả định có 12–15 giờ mỗi tuần trong 5 tuần. Đây là dự toán 60–75 giờ, tùy kinh nghiệm với Docker, gRPC và Colab. Nếu lần đầu dùng cả Triton lẫn MLflow, nên dự phòng 1–2 tuần hoặc giữ P0 và chỉ chọn một nhánh P1.

| Thời gian | Công việc chính | Sản phẩm xem được cuối tuần |
|---|---|---|
| Tuần 1 · 12–15 giờ | G0–G1. Dựng repo, khóa dataset, test trùng, baseline, contract REST, CI offline | Data card và báo cáo có thể chạy lại. API test với fixture, có test cố tình sai thứ tự nhãn |
| Tuần 2 · 12–15 giờ | G2. MLP, ORT FP32, API thật, MLflow và đóng gói. Chạy thử notebook Colab ngay sau khi khóa split | Một lệnh demo CPU, truy ngược model về run, restart không đổi dự đoán |
| Tuần 3 · 12–15 giờ | G3. INT8, TF-IDF nhanh, Docker Compose, Triton/gRPC và đo tải bước đầu. Chạy teacher khi GPU khả dụng | Bảng so sánh từng tối ưu, ảnh counters khi batching, bundle Colab hoặc trạng thái chờ |
| Tuần 4 · 12–15 giờ | G4. KD, pruning 25%, kiểm thử bản lỗi, pipeline delivery và rollback | Bảng đối chứng, đổi v1 → v2 → v1, một candidate hỏng bị chặn |
| Tuần 5 · 12–15 giờ | G5. Benchmark chính thức, review độc lập, đóng băng cấu hình, đánh giá test, README và luyện demo | Báo cáo có giới hạn, biểu đồ p95/RPS, lệnh chạy từ đầu, video hoặc demo trực tiếp 3 phút |

**Nếu chỉ còn một tuần**, ưu tiên P0 theo thứ tự dữ liệu → MLP → ONNX → REST → số đo thật → tracking và test. Dùng demo CPU. Ghi riêng phần chưa làm, không mô tả thành thành tích đã đạt.

## 5. Quy tắc chọn bản phát hành

Các ngưỡng dưới đây là mục tiêu của dự án. Chốt giao thức trước khi xem kết quả benchmark. Nếu chưa đạt, ghi rõ chênh lệch và giữ lại bản ổn định.

| Câu hỏi | Cách kiểm tra | Quyết định |
|---|---|---|
| Export có đúng? | PyTorch và ORT FP32 ở batch 1, 8, 32 và batch lẻ | Logits trong sai số, cùng nhãn và thứ tự. Sai thì chặn phát hành |
| Nén có đáng? | Macro-F1 trên validation ≥ 0,85 và giảm ≤ 0,005 so với CE FP32, kiểm thêm recall lớp quan trọng và tỷ lệ đổi route | Tiết kiệm bao nhiêu byte và bao nhiêu ms phải báo riêng |
| Khi nào chuyển cho nhân viên? | Chọn ngưỡng trên validation nhằm đạt ít nhất 95% đúng trong nhóm được gợi ý, cố gắng giữ ≥ 50% câu được gợi ý | Báo tử số, mẫu số và tỷ lệ chuyển người. Nếu chưa đạt, giới hạn demo và nói rõ |
| Có phục vụ ổn định? | Khởi điểm 50 request/s, p95 HTTP ≤ 50 ms, lỗi và timeout tổng < 0,1%, kiểm yêu cầu bị rớt | Tăng tải theo bậc, báo mức cao nhất đáp ứng cả tiêu chí và đủ tải gửi |
| Batching giúp ở đâu? | Client luôn gửi một câu. Đối chiếu số mẫu/số lần thực thi qua counter, queue và p95 | Chỉ khẳng định có ghép khi tỷ số > 1. Nếu không tăng thông lượng ở giới hạn p95 thì giữ cấu hình đơn giản |
| Release có an toàn? | Cố tình sửa checksum, làm backend mất kết nối, đổi version và khôi phục | Version trả về phải đúng và dự đoán trở lại như bản trước. Trạng thái lỗi không được giả thành phản hồi thành công |

Đánh giá trên validation để chọn ứng viên. Sau khi khóa cấu hình, thực hiện một đợt đánh giá trên test cho đối chứng và ứng viên cuối. Báo cáo macro-F1 trên toàn bộ câu trước khi áp dụng ngưỡng chuyển tuyến. Không được loại các câu khó rồi báo F1 cao hơn. Chuẩn bị thêm khoảng 30–50 câu tiếng Việt tự viết để rà lỗi sản phẩm, tách khỏi chỉ số test chính.

## 6. Quy trình cho Claude Code

Mở Claude Code trong thư mục có [CLAUDE.md](../CLAUDE.md). File này chứa hợp đồng, quyền ghi từng vai trò và điểm nghiệm thu. Không cần kích hoạt chế độ Agent Teams. Dùng yêu cầu sau khi sẵn sàng để Claude bắt đầu viết mã.

```text
Đọc CLAUDE.md và kiểm tra repo thực tế. Bạn làm Lead, triển khai G0 đến G5.
Dùng các subagent theo phạm vi file, tối đa ba tác vụ ghi song song.
Ưu tiên demo CPU chạy được sớm. Tạo notebook Colab và gói bàn giao teacher.
Sau mỗi mốc, chạy test, sửa lỗi, cập nhật docs/STATUS.md và tiếp tục việc độc lập.
Khi cần GPU thật hãy ghi rõ thao tác Colab còn thiếu, không tạo số đo giả.
Trước bàn giao hãy nhờ reviewer rà soát và tự chạy lại từ môi trường sạch.
Không tự xuất bản, trả phí hoặc dùng dữ liệu riêng của ngân hàng.
```

### Kịch bản demo ba phút

- **0:00–0:35** — Gửi “Máy ATM giữ thẻ của tôi rồi” và một câu mơ hồ. Xem top 3, điểm, quyết định chuyển tuyến và phiên bản. Dùng kết quả thực tế, tránh ép câu trả lời.
- **0:35–1:05** — Mở MLflow, chỉ ra hash dữ liệu, checkpoint, phiên bản ONNX và cách phát hiện trùng dữ liệu.
- **1:05–2:05** — Mở biểu đồ p95 theo RPS. So riêng INT8, tiền xử lý và batching. Nói rõ cấu hình nào được chọn và ưu nhược điểm.
- **2:05–2:45** — Thử phát hành file sai checksum, chứng minh bản hiện tại còn hoạt động. Đổi sang bản hợp lệ rồi quay lui, kiểm version qua API.
- **2:45–3:00** — Chỉ ra giới hạn dữ liệu dịch, rủi ro câu ngoài miền và việc cần làm trước khi dùng nghiệp vụ thật.

## 7. Rà soát thiết kế lần cuối

| Rủi ro trong ý tưởng ban đầu | Điều chỉnh đã đưa vào kế hoạch | Còn phải chứng minh |
|---|---|---|
| Quá nhiều công nghệ, dễ làm rời rạc | Cùng 77 nhãn, một API, một luồng release và nhiều cấu hình có thể so sánh | Checkout sạch chạy được |
| Tập test trùng câu train, dễ báo điểm cao ảo | Lọc train bằng hai khóa, giữ test nguyên, chia validation có seed | Pipeline dự án tái hiện đúng số lượng và hash |
| GPU mạnh khi train nhưng laptop không phù hợp để phục vụ teacher | Chỉ dùng Colab cho teacher, đóng gói logits và huấn luyện student cục bộ | KD có tăng chất lượng trên cùng mô hình nhỏ không |
| INT8 ảnh hưởng điểm theo batch, có thể đổi route | Test cùng một câu ở nhiều batch, so cả score, top-1 và route | Kiểm dưới tải thật có batching |
| Tối ưu model nhưng bỏ qua TF-IDF, gRPC và hàng đợi | Đo tách từng khâu và toàn API | Lặp lại số đo với cùng tài nguyên, có sai số |
| Đổi alias nhưng server vẫn phục vụ model cũ | Release trọn bộ, version số tường minh, smoke qua API, rollback và đối soát | Diễn tập lỗi một phần và khôi phục alias |
| Kết quả thử bị hiểu nhầm là hệ thống hoàn chỉnh | Gắn rõ phạm vi và trạng thái cho từng con số, CI và deployment | Tài liệu cuối truy được từng tuyên bố về một lần chạy |

**Kết luận sau rà soát** — Bắt đầu ngay với nhánh CPU. Mốc quan trọng nhất là cuối tuần 2 có một dịch vụ thật gọi được, truy được phiên bản và tái hiện được. Mọi tối ưu sau đó phải có đối chứng trên cùng bài toán.

## 8. Tài liệu kỹ thuật để triển khai

| Việc | Tài liệu gốc và quyết định liên quan |
|---|---|
| Điều phối Claude | [CLAUDE.md](https://code.claude.com/docs/en/memory), [subagents](https://code.claude.com/docs/en/sub-agents) và [agent teams](https://code.claude.com/docs/en/agent-teams) giải thích ngữ cảnh, phân việc và cơ chế tùy chọn |
| Huấn luyện | [KD của PyTorch](https://docs.pytorch.org/tutorials/beginner/knowledge_distillation_tutorial.html) hướng dẫn đối chứng teacher và student. [Pruning](https://docs.pytorch.org/tutorials/intermediate/pruning_tutorial.html) giải thích mask. Dự án cắt cả chiều tensor để đo lợi ích thực |
| Xuất và tối ưu | [PyTorch ONNX exporter](https://docs.pytorch.org/docs/stable/onnx_export.html), [ORT quantization](https://onnxruntime.ai/docs/performance/model-optimizations/quantization.html), [DynamicQuantizeLinear](https://onnx.ai/onnx/operators/onnx__DynamicQuantizeLinear.html) và [ORT threads](https://onnxruntime.ai/docs/performance/tune-performance/threading.html) cho các lựa chọn export, INT8 và kiểm soát CPU |
| Phiên bản | [MLflow Tracking Server](https://mlflow.org/docs/latest/self-hosting/architecture/tracking-server/), [Model Registry](https://mlflow.org/docs/latest/ml/model-registry/workflow) và [MLflow ONNX](https://mlflow.org/docs/latest/api_reference/python_api/mlflow.onnx.html) hướng dẫn lưu model, backend cơ sở dữ liệu và alias |
| Serving | [Docker Desktop WSL2](https://docs.docker.com/desktop/features/wsl/), [Triton CPU](https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/getting_started/quickstart.html), [model configuration](https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/user_guide/model_configuration.html) và [gRPC async](https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/_reference/tritonclient/tritonclient.grpc.aio.html) mô tả môi trường và giao tiếp |
| Đo tải | [Batcher](https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/user_guide/batcher.html), [metrics](https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/user_guide/metrics.html) và [measurement modes](https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/perf_analyzer/docs/measurements_metrics.html) để chọn độ trễ đợi, phân biệt request với execution và đo tải theo tốc độ gửi |
| API và phát hành | [FastAPI validation errors](https://fastapi.tiangolo.com/tutorial/handling-errors/), [OWASP Logging](https://cheatsheetseries.owasp.org/cheatsheets/Logging_Cheat_Sheet.html), [bảo vệ workflow](https://docs.github.com/en/actions/reference/security/secure-use) và [Docker với GitHub Actions](https://docs.github.com/en/actions/tutorials/publish-packages/publish-docker-images) để kiểm soát log và quyền phát hành |
