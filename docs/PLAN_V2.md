# BankServe · Kế hoạch triển khai và nghiệm thu v2

**AI Model Serving & Optimization Platform · 30/12/2026**

> **Quyết định** — Giữ bài toán phân luồng 77 ý định ngân hàng tiếng Việt. Ưu tiên chứng minh có thể thay một phiên bản mô hình bằng phiên bản tốt hơn, phát hiện bản gây suy giảm và khôi phục dịch vụ. Chỉ chọn INT8 hoặc Triton khi số đo ủng hộ lựa chọn đó.

**Cách dùng.** Bản này thay phần ưu tiên, lịch và tiêu chí nghiệm thu của [kế hoạch cũ](PLAN.md) khi được chọn để triển khai. Giữ cách phân công trong [CLAUDE.md](../CLAUDE.md), giao diện trong [CONTRACTS.md](CONTRACTS.md), tiến độ tại [STATUS.md](STATUS.md). [Thử nghiệm ban đầu](FEASIBILITY.md) là bằng chứng khả thi riêng. Khi có khác biệt về giao diện, Lead phải thống nhất hợp đồng và test trước khi giao việc. Không tạo dự án mới, không chạy lại toàn bộ từ G0.

**Người nhận bản demo** có thể tự kiểm tra ba việc trong khoảng ba phút.

1. Gửi một câu tiếng Việt, xem gợi ý, quyết định chuyển tuyến và phiên bản đang phục vụ.
2. Đọc một biểu đồ p95 theo request thành công mỗi giây, giải thích vì sao cấu hình được chọn phù hợp ở tải mục tiêu.
3. Thấy hệ thống từ chối một bản lỗi và phục hồi đúng phiên bản trước, gồm cả tiền xử lý, nhãn và ngưỡng.

Hệ thống chỉ gợi ý tuyến hỗ trợ. Dữ liệu công khai được dịch sang tiếng Việt. Không dùng thông tin khách hàng thật, không thao tác tài khoản hoặc giao dịch. Các con số nghiệm thu dưới đây là mục tiêu thử nghiệm của dự án, chưa phải kết quả đã đạt.

## 1. Kết quả rà soát và các quyết định sửa

| Ưu tiên | Vấn đề trong kế hoạch và đề xuất trước | Quyết định v2 |
|---|---|---|
| Cao | P0 ở mục 3 yêu cầu rollback và benchmark, lịch tuần 3–5 lại để các việc này sau mốc P0 | Chia thành demo cơ bản, bản đủ dùng và bản đủ tám nhóm tính năng. Mỗi mốc có bằng chứng riêng |
| Cao | Bản đề xuất sáu tuần từng để REST tới tuần 4 nhưng yêu cầu demo CPU tuần 2 | Ghép REST → ORT → release ngay tuần 1. Chạy kiểm thử HTTP trước khi mở thêm nhánh tối ưu |
| Cao | Ngưỡng 95% dễ bị hiểu là chất lượng trên dữ liệu mới. Cách chọn ngưỡng và điều kiện từ chối phát hành còn lẫn nhau | Chọn trên dev, khóa cấu hình, đo trên test một lần. So riêng FP32, INT8 và từng chế độ batch, dùng tỷ lệ chưa làm tròn |
| Cao | Có benchmark nhưng chưa nói khi nào loại một lượt đo hoặc cách xử lý khi máy tạo tải không theo kịp | Tách tải đồng thời khỏi tốc độ gửi cố định. Lượt thiếu tải, thiếu dữ liệu hoặc sai phiên bản không đủ điều kiện kết luận |
| Cao | Kiểm file hỏng trước phát hành chưa chứng minh phục hồi khi đã đổi phiên bản | Diễn tập cả lỗi trước chuyển, lỗi sau chuyển và khởi động lại giữa chừng. Xác minh phản hồi từ dịch vụ |
| Vừa | Đề xuất thêm mô hình nghiệp vụ thứ hai, shadow deployment, Grafana và nhiều công cụ cùng lúc | Chứng minh tái sử dụng bằng fixture ONNX thứ hai. Dùng một dashboard dựng sẵn và một công cụ tạo tải. Shadow là phần tùy chọn |
| Vừa | Teacher trên Colab có thể kéo chậm toàn bộ dự án | Tách notebook và gói logits khỏi đường hoàn thành bản CPU. Ghi rõ việc chờ GPU, tiếp tục benchmark, pruning và release |

### Một ví dụ cho thấy vì sao cần đổi tiêu chí

Trong lần kiểm tra phục vụ việc lập kế hoạch, cùng checkpoint CE seed 42, epoch 7, cùng 1.379 câu dev, ngưỡng `0.6070877909660339` và thứ tự gốc, ONNX Runtime cục bộ cho kết quả sau.

| Cấu hình | Số gợi ý đúng / tổng gợi ý | Accuracy trong nhóm gợi ý | Coverage | So với mục tiêu 95% |
|---|---:|---:|---:|---|
| FP32, B=1 | 1.106 / 1.164 | 95,017% | 84,41% | Đạt trên dev |
| INT8, B=1 | 1.106 / 1.165 | 94,936% | 84,48% | Chưa đạt trên dev |
| INT8, B=8 | 1.106 / 1.163 | 95,099% | 84,34% | Đạt trên dev |

Chỉ một gợi ý sai bổ sung đã làm kết quả đi qua ngưỡng. Chênh lệch nhỏ này chưa chứng minh FP32 tốt hơn về mặt thống kê. Nó cho thấy cần so bằng số đếm, ghi độ bất định và kiểm đúng cấu hình phục vụ. B=8 ở đây là ghép tĩnh trong tiến trình, chưa phải minh chứng Triton đã ghép request.

Nguồn đối chiếu cục bộ là `artifacts/runs/ce-s42/`, checkpoint SHA-256 bắt đầu bằng `bc785318c317`. Để tái kiểm, xác minh hash từ `export_report.json`, chạy `fp32.onnx` và `int8.onnx` với vocab và IDF cùng run trên dev, lấy top-1, áp ngưỡng rồi đếm. Đây là số tham khảo, độc lập với lần thử 10 epoch trong FEASIBILITY. Phải đo lại nếu hash thay đổi. Không sao chép số này làm kết quả release.

## 2. Phạm vi và thứ tự ưu tiên

| Mốc | Phạm vi phải hoàn thành | Khi nào được tuyên bố |
|---|---|---|
| **A · Demo CPU** | CE PyTorch → ONNX FP32 → ORT → FastAPI. MLflow lưu run, phiên bản đầu, nạp lại đúng bundle | Một lệnh khởi chạy sau cài đặt. Gửi request HTTP thật, xác minh version và hash sau restart. Không cần GPU hoặc Triton |
| **B · Bản đủ dùng** | A + INT8 có đối chứng, Docker, kiểm thử tự động, workflow CI, đo tải HTTP, quan sát lỗi, chặn bản xấu và rollback cục bộ | Có báo cáo tái hiện được, demo lỗi và chạy lại từ checkout sạch. Ghi riêng CI chạy local hay đã chạy trên GitHub. Có thể công bố B với đúng phạm vi |
| **C · Đủ tám nhóm ban đầu** | B + Triton gRPC và dynamic batching thật, KD từ teacher Colab, structured pruning, pipeline continuous delivery, đánh giá cuối và tài liệu | Có bằng chứng cho cả tám dòng ở mục 8. Kết quả âm được chấp nhận nếu đã chạy thật và có đối chứng. Thiếu một nhánh thì công bố đúng phần đã có |
| **Mở rộng** | Tái sử dụng với input khác, dashboard tích hợp, hiệu chỉnh xác suất, shadow traffic, biện pháp bảo vệ khi mở ra ngoài | Chọn khi B đã ổn. Không trì hoãn tám nhóm chính để làm giao diện hoặc hạ tầng mới |

**Nếu thiếu thời gian**, dừng ở B, dùng số dev có chú thích nếu chưa khóa phạm vi thử nghiệm. Không mở test sớm để điền README.

## 3. Kiến trúc và giới hạn trách nhiệm

```mermaid
flowchart LR
    D["Split đã khóa"] --> S["Laptop · CE, KD, pruning"]
    D --> T["Colab · XLM-R"]
    T -->|"logits train và ID"| S
    S --> E["ONNX FP32, INT8"]
    E --> R["MLflow · run và candidate"]
    R --> G["Kiểm chất lượng và thử trên cổng riêng"]
    G -->|đạt| V["Release theo version và hash"]
    G -->|lỗi| H["Giữ hoặc khôi phục bản trước"]
    V -.-> A["FastAPI · TF-IDF"]
    V -.-> O["ORT CPU"]
    V -.-> N["Triton CPU"]
    U["Client / k6"] -->|REST| A
    A -->|cấu hình ort| O
    A -->|gRPC nội bộ| N
    O --> P["Top-k và chuyển tuyến"]
    N --> P
    A -.-> M["Prometheus và báo cáo"]
    N -.-> M
```

- **Một request đi một backend.** REST nhận text ở `POST /v1/predict`. gRPC nội bộ nhận tensor qua giao thức Triton. Cung cấp client trực tiếp và ví dụ tensor. Không mô tả thành hai API text tương đương. Một vector 8.192 số FP32 chiếm 32 KiB trước đóng gói, nên RPC có thể lấn át thời gian suy luận.
- **Cấu hình mặc định** dùng ORT CPU và một worker. MLflow phục vụ quản lý phiên bản, chỉ được truy cập khi đăng ký hoặc phát hành. Compose có profile riêng cho Triton và monitoring. Kiểm dung lượng ổ Docker và cổng trước khi tải image, chỉ thao tác trên tài nguyên của dự án.
- **Giới hạn batch** của đồ thị là 1–32. Chế độ Triton off nhận B=1, on giới hạn 8 trong thí nghiệm chính. Kiểm đồ thị ở 1/8/32 cục bộ. Trên Triton chỉ gửi batch trong giới hạn profile, thử từ chối khi vượt giới hạn. Tải HTTP đo một câu mỗi request.
- **Mở rộng có kiểm chứng** khi còn thời gian. Tách `ModelSpec` mô tả chiều tensor, ánh xạ nhãn và bộ tiền xử lý khỏi bộ nạp. Giữ Banking77 ở 8.192 → 77. Fixture ONNX tổng hợp 64 → 3, có vocab/IDF riêng, phải qua cùng loader, ORT và bài smoke. Kiểm từ chối sai chiều, sai nhãn và `top_k` lớn hơn số lớp theo hợp đồng đã chốt. Phạm vi công bố khi đạt là tái dùng cho bộ phân loại văn bản cùng họ.

## 4. Lịch sáu tuần tính từ lúc tiếp tục

Dự toán cho một người, 12–15 giờ mỗi tuần, tổng 72–90 giờ gồm tích hợp và dự phòng. Thời gian chờ GPU phụ thuộc vào Colab. Nếu một hạng mục đã có bằng chứng hợp lệ thì kiểm lại nhanh, chuyển thời gian dư sang việc mở đầu tuần sau. Không khởi động lại dự án để khớp lịch.

| Tuần | Công việc và ngân sách dự kiến | Điều kiện kết thúc |
|---|---|---|
| **1 · Khép kín G2** | 2 giờ đối chiếu trạng thái, 6 giờ ghép CLI/MLflow/ORT, 4 giờ HTTP và restart | **A**. `demo` chạy trên CPU. Có hai ca thành công và ít nhất một ca lỗi từ client thật. Có thể chạy offline sau lần chuẩn bị dữ liệu |
| **2 · Chọn mô hình** | 4 giờ khóa dữ liệu và đối chứng, 5 giờ FP32/INT8 và ngưỡng, 3 giờ kiểm tra tiếng Việt. Chuẩn bị notebook ngay khi split ổn | Có bảng chất lượng theo batch, bộ câu khó và script trả mã thoát khi thiếu bằng chứng. Notebook chạy thử 32 mẫu và resume nếu có GPU |
| **3 · Bản đủ dùng** | 5 giờ đo HTTP, 3 giờ metrics và Docker, 4 giờ kiểm CI, release lỗi và rollback | **B**. Có số liệu FP32/INT8 toàn API, biểu đồ đầu tiên, kiểm tra image và bằng chứng v1 → v2 → v1 bằng phiên bản demo hợp lệ |
| **4 · Serving nâng cao** | 5 giờ Triton/gRPC, 4 giờ A/B batching, 3 giờ kiểm tải đột biến và khôi phục. Chạy teacher riêng trên Colab khi có phiên | API và client gRPC gọi Triton thật, có counter và cấu hình hiệu lực. Nếu chưa ghép được phải ghi rõ. Có bundle teacher hoặc log lý do chờ |
| **5 · Hoàn thành thí nghiệm** | 4 giờ CE/KD, 4 giờ pruning 25% và đối chứng, 4 giờ workflow delivery và test hỏng từng phần | Có quyết định cho từng kỹ thuật. Workflow sinh image, digest và kết quả smoke trên môi trường tạm. Không buộc bản nén thắng |
| **6 · Khóa kết quả** | 4 giờ đo lại ứng viên và đối chứng, 4 giờ review độc lập và kiểm từ môi trường sạch, 4 giờ đánh giá cuối và hoàn thiện tài liệu | **C nếu đủ bằng chứng**. Khóa cấu hình trước khi chấm test, xuất báo cáo, diễn tập demo, ghi hạng mục chưa đạt |

Giữ tối đa 3 giờ dư mỗi tuần cho lỗi tích hợp. Nếu chậm, bỏ shadow, mô hình fixture thứ hai, giao diện Grafana và thí nghiệm pruning 50% theo thứ tự đó. Giữ kiểm soát dữ liệu, benchmark công bằng, test lỗi, rollback và tài liệu. Nếu GPU chưa có, G3-TEACHER và phần KD chờ riêng, pruning và đường CPU tiếp tục.

### 48 giờ đầu tiên cho Lead

- [ ] Đọc `git status`, [STATUS.md](STATUS.md) và [CONTRACTS.md](CONTRACTS.md). Xác nhận từng dòng trạng thái có đúng owner và bằng chứng. Tại lần rà soát, dòng `G2-RELEASE` bị lặp nội dung Runtime. Nếu còn, sửa về đúng 7 cột và chỉ đánh dấu VERIFIED sau kiểm tra đăng ký, tải lại và alias.
- [ ] Chốt phụ thuộc `G2-DEMO` là dữ liệu + CE + ORT + API + registry, loại bỏ phụ thuộc bao trùm `G2-*`. Tách riêng nhánh teacher. Kiểm tra cùng nguồn mã, lockfile và split trước khi so số giữa seed.
- [ ] Trên Windows dùng `uv run --frozen python -m bankserve --help` và `uv run --frozen python -m pytest -q` sau khi cài môi trường. Đối chiếu CLI thực tế với các lệnh đích trong CLAUDE.md, tạo việc cho lệnh còn thiếu. Không dùng lệnh chưa tồn tại làm bằng chứng.
- [ ] Chạy bằng cổng đã quy định, mặc định API 8088, staging 8089 trên localhost. Kiểm `/health/ready`, `/v1/predict`, `/metrics`. Với input trống phải trả 422, vector toàn 0 phải chuyển người xử lý và trả danh sách gợi ý rỗng.
- [ ] Lưu phiên bản, mã thoát, lệnh và đường dẫn bằng chứng vào STATUS. Không thay đổi file người khác đang sửa, không tự push, công bố dữ liệu hay dùng tài nguyên trả phí.

## 5. Thiết kế thí nghiệm và tiêu chí chọn ứng viên

### 5.1. Giữ nguyên dữ liệu và đối chứng

Dùng [GreenNode/banking77-vn](https://huggingface.co/datasets/GreenNode/banking77-vn), revision `42541b07c25a49604be129fba6d70b752be229c1`. Tuân thủ [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/), ghi công và mô tả bước xử lý. Chỉ chia sẻ mã, fixture tự tạo và thống kê tổng hợp theo phạm vi dự án. Giữ dữ liệu thật, model, logits và vocab ngoài Git và image công khai.

- Khóa manifest và thứ tự 77 nhãn. Chống trùng VI và EN như [phương pháp đã kiểm tra](FEASIBILITY.md). Dự kiến **7.814 train / 1.379 dev / 2.378 test**. Nếu khác, điều tra trước khi so sánh. Fit TF-IDF trên train. Teacher giữ hoa thường, dùng cùng ID dòng. Trước đợt đánh giá cuối, chỉ dùng khóa văn bản và cấu trúc tập test để kiểm trùng và xác nhận schema.
- Với 77 lớp, một số lớp dev chỉ có 5 mẫu. Giữ nguyên dev để chọn checkpoint và ngưỡng. Đánh dấu mọi kết quả dev là kết quả lựa chọn. Chỉ dùng test đã khóa để đánh giá độc lập sau cùng. Nếu bổ sung hiệu chỉnh xác suất, dành dữ liệu riêng từ train và chạy lại đối chứng với cùng split. Không fit hiệu chỉnh trên test. Xem hướng dẫn về [chọn ngưỡng](https://scikit-learn.org/stable/modules/classification_threshold.html) và [hiệu chỉnh xác suất](https://scikit-learn.org/stable/modules/calibration.html).
- Cố định seed split 42. Dùng seed huấn luyện 42, 43, 44 để so CE/KD theo cặp. Chọn trước seed 42 cho bản triển khai tham chiếu, báo cả trung bình, độ lệch chuẩn và từng lần chạy. Không chọn seed đẹp nhất sau khi nhìn test.

| Thử nghiệm | Đối chứng và thay đổi duy nhất | Câu hỏi phải trả lời |
|---|---|---|
| M0 | LinearSVC và MLP CE 8.192 → 128 → 77 cùng TF-IDF | Đổi mô hình có đáng về chất lượng, thời gian trong tiến trình và dung lượng không? |
| M1 | Cùng checkpoint PyTorch so với ONNX FP32 | Đã chuyển đúng logits, nhãn, thứ tự, ngưỡng và route chưa? |
| M2 | FP32 so với dynamic INT8 cùng tiền xử lý. Đo riêng TF-IDF chuẩn và nhanh | Tiết kiệm ở bước nào, có thay đổi gợi ý khi ghép batch không? |
| M3 | MLP CE và KD cùng khởi tạo, batch, số epoch, cách chọn checkpoint | Teacher có giúp student cùng kích thước không? Báo thêm F1 teacher và chi phí huấn luyện |
| M4 | MLP cắt 128 → 96 so với bản 128 train tiếp và 96 train từ đầu | Cắt neuron có tốt hơn chọn mạng nhỏ ngay từ đầu không? |
| M5 | Giữ nguyên ONNX, vectorizer và ngưỡng. So ORT trực tiếp, Triton tắt và bật batching | Mức tải nào bù được chi phí gRPC và thời gian đợi? |

**Colab.** Fine-tune [XLM-R base](https://huggingface.co/FacebookAI/xlm-roberta-base) với head 77 lớp, thử 32 mẫu cả bước lưu và khôi phục. Bắt đầu với 128 token, batch 8, tích lũy 4, LR 2e-5, tối đa 4 epoch. Giảm microbatch nếu thiếu VRAM. Lưu best/latest riêng, kèm optimizer, scheduler, scaler, RNG và bước chạy. Dùng best ở chế độ eval để xuất logits FP32 `[7814,77]` trước softmax. Gói chuyển về laptop gồm `train_logits.npz`, `labels.json`, `metrics.json` và `manifest.json`. Kiểm shape, hash, thứ tự cột, giá trị hữu hạn, ID thừa/thiếu/trùng. Xáo trộn thứ tự hàng phải cho cùng kết quả khi ghép theo ID.

**KD và pruning.** Bắt đầu KD với T=2, α=0,5 và KL theo chiều teacher → student, nhân T² như CLAUDE.md. Không dùng logits test/dev cho loss. Pruning theo L1, cắt thật hàng W1, b1 và cột W2 liên quan, rồi fine-tune. Đo riêng từng thay đổi trước khi ghép. Tham khảo [KD](https://docs.pytorch.org/tutorials/beginner/knowledge_distillation_tutorial.html) và [pruning](https://docs.pytorch.org/tutorials/intermediate/pruning_tutorial.html) của PyTorch.

### 5.2. Đo quyết định chuyển tuyến, kể cả câu khó

1. Tính macro-F1 đủ 77 lớp, accuracy, top-3, confusion matrix và recall kèm số mẫu từng lớp trên toàn tập trước khi áp dụng ngưỡng. Với vector rỗng, báo tỷ lệ riêng và tính là không dự đoán đúng trong đánh giá toàn luồng.
2. Với mỗi ngưỡng, `coverage = số suggest / tổng câu` và `accuracy_suggest = số suggest đúng / số suggest`. Không có gợi ý thì accuracy không xác định và không đạt. Vector rỗng luôn chuyển người. Tối đa hóa coverage trong số ngưỡng đạt accuracy ≥ 95%. Nếu không có ngưỡng đạt, chuyển tất cả cho nhân viên và ghi FAIL cho chế độ tự gợi ý. Mục tiêu coverage ≥ 50%. Báo số đếm và khoảng tin cậy Wilson 95% cho tỷ lệ trên tập đánh giá độc lập. Ngưỡng nghiệm thu dùng ước lượng điểm, chưa phải bảo đảm xác suất.
3. So FP32/INT8 bằng cùng ngưỡng trước. Nếu cần, chọn ngưỡng riêng cho mỗi bundle trên dev, ghi rõ trước và sau, kiểm lại toàn bộ batch được hỗ trợ rồi khóa ngưỡng trong bundle. Không lấy trung bình các batch để che một chế độ không đạt. [DynamicQuantizeLinear](https://onnx.ai/onnx/operators/onnx__DynamicQuantizeLinear.html) có thể khiến điểm thay đổi khi mẫu đi kèm thay đổi.
4. Tạo **40 câu tự viết** gồm 8 câu mỗi nhóm thông thường, không dấu/viết tắt, phủ định, đa ý định, ngoài phạm vi 77 lớp. Gán nhãn hoặc route kỳ vọng trước khi chạy. Giữ bộ này tách khỏi thống kê chính. Báo từng ca sai và số gợi ý sai có điểm cao. Câu đã dùng để sửa trở thành test hồi quy.
5. Chọn trước ít nhất bốn ca bắt buộc chuyển người xử lý như phủ định mất thẻ, hai yêu cầu trái nhau, không có thông tin và nội dung ngoài miền. Không cho phép gợi ý sai ở các ca này khi phát hành chế độ tự gợi ý. Nếu thất bại, thu hẹp phạm vi hoặc chuyển sang demo chỉ đề xuất cho nhân viên. Không hard-code câu test. Không gắn nhãn phát hiện ngoài miền tổng quát cho ngưỡng softmax.

## 6. Benchmark và quan sát hệ thống

**Công cụ.** Dùng Python để đo model và gRPC, k6 cho HTTP. Đo riêng tensor → logits, câu → đặc trưng → dự đoán trong tiến trình và HTTP từ máy khách. Chỉ so tốc độ giữa hai cấu hình cùng tầng. Không suy ra RPS từ nghịch đảo latency model.

| Phép đo | Cách thực hiện | Bằng chứng và điều kiện |
|---|---|---|
| Khởi động lạnh | Ba lần khởi động lại từ cùng cache, tách riêng tải model lần đầu | Thời gian tới ready và tới phản hồi hợp lệ đầu tiên |
| Quét nhanh | Concurrency 1, 8, 32, so ORT FP32/INT8 và Triton off/on. Mỗi lần chỉ đổi một yếu tố | Chọn hai cấu hình tốt nhất và đối chứng FP32. Giữ cả kết quả bất lợi |
| Tải cố định | Một request/iteration. Warm-up 15 giây, đo 60 giây × 3 lượt xen kẽ ở 50 req/s. Tăng 100, 200, 400… tới bão hòa hoặc giới hạn an toàn của máy | Báo từng lượt, median và khoảng dao động. Mức bền vững là mức cao nhất cả ba lượt đạt. Nếu máy phát tải nghẽn, chỉ kết luận được cận dưới |
| Đột biến | Từ tải nền đã đo lên 5 lần trong 10 giây rồi về nền, dừng nếu ảnh hưởng máy dùng chung | Đếm 429, 503, 504, timeout, thời gian về lại mức nền và tình trạng hàng đợi |
| Chạy dài | 20–30 phút với khoảng 60% mức bền vững, trên bản dự kiến chọn | Đồ thị RSS, CPU, p95 theo phút. Điều tra nếu RSS tăng liên tục sau warm-up hoặc p95 không trở lại mức nền |
| Lỗi và phục hồi | Trong môi trường demo riêng, dừng Triton rồi phục hồi phiên bản đã pin | Liveness còn đáp ứng, ready trả 503 khi mất backend, xử lý timeout đúng và phục hồi version cũ. Không chuyển ngầm sang ORT |

**Khóa điều kiện đo.** Ghi commit/hash mã, lockfile, CPU và nguồn điện, hệ điều hành, Docker, giới hạn CPU/RAM toàn stack, số worker, thread ORT, provider, image digest, hash model, ngưỡng và seed corpus. Dùng cùng tập câu dev theo độ dài, một câu/request, tắt cache kết quả, cùng cơ chế ghi log. Chạy các đường REST cùng môi trường. Nếu phải so Windows native với Docker Linux, trình bày ở hai bảng riêng. Không chạy train hoặc job nặng khi đo.

**Quy tắc tính.** Tải cố định dùng [arrival-rate của k6](https://grafana.com/docs/k6/latest/using-k6/scenarios/concepts/open-vs-closed/). 50 × 60 tương ứng 3.000 lượt dự kiến mỗi lần. Ghi planned, started, completed, dropped, status, timeout, số phản hồi đúng schema và version. Đếm mỗi request lỗi một lần. Nếu [dropped_iterations](https://grafana.com/docs/k6/latest/using-k6/scenarios/concepts/dropped-iterations/) khác 0 hoặc thiếu lượt, không công nhận đạt mức tải. Phân tích máy tạo tải, số VU và thời gian xử lý trước khi kết luận nguyên nhân.

- Đo p50/p95/p99 từ lúc client bắt đầu gọi đến khi nhận xong phản hồi. Với k6, ghi thêm thời gian chờ kết nối và dùng Trend đo toàn lời gọi nếu cần. Tính percentile thành công và báo riêng lỗi/timeout để tránh phản hồi lỗi nhanh kéo đẹp số. Successful RPS bằng số request hợp lệ thành công của lượt chia thời lượng gửi. Ghi riêng thời gian chờ hoàn tất cuối lượt.
- **Tại 50 req/s**, cả ba lượt phải đủ tải, p95 thành công ≤ 50 ms và tỷ lệ lỗi tổng < 0,1% mỗi lượt. Với 3.000 request, 2 lỗi còn đạt điều kiện tỷ lệ, 3 lỗi là trượt. Sai model version, sai hash hoặc schema luôn chặn riêng. Lưu kết quả gốc và dùng [ngưỡng k6](https://grafana.com/docs/k6/latest/using-k6/thresholds/) kết hợp script kiểm chứng. Không chặn PR dựa vào timing của runner chia sẻ.
- **Triton** dùng một instance CPU, backend ONNX Runtime. Off đặt max batch 1, on đặt 8, lần lượt thử delay 0, 500 và 2.000 µs. Đọc [cấu hình thực tế](https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/user_guide/model_configuration.html) và [hướng dẫn batcher](https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/user_guide/batcher.html). Lấy `Δnv_inference_count / Δnv_inference_exec_count` theo [metrics NVIDIA](https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/user_guide/metrics.html), đúng model và version, cửa sổ không restart, mẫu số dương, client B=1. Off kỳ vọng 1. On phải > 1 ở ít nhất một tải mới chứng minh ghép thật. Báo thêm queue time và số route khác khi phát lại corpus có ID ngoài phần đo latency.

### Quan sát tối thiểu và phần mở rộng

Bản B cần `/metrics` và biểu đồ tĩnh p95 theo RPS. Với bản C, ưu tiên Prometheus thu metric API và Triton để hỗ trợ phân tích. Nếu còn thời gian, thêm một [dashboard Grafana dựng từ file](https://grafana.com/docs/grafana/latest/administration/provisioning/) trong [Compose profile](https://docs.docker.com/compose/how-tos/profiles/) `monitoring`. Một công tắc bật hoặc tắt, không phụ thuộc khi phục vụ.

| Nhóm | Theo dõi | Cách kiểm tra |
|---|---|---|
| Dịch vụ | RPS, in-flight, lỗi, timeout, p50/p95/p99, thời gian tiền xử lý và inference | Kiểm traffic thành công, lỗi validation, thiếu backend. Bucket histogram có mốc 50 ms |
| Tài nguyên | CPU, RSS từng tiến trình và bộ nhớ container, queue, batch thực | Gắn cùng mốc thời gian với k6. Tránh cộng trùng số đo host/container |
| Mô hình | Version đang hoạt động, tỷ lệ review, vector rỗng, phân bố score | Xem thay đổi trước/sau release. Không suy ra accuracy thực tế nếu chưa có nhãn |

Dùng [histogram Prometheus](https://prometheus.io/docs/practices/histograms/) cho theo dõi, số liệu phía client để nghiệm thu. Theo [hướng dẫn instrumentation](https://prometheus.io/docs/practices/instrumentation/), giới hạn số giá trị label. Không dùng text, user ID hay request ID làm label. Gửi một chuỗi đánh dấu giả để xác minh nó không xuất hiện trong log, metric, lỗi hoặc báo cáo công khai.

## 7. Quy tắc phát hành và khôi phục

**Ba trạng thái kiểm tra.** `PASS` khi có bằng chứng đạt, `FAIL` khi đo hợp lệ nhưng vi phạm tiêu chí, `INCONCLUSIVE` khi thiếu bằng chứng hoặc phép đo sai điều kiện. Chỉ PASS mới được chuyển bản. Candidate thử nghiệm vẫn được lưu kể cả khi trượt.

| Kiểm tra | Điều kiện chấp nhận | Bằng chứng cần lưu |
|---|---|---|
| Giao diện và dữ liệu | Hash, nhãn, split, shape, dtype, phiên bản đúng. TF-IDF tối ưu lệch tuyệt đối ≤ 1e-6. Không có NaN/Inf | `manifest.json`, `parity.json`, test fixture lỗi |
| ONNX FP32 | So PyTorch ở 1/8/32 và batch lẻ, allclose atol 1e-5, rtol 1e-4, giữ top-1 và route | Sai số lớn nhất và danh sách ID nội bộ bị đổi |
| Chất lượng | Macro-F1 dev ≥ 0,85 và giảm ≤ 0,005 tuyệt đối so CE FP32 cùng split. Accuracy nhóm suggest ≥ 95%, coverage ≥ 50% ở từng cấu hình được phép phục vụ | `quality.json` gồm số đếm, ngưỡng, recall, lớp ít mẫu, route thay đổi, kết quả bộ câu khó |
| Tải và độ tin cậy | Đạt điều kiện ở mục 6, test mất kết nối và phục hồi đúng. Với bản B chỉ yêu cầu ca lỗi ORT, chưa yêu cầu Triton | `http.json`, `runs.csv`, `recovery.json`, đồ thị |
| Phát hành | Test CI cục bộ, image smoke với HTTP thật, checksum và rollback đạt. Phân biệt rõ lịch sử chạy workflow từ xa | `release_decision.json`, digest, version cũ/mới và log kiểm tra sau restart |

**Quyết định.** Lọc ứng viên theo các điều kiện trên trước khi xếp hạng. Chọn mức tải bền vững cao nhất trong giới hạn p95, xét thêm RAM và vận hành. Khi các khoảng đo chồng lấn và chưa có lợi ích rõ ràng, giữ ORT trực tiếp. Nếu INT8 chỉ giảm dung lượng, báo mức tiết kiệm đó. Nếu không có bản đạt, giữ champion cũ hoặc chạy sandbox có giới hạn nếu chưa có champion.

**Khóa đánh giá cuối.** Trước khi mở test, ghi model, ngưỡng, chế độ batch, đối chứng CE FP32, cấu hình tải và hash vào `decision.lock.json`. Chỉ đánh giá test trong một đợt cho các bản đã khai báo. Kiểm lại các tiêu chí chất lượng trên test. Nếu trượt, ghi kết quả thật, không chọn lại ứng viên theo test. Các lần demo trước đợt này là thử nghiệm nội bộ. Hoàn thành thí nghiệm và đủ điều kiện giới thiệu bản phát hành là hai kết luận riêng.

**Diễn tập với [MLflow Registry](https://mlflow.org/docs/latest/ml/model-registry/workflow).** Mỗi lần đổi phiên bản chỉ một tiến trình được ghi. Dùng registry thử nghiệm riêng cho diễn tập, tránh thay đổi alias của dự án khác.

1. Phân giải `candidate` thành version cụ thể, xác minh nó vẫn trùng quyết định đã khóa. Materialize bundle bất biến gồm ONNX, vocab, IDF, nhãn, ngưỡng, cấu hình và hash. Lưu trạng thái version cũ trước khi đổi.
2. Khởi động staging riêng, kiểm readiness và câu mẫu, so đúng version, backend và bundle hash. Với Triton xác minh server đã nạp đúng version số. Đổi alias đơn thuần chưa làm server nạp model.
3. Kích hoạt con trỏ local, restart có kiểm soát, smoke lại. Đồng bộ `previous` và `champion` sau xác nhận. Thử mất kết nối MLflow khi dự đoán. Bản đang chạy phải tiếp tục phục vụ.
4. Cố ý làm hỏng bản sao trước kích hoạt, kiểm bản cũ còn nguyên. Sau đó giả lập lỗi sau kích hoạt hoặc gián đoạn giữa các bước. Khôi phục con trỏ, phiên bản server và alias khi registry sẵn sàng, kiểm lại sau restart. Ghi thời gian gián đoạn và phục hồi. Nếu chưa đối soát xong, chặn release tiếp theo.

### CI, delivery và bảo vệ dữ liệu

- **PR** chạy lint, format, pytest offline, export/parity với fixture tự tạo, test lỗi, build Docker và gọi API thật bằng fixture đóng gói riêng. Không nhúng dữ liệu thật, credential hay model riêng vào image. Chạy non-root, giới hạn quyền và pin action theo [hướng dẫn GitHub Actions](https://docs.github.com/en/actions/reference/security/secure-use).
- **Delivery** tạo image và mã định danh bất biến, dùng môi trường tạm để smoke và xuất báo cáo. Job Triton riêng khi đủ tài nguyên. Quét image bằng [Trivy](https://trivy.dev/docs/latest/target/container_image/) khi khả dụng, công bố phạm vi và ngoại lệ. Không tự push, publish, triển khai Internet hoặc đưa dữ liệu vào CI. Workflow có file nhưng chưa chạy phải ghi rõ.
- **Demo local** chỉ bind localhost, giới hạn body 16 KiB, text 1–1.000 ký tự sau trim, top-k 1–5 cho Banking77, giới hạn số request đang xử lý và timeout. Test 422/429/503/504. Nếu mở ra ngoài, bắt buộc thiết kế xác thực, TLS, giới hạn tốc độ theo client và bảo vệ cổng nội bộ trước. Tham khảo [OWASP REST](https://cheatsheetseries.owasp.org/cheatsheets/REST_Security_Cheat_Sheet.html) và [OWASP Logging](https://cheatsheetseries.owasp.org/cheatsheets/Logging_Cheat_Sheet.html).

## 8. Bàn giao cho Claude và kiểm tra đủ tám nhóm

Lead giữ quyền sửa các file dùng chung như [CLAUDE.md](../CLAUDE.md) đã quy định. Giao thêm `infra/monitoring/` cho Performance khi bắt đầu phần quan sát. Reviewer chỉ đọc và tái hiện trong môi trường riêng. Mỗi vai trò dưới đây là chủ sở hữu bằng chứng, không phải yêu cầu mở tám agent cùng lúc.

| # | Hạng mục gốc | Chủ trì | Bằng chứng trước khi đánh dấu hoàn tất |
|---|---|---|---|
| 1 | Experiment Tracking và Model Registry | Release | Run → version → bundle hash, alias, tải lại, đổi bản và rollback |
| 2 | ONNX Conversion | Runtime | Export opset 18, checker và parity PyTorch, cả batch lẻ |
| 3 | Quantization và Pruning | Runtime + Training | Hai thí nghiệm riêng, INT8 và cắt neuron vật lý, có đối chứng chất lượng, dung lượng và thời gian |
| 4 | Knowledge Distillation | Training | Notebook Colab chạy thật, checkpoint resume, logits train có hash, CE/KD cùng ba seed |
| 5 | Dynamic Batching | Runtime + Performance | Cấu hình hiệu lực, counter off/on, batch thực > 1 và chi phí queue |
| 6 | REST API và gRPC | API + Runtime | HTTP text thật và client gRPC tensor thật, khớp version, kiểm timeout và lỗi |
| 7 | Latency và throughput | Performance | CSV từng lượt, p50/p95/p99, successful RPS, lỗi, tài nguyên và biểu đồ p95 theo tải |
| 8 | Automated Testing và CI/CD | Release + Lead | Unit, integration, e2e, workflow CI và delivery có lần chạy kiểm chứng, image smoke, log rollback |

### Các nhánh có thể giao song song

- **Đợt 1** — Lead chốt giao diện. Release kiểm bundle và registry, API chuẩn bị HTTP smoke, Training chuẩn bị notebook. Lead ghép demo và chạy lại.
- **Đợt 2** — Runtime kiểm parity và INT8, Performance làm k6 và metrics, Training xử lý teacher. Chờ bundle thật trước khi kết luận về KD.
- **Đợt 3** — Runtime làm Triton, Training làm KD hoặc pruning, Release kiểm phục hồi và CI/CD. Lead điều phối cổng và file Compose.
- **Đợt 4** — Dừng tác vụ nặng khác để Performance đo. Reviewer tái hiện độc lập, Lead xử lý phát hiện, khóa ứng viên và đánh giá cuối.

**Quy tắc lưu bằng chứng.** Mỗi lượt có thư mục `artifacts/evidence/<run_id>/` riêng. Ghi lệnh, mã thoát, thời điểm, commit hoặc hash mã, hash cấu hình, version, môi trường, số đếm và lý do PASS/FAIL/INCONCLUSIVE. Tạo báo cáo tổng hợp tại `docs/RESULTS.md` sau khi bỏ dữ liệu riêng. Mỗi con số trong README phải truy ngược về một lượt chạy. Bằng chứng quá hạn khi model, ngưỡng hoặc cấu hình liên quan thay đổi.

### Kịch bản demo và câu hỏi phản biện

| Thời lượng | Hành động | Điều cần giải thích |
|---|---|---|
| 0:00–0:40 | Gửi câu “Máy ATM giữ thẻ của tôi rồi” và câu phủ định “Tôi không bị mất thẻ” | Tại sao điểm cao vẫn có thể sai? Hệ thống xử lý giới hạn này thế nào? |
| 0:40–1:15 | Xem version, hash và run trong MLflow qua UI nếu có hoặc CLI | Làm sao biết đang dùng đúng bộ tiền xử lý? |
| 1:15–2:10 | Mở bảng chất lượng và biểu đồ p95/RPS | Khi nào chọn ORT, khi nào chọn Triton? Chi phí nào chi phối toàn API? |
| 2:10–3:00 | Từ chối bản lỗi rồi rollback giữa hai bản hợp lệ trong sandbox | Làm sao xác nhận bản cũ thực sự phục vụ lại? |

### Prompt bắt đầu phiên triển khai

```text
Đọc docs/PLAN_V2.md trước, sau đó CLAUDE.md, docs/CONTRACTS.md và docs/STATUS.md.
Bạn làm Lead. Dùng các ưu tiên, mốc và điều kiện nghiệm thu của v2.
Kiểm repo và thay đổi đang có. Đừng làm lại phần đã có bằng chứng còn hiệu lực.
Bắt đầu từ checklist 48 giờ, xử lý phần thiếu đầu tiên của mốc A, rồi B và C.
Giao tối đa ba tác vụ ghi song song vào các vùng file khác nhau. Nếu không có
subagent, làm tuần tự. Lead tự kiểm tra kết quả và cập nhật STATUS sau từng mốc.
Không để Colab hoặc Triton chặn nhánh CPU. Không chạy test cuối trước khi khóa
ứng viên. Không báo mock thành tích hợp thật hoặc báo số dev như số test.
Không ghi đè thay đổi của người khác, không tự push, trả phí hoặc mở dịch vụ ra ngoài.
Khi bị chặn, ghi bằng chứng và tiếp tục việc độc lập. Trước bàn giao, review lại
bằng ma trận tám nhóm, chạy từ môi trường sạch và báo rõ những phần còn thiếu.
```
