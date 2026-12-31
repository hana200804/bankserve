# Kết quả

Báo cáo của lượt đo và lượt chấm cuối, ngày 31/12/2026. Mọi con số lấy từ mã trong repo. Thư mục nguồn nằm trong `artifacts/` trên máy đo, ngoài Git.

## Kết luận

Bản được chọn là **`small96` INT8, chạy trực tiếp bằng ONNX Runtime**.

- Chất lượng ngang bản đối chứng `ce`. Trên tập test: macro-F1 0,8994 so với 0,8997.
- Phục vụ 1.438 yêu cầu mỗi giây khi có 32 yêu cầu đồng thời, p95 27,5 ms. Ở 50 yêu cầu mỗi giây, p95 là 6,2 ms, mục tiêu là 50 ms.
- Gói model nặng 1,01 MB, bản đối chứng nặng 4,45 MB.
- **Chỉ dùng để gợi ý cho nhân viên xem lại.** Trong 14 câu khó bắt buộc phải chuyển cho nhân viên, hệ thống chỉ chuyển đúng 8.

`LinearSVC`, model đơn giản nhất, đạt macro-F1 0,9012 trên tập test, nhỉnh hơn cả hai mạng nơ-ron. Dự án dùng mạng nơ-ron để có điểm softmax cho việc chuyển tuyến và để thử INT8, pruning, distillation, chứ không phải vì nó phân loại tốt hơn.

## 1. Chất lượng trên tập dev

1.379 câu, 77 nhãn. Với các mạng nơ-ron nhỏ, mỗi ô là trung bình của ba lần huấn luyện (seed 42, 43, 44), trong ngoặc là khoảng thấp nhất và cao nhất. `LinearSVC` và teacher chỉ có một lần. Coverage là tỷ lệ câu được gợi ý, đã tính cả các luật chuyển nhân viên. Ngưỡng được chọn trên bản FP32 sao cho ít nhất 95% gợi ý đúng, bản INT8 dùng lại ngưỡng đó. Vì vậy 7 trên 18 lượt INT8 thấp hơn 95% một chút, thấp nhất là 94,85%. Bản được chọn đạt 95,14%.

| Biến thể | Định dạng | Macro-F1 | Accuracy | Coverage | File ONNX |
|---|---|---:|---:|---:|---:|
| `LinearSVC` (mốc so sánh) | – | 0,8778 | 0,8782 | – | – |
| `ce`, 128 neuron | FP32 | 0,8819 (0,8788–0,8837) | 0,8796 (0,8782–0,8818) | 79,9% (79,3%–80,5%) | 4.236.509 byte |
| `ce`, 128 neuron | INT8 | 0,8811 (0,8780–0,8832) | 0,8789 (0,8774–0,8818) | 79,8% (79,4%–80,5%) | 1.062.775 byte |
| `ce-continued`, train thêm 3 epoch | FP32 | 0,8825 (0,8822–0,8828) | 0,8801 (0,8796–0,8803) | 80,8% (80,1%–81,7%) | 4.236.509 byte |
| `ce-continued`, train thêm 3 epoch | INT8 | 0,8822 (0,8815–0,8825) | 0,8796 (0,8789–0,8803) | 80,9% (80,2%–81,8%) | 1.062.775 byte |
| `pruned`, cắt còn 96 neuron | FP32 | 0,8805 (0,8766–0,8852) | 0,8772 (0,8724–0,8832) | 78,1% (76,5%–79,3%) | 3.177.941 byte |
| `pruned`, cắt còn 96 neuron | INT8 | 0,8808 (0,8768–0,8861) | 0,8774 (0,8724–0,8840) | 78,2% (76,5%–79,2%) | 798.030 byte |
| `small96`, 96 neuron từ đầu | FP32 | 0,8844 (0,8833–0,8855) | 0,8811 (0,8782–0,8847) | 81,0% (80,6%–81,6%) | 3.177.941 byte |
| `small96`, 96 neuron từ đầu | INT8 | 0,8845 (0,8833–0,8855) | 0,8813 (0,8782–0,8847) | 80,9% (80,5%–81,5%) | 798.030 byte |
| `kd`, teacher 10 epoch | FP32 | 0,8779 (0,8736–0,8808) | 0,8774 (0,8767–0,8789) | 77,8% (77,5%–78,1%) | 4.236.509 byte |
| `kd`, teacher 10 epoch | INT8 | 0,8770 (0,8731–0,8808) | 0,8765 (0,8745–0,8789) | 77,9% (77,6%–78,1%) | 1.062.775 byte |
| `kd`, teacher 4 epoch | FP32 | 0,8735 (0,8717–0,8759) | 0,8760 (0,8731–0,8796) | 76,2% (74,3%–78,0%) | 4.236.509 byte |
| `kd`, teacher 4 epoch | INT8 | 0,8741 (0,8722–0,8761) | 0,8767 (0,8731–0,8811) | 76,2% (74,3%–77,8%) | 1.062.775 byte |
| Teacher XLM-R, 4 epoch | FP32 | 0,7159 | 0,7708 | – | – |
| Teacher XLM-R, 10 epoch | FP32 | 0,9010 | 0,8992 | – | – |

Không biến thể nào thắng `ce` ở cả ba seed, nên theo [quy tắc ghi trước](STATUS.md) các bản được coi là ngang nhau và chọn theo tốc độ, bộ nhớ. `kd` với teacher 4 epoch bị loại vì thấp hơn `ce` 0,0084.

## 2. Tốc độ qua HTTP

Laptop i5-11400H, Windows 11, cắm sạc, Docker 29.8.2. Mỗi cấu hình có 3 CPU và 1,5 GB RAM, một worker, ONNX Runtime một luồng, không cache. Mỗi mức tải làm nóng 15 giây rồi đo 60 giây, ba lượt xen kẽ. Bảng ghi trung vị và khoảng của ba lượt. Không có yêu cầu nào lỗi trong 54 lượt đo. CPU và RAM tính trên toàn bộ container phục vụ.

**32 yêu cầu đồng thời**

| Model | Cách phục vụ | Phản hồi/giây | p50 (ms) | p95 (ms) | p99 (ms) | CPU (nhân) | RAM (MB) |
|---|---|---:|---:|---:|---:|---:|---:|
| `ce` | ORT, FP32 | 1.277 (1.264–1.278) | 24,1 (24,1–24,3) | 30,6 (30,6–31,8) | 44,5 (44,5–44,8) | 1,26 (1,25–1,26) | 75,0 (75,0–75,4) |
| `ce` | ORT, INT8 | 1.417 (1.415–1.425) | 21,6 (21,6–21,7) | 27,8 (27,4–27,9) | 42,2 (41,9–42,5) | 1,13 (1,13–1,13) | 63,4 (63,4–63,7) |
| `ce` | Triton, FP32, không ghép batch | 1.165 (1.155–1.190) | 26,1 (25,6–26,3) | 36,7 (36,3–37,3) | 52,6 (49,8–53,1) | 1,77 (1,77–1,78) | 113,0 (110,6–115,3) |
| `ce` | Triton, FP32, ghép batch, chờ 2.000 µs | 1.266 (1.261–1.269) | 23,9 (23,8–23,9) | 33,7 (33,0–33,8) | 49,8 (49,5–50,2) | 1,54 (1,53–1,54) | 112,9 (112,4–113,3) |
| `small96` | ORT, FP32 | 1.310 (1.300–1.317) | 23,5 (23,3–23,7) | 29,7 (29,5–30,3) | 44,7 (44,0–44,8) | 1,21 (1,21–1,21) | 70,8 (70,8–71,1) |
| `small96` | ORT, INT8 | 1.438 (1.424–1.442) | 21,3 (21,2–21,4) | 27,5 (27,2–28,2) | 42,5 (42,3–42,8) | 1,12 (1,12–1,12) | 62,8 (62,6–63,1) |

**50 yêu cầu mỗi giây** (mục tiêu p95 ≤ 50 ms, lỗi < 0,1%)

| Model | Cách phục vụ | Phản hồi/giây | p50 (ms) | p95 (ms) | p99 (ms) | CPU (nhân) | RAM (MB) |
|---|---|---:|---:|---:|---:|---:|---:|
| `ce` | ORT, FP32 | 50 (50–50) | 3,6 (3,6–3,7) | 6,6 (6,4–6,6) | 7,1 (7,0–7,2) | 0,13 (0,13–0,13) | 75,3 (75,1–75,3) |
| `ce` | ORT, INT8 | 50 (50–50) | 3,4 (3,4–3,6) | 6,1 (6,0–6,1) | 6,6 (6,6–6,8) | 0,12 (0,12–0,12) | 63,8 (63,5–63,8) |
| `ce` | Triton, FP32, không ghép batch | 50 (50–50) | 3,7 (3,6–3,7) | 4,9 (4,8–5,0) | 5,5 (5,5–5,8) | 0,16 (0,16–0,16) | 109,4 (108,4–109,4) |
| `ce` | Triton, FP32, ghép batch, chờ 2.000 µs | 50 (50–50) | 5,8 (5,8–5,8) | 6,9 (6,9–7,0) | 7,8 (7,7–7,8) | 0,17 (0,17–0,17) | 108,1 (107,7–108,1) |
| `small96` | ORT, FP32 | 50 (50–50) | 3,8 (3,6–3,8) | 6,5 (6,2–6,6) | 7,2 (6,8–7,3) | 0,13 (0,12–0,14) | 70,8 (70,8–70,8) |
| `small96` | ORT, INT8 | 50 (50–50) | 3,5 (3,5–3,6) | 6,2 (6,1–6,3) | 6,7 (6,7–6,8) | 0,12 (0,12–0,12) | 62,9 (62,7–62,9) |

**400 yêu cầu mỗi giây**

| Model | Cách phục vụ | Phản hồi/giây | p50 (ms) | p95 (ms) | p99 (ms) | CPU (nhân) | RAM (MB) |
|---|---|---:|---:|---:|---:|---:|---:|
| `ce` | ORT, FP32 | 400 (400–400) | 1,9 (1,8–1,9) | 2,6 (2,6–2,8) | 3,2 (3,2–4,0) | 0,46 (0,45–0,48) | 75,0 (75,0–75,4) |
| `ce` | ORT, INT8 | 400 (400–400) | 1,6 (1,6–1,6) | 2,4 (2,4–2,4) | 3,0 (2,9–3,0) | 0,37 (0,37–0,38) | 63,8 (63,8–63,9) |
| `ce` | Triton, FP32, không ghép batch | 400 (400–400) | 2,6 (2,6–2,6) | 3,5 (3,5–3,7) | 5,3 (5,2–5,6) | 0,84 (0,82–0,85) | 109,2 (108,9–109,5) |
| `ce` | Triton, FP32, ghép batch, chờ 2.000 µs | 400 (400–400) | 4,9 (4,9–4,9) | 5,9 (5,8–5,9) | 7,5 (7,3–7,5) | 0,82 (0,81–0,82) | 108,5 (108,3–108,5) |
| `small96` | ORT, FP32 | 400 (400–400) | 1,8 (1,8–1,8) | 2,5 (2,5–2,6) | 3,1 (3,0–3,1) | 0,43 (0,42–0,43) | 70,8 (70,8–71,2) |
| `small96` | ORT, INT8 | 400 (400–400) | 1,6 (1,6–1,6) | 2,4 (2,4–2,4) | 2,9 (2,9–2,9) | 0,37 (0,37–0,37) | 63,1 (63,0–63,1) |

![p95 theo số phản hồi mỗi giây của ce](images/p95_ce.png)

![p95 theo số phản hồi mỗi giây của small96](images/p95_small96.png)

- Ở 32 yêu cầu đồng thời, INT8 nhanh hơn FP32 của cùng model khoảng 10% và dùng ít RAM hơn. Khoảng đo không chồng lấn.
- `small96` INT8 có trung vị cao nhất, nhưng khoảng đo chồng lấn với `ce` INT8, nên coi hai bản ngang nhau. Hai model được đo ở hai lượt liền nhau, không xen kẽ, nên không nên dựa vào chênh lệch 1–2% này. `small96` được chọn vì nhỏ hơn.
- Ở 50 yêu cầu mỗi giây p95 cao hơn ở 400. Chưa tìm nguyên nhân. Có thể do CPU hạ xung khi rảnh.

## 3. Triton và ghép batch

Số câu trung bình trong mỗi lần chạy model, tính từ bộ đếm của Triton:

| Tải | Không ghép | Chờ 2.000 µs |
|---|---:|---:|
| 50 yêu cầu/giây | 1,00 | 1,00 |
| 400 yêu cầu/giây | 1,00 | 1,29 |
| 32 yêu cầu đồng thời | 1,00 | 6,21 |

Ghép batch hoạt động thật và giúp Triton nhanh hơn 9% ở 32 yêu cầu đồng thời. Ở mức này, Triton có ghép batch và ONNX Runtime trực tiếp ngang nhau với cùng model FP32 (1.266 và 1.277 phản hồi/giây, khoảng đo chồng lấn), nhưng Triton tốn thêm CPU và khoảng 38 MB RAM. Ở tải thấp, ghép batch chỉ làm chậm thêm khoảng 2 ms vì phải chờ. Ngược lại, ở 50 yêu cầu mỗi giây Triton không ghép batch có p95 thấp nhất (4,9 ms, ONNX Runtime FP32 là 6,6 ms).

Một lượt thăm dò 20 giây gửi thẳng tensor qua gRPC, bỏ qua API, gợi ý chỗ cần tìm hiểu tiếp:

| Cách gọi, 32 yêu cầu đồng thời | Câu mỗi lần chạy | Phản hồi/giây | p95 |
|---|---:|---:|---:|
| gRPC, không ghép batch | 1,00 | 1.765 | 55,6 ms |
| gRPC, ghép batch, chờ 2.000 µs | 7,76 | 3.627 | 35,7 ms |
| HTTP, ghép batch, chờ 500 µs | 5,76 | 1.206 | 37,4 ms |

Gọi thẳng vào Triton, ghép batch tăng gấp đôi số phản hồi. Qua HTTP, cùng mức chờ 2.000 µs, lượt chính thức chỉ tăng 9%. Vậy chỗ nên tìm hiểu tiếp là đường HTTP, gồm API một worker, hàng đợi và mạng. Phép thử này chưa tách riêng được từng phần. Mỗi cấu hình chỉ chạy một lượt, dùng để chẩn đoán, không dùng để công bố tốc độ.

Với model nhỏ như thế này, ONNX Runtime trực tiếp là lựa chọn hợp lý. Triton đáng thử lại khi model nặng hơn hoặc có GPU.

## 4. Thời gian nằm ở đâu

Đo trong một tiến trình Python trên Windows, một luồng, không qua mạng. Chỉ nên so các số trong bảng này với nhau.

| Bước, một câu, p50 | `ce` | `small96` |
|---|---:|---:|
| Model, PyTorch | 127,6 µs | 101,5 µs |
| Model, ORT FP32 | 93,7 µs | 72,2 µs |
| Model, ORT INT8 | 31,9 µs | 25,6 µs |
| TF-IDF, scikit-learn | 249,2 µs | 248,7 µs |
| TF-IDF, bản tối ưu | 20,6 µs | 20,8 µs |
| Cả hai bước, scikit-learn + FP32 | 439,6 µs | 414,4 µs |
| Cả hai bước, tối ưu + INT8 | 86,3 µs | 76,8 µs |

Bản TF-IDF tối ưu nhanh hơn scikit-learn khoảng 12 lần, sai lệch vector lớn nhất 6e-8. Từ văn bản ra kết quả chỉ mất khoảng 0,08 ms, trong khi cả lượt HTTP mất vài mili giây. Vì vậy làm model nhanh hơn nữa sẽ không giúp nhiều, nên xem phần còn lại của đường HTTP trước.

## 5. Tải đột biến và chạy dài

Đo trên bản được chọn, không thuộc lượt đo chính thức.

| Bài thử | Kết quả |
|---|---|
| 50 → 250 → 50 yêu cầu/giây, ba lượt | Trả lời hết. p95 lúc đột biến 2,6–2,7 ms |
| 400 → 2.000 → 400 yêu cầu/giây, ba lượt | Trả lời 10.231–10.408 trên 20.000 câu trong 10 giây đột biến, p95 155–157 ms. Từ chối bằng mã 429 9.463–9.671 câu, 66–129 câu bộ tạo tải không gửi được. Không có lỗi 5xx hay quá hạn. Ổn định lại sau 1–6 giây |
| 50 yêu cầu/giây trong 20 phút, một lượt | 60.000/60.000 thành công. p95 từng phút 6,07–6,30 ms. RAM 60,5–61,0 MB, tăng 0,009 MB/phút |

Hai mươi phút chưa đủ để loại trừ rò rỉ bộ nhớ chậm.

## 6. Tập test

2.378 câu, chấm đúng một lần sau khi đã khóa model, ngưỡng và ghi quyết định vào Git (`54e507b`).

| Model | Macro-F1 | Accuracy | Top-3 | Coverage | Gợi ý đúng |
|---|---:|---:|---:|---:|---:|
| `LinearSVC` | 0,9012 | 0,9071 | 0,9647 | – | – |
| `ce` FP32 | 0,8997 | 0,9045 | 0,9786 | 83,3% | 1.908/1.981 = 96,31% |
| **`small96` INT8 (được chọn)** | 0,8994 | 0,9054 | 0,9773 | 83,6% | 1.909/1.989 = 95,98% |

Test cho điểm cao hơn dev ở cả ba model. Chênh lệch giữa ba model rất nhỏ, không kết luận được model nào tốt hơn. Các nhãn yếu nhất của bản được chọn: `balance_not_updated_after_bank_transfer` (nhận đúng 66%), `fiat_currency_support` (69%), `verify_my_identity` (69%).

## 7. Câu khó và phạm vi sử dụng

60 câu tự viết, khóa trước khi viết luật chuyển nhân viên.

| Nhóm | `ce` FP32, đi đúng hướng | `small96` INT8, đi đúng hướng |
|---|---:|---:|
| Câu phủ định | 9/15 | 9/15 |
| Hai yêu cầu trong một câu | 8/15 | 7/15 |
| Thiếu thông tin | 10/10 | 10/10 |
| Ngoài phạm vi ngân hàng | 7/10 | 7/10 |
| Câu thường có từ phủ định | 6/10 | 9/10 |
| **Tổng** | **40/60** | **42/60** |
| Trong đó bắt buộc chuyển nhân viên | 8/14 | 8/14 |

Cổng phát hành cho bản được chọn: 10 trên 11 kiểm tra đạt. Kiểm tra bị trượt là nhóm câu bắt buộc chuyển nhân viên, đúng 8/14. Kết quả là `FAIL` với phạm vi `staff_review`. Dự án không sửa luật theo 60 câu này, vì như vậy bộ câu sẽ hết giá trị kiểm tra.

## 8. Phát hành và quay lui

Chạy thật trên bản cài cục bộ:

1. Phát hành phiên bản 3 (`ce` FP32).
2. Đặt sẵn một gói phiên bản 4 bị đổi thứ tự nhãn. Lệnh phát hành từ chối, phiên bản 3 vẫn trả lời.
3. Phát hành phiên bản 4 thật (`small96` INT8).
4. Quay lui về 3, rồi phát hành lại 4. Mỗi bước đều kiểm phiên bản và hash qua API.

## 9. Kết quả âm

- **Pruning:** cắt 25% neuron rồi tinh chỉnh vẫn thua mạng 96 neuron huấn luyện từ đầu ở cả ba seed (FP32).
- **Distillation:** teacher đạt macro-F1 0,9010 nhưng student học theo chỉ thắng `ce` ở một trên ba seed.
- **Triton:** ở tải cao không nhanh hơn ONNX Runtime trực tiếp và tốn thêm CPU, RAM.
- **Mạng nơ-ron:** không phân loại tốt hơn `LinearSVC` trên tập test.

## 10. Giới hạn

- Dữ liệu dịch từ tiếng Anh, không đại diện cho khách hàng của ngân hàng nào.
- Đo trên một laptop, máy tạo tải và máy phục vụ là cùng một máy.
- Chỉ đo ba mức tải, chưa tìm mức chịu tải tối đa.
- Triton chỉ đo với `ce` FP32.
- Điểm softmax chưa hiệu chỉnh, không phải xác suất đúng.

## Nguồn số liệu

Repo này bắt đầu từ bản chụp mã nguồn ngày 31/12/2026. Mã commit và số PR trong tài liệu thuộc repo phát triển ban đầu, không mở công khai.

| Phần | Thư mục trong `artifacts/` |
|---|---|
| Chất lượng dev | `experiments/g4_dev.json`, `experiments/g4_dev_teacher4.json` |
| Tốc độ HTTP và Triton | `bench/20261230T200303Z-release` (`ce`), `bench/20261230T205005Z-release` (`small96`), mã `b357f8c` |
| Model riêng | `bench/20261230T214608Z-micro`, `bench/20261230T214745Z-micro` |
| gRPC và mức chờ 500 µs | `bench/20261230T214759Z-explore` |
| Đột biến và chạy dài | `bench/20261230T211348Z-explore`, `bench/20261230T212141Z-explore` |
| Tập test | `final/test.json` |
| Câu khó | `probe/hard-*.json` |
| Cổng phát hành | `gate/<hash gói>/` |
