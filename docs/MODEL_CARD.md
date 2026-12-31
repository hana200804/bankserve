# Model Card — `bankserve` (Phân loại ý định hỗ trợ ngân hàng tiếng Việt)

## 1. Mục đích sử dụng

Mô hình phân loại câu hỏi hỗ trợ ngân hàng tiếng Việt vào **77 nhãn ý định** và đưa ra một trong hai tuyến điều phối:

- `suggest`: gợi ý nhóm hỗ trợ kèm danh sách nhãn và điểm softmax.
- `human_review`: chuyển cho nhân viên khi điểm thấp, khi câu có dấu hiệu phủ định hoặc hai yêu cầu, hoặc khi không có từ nào thuộc từ vựng.

**Bản phát hành:** `small96` INT8, seed 42, phiên bản 4, gói `6ce38285f345…`, ngưỡng 0,6477. **Phạm vi:** chỉ gợi ý cho nhân viên xem lại (`staff_review`), không gợi ý tự động cho khách hàng.

Dữ liệu huấn luyện là tập công khai đã dịch (`GreenNode/banking77-vn`), **không đại diện cho khách hàng của bất kỳ ngân hàng nào**. Mô hình được xây dựng cho mục tiêu kỹ thuật và thử nghiệm trên CPU.

## 2. Ngoài phạm vi

- Không thực hiện giao dịch, khóa/mở thẻ, xác thực danh tính hay quyết định tín dụng.
- Không tự trả lời trực tiếp cho khách hàng cuối mà không có bước kiểm tra nghiệp vụ.
- Không dùng cho mục đích thương mại vì dữ liệu nguồn mang giấy phép **CC BY-NC-SA 4.0**.
- Không dùng điểm softmax làm bộ phát hiện câu ngoài miền (out-of-domain) hay bộ lọc an toàn.

## 3. Dữ liệu và tiền xử lý

- **Nguồn:** `GreenNode/banking77-vn`, revision `42541b07c25a49604be129fba6d70b752be229c1` (chi tiết tại [docs/DATA.md](DATA.md)).
- **Chia tập:** `7.814` train / `1.379` dev / `2.378` test (đủ 77 lớp ở train và dev; 0 câu trùng lặp giữa các tập theo cả khóa VI và EN). Split `test` được chấm đúng một lần sau khi khóa model.
- **Chuẩn hóa (`nfc-lower-ws-v1`):** chuẩn hóa Unicode NFC, đưa về chữ thường và gộp khoảng trắng thừa.
- **Đặc trưng:** TF-IDF n-gram `(1, 2)`, `max_features=8192`, `sublinear_tf=True`, chuẩn hóa L2, `dtype=float32`. Chỉ fit trên `train`; khi phục vụ chỉ dùng NumPy với từ vựng JSON và vector IDF đã đóng gói cùng phiên bản.

## 4. Cách huấn luyện

- **Kiến trúc Student MLP (`src/bankserve/train/mlp.py`):**
  `Linear(8192, 128) -> ReLU -> Dropout(0.2) -> Linear(128, 77)`. Bản phát hành `small96` dùng 96 neuron ẩn thay cho 128 và huấn luyện 13 epoch, các thiết lập khác giữ nguyên.
- **Tối ưu:** `AdamW`, learning rate `0,003`, hàm mất mát Cross-Entropy, batch size `128`, `10` epoch (CPU đơn luồng `torch.set_num_threads(1)` để tái lập).
- **Chọn checkpoint:** lưu epoch có `dev macro-F1` cao nhất (tính trên toàn bộ `1.379` câu dev, đủ `77` lớp trước khi chuyển tuyến).
- **Lặp theo seed:** giữ cố định split ở seed `42`, đổi seed huấn luyện `42, 43, 44` để ghi nhận độ dao động.
- **Baseline đối chứng:** `LinearSVC` trên cùng TF-IDF đạt dev macro-F1 `0,877829` và accuracy `0,8782` (`docs/STATUS.md`, `artifacts/baseline/data_g1_dev.json`).
- **Teacher (`FacebookAI/xlm-roberta-base`):** huấn luyện trên GPU Colab `Tesla T4` (`fp16`, `max_tokens=128`, `lr=2e-5`, `micro_batch=8`, `accumulate=4`, seed `42`, cắt `1/7.814` câu train và `0/1.379` câu dev). Hai lượt chạy dùng cùng mã nguồn trên cùng split: bản `4` epoch theo kế hoạch ban đầu mất `610` giây (dev macro-F1 `0,7159`, accuracy `0,7708`); bản `10` epoch — tăng vượt mức `4` epoch ban đầu theo quyết định của chủ dự án ngày `2026-12-30`, sau khi thấy bản `4` epoch chưa hội tụ — mất `1.605` giây (dev macro-F1 `0,9010`, accuracy `0,8992`).
- **Distillation (`kd`):** cùng kiến trúc student MLP `128` ẩn và 3 seed `42, 43, 44`, chưng cất từ logits của teacher với nhiệt độ `T = 2` và trọng số `alpha = 0,5`.
- **Ghi chú mã nguồn:** toàn bộ các lượt chạy student (`ce`, `ce-continued`, `pruned`, `small96`, `kd`) đã được huấn luyện lại trên cùng một mã nguồn đóng băng (`code_sha256` bắt đầu bằng `5fd46159`). Trọng số và file ONNX giống hệt lượt huấn luyện ở v1, chỉ ngưỡng thay đổi.

## 5. Kết quả trên tập dev theo 3 seed (`ce` FP32)

| Seed | Best epoch | Dev macro-F1 | Dev accuracy | Dev top-3 accuracy | Ngưỡng (`threshold`) | Coverage (`suggested / 1.379`) | Accuracy nhóm `suggest` (`đúng / suggested`) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 42 | 7 | `0,8837` | `0,8789` | `0,9681` | `0,6100` | `80,49%` (`1.110 / 1.379`) | `95,05%` (`1.055 / 1.110`) |
| 43 | 8 | `0,8788` | `0,8782` | `0,9623` | `0,6377` | `79,77%` (`1.100 / 1.379`) | `95,00%` (`1.045 / 1.100`) |
| 44 | 8 | `0,8832` | `0,8818` | `0,9645` | `0,6606` | `79,33%` (`1.094 / 1.379`) | `95,06%` (`1.040 / 1.094`) |
| **Trung bình (min–max)** | – | **`0,8819`** (`0,8788–0,8837`) | **`0,8796`** (`0,8782–0,8818`) | **`0,9650`** (`0,9623–0,9681`) | – | **`79,86%`** (`79,33%–80,49%`) | ≥ `95,0%` |

Bản phát hành `small96` INT8 seed 42, chạy từng câu: macro-F1 `0,8833`, accuracy `0,8782`, coverage `80,49%` (`1.110 / 1.379`), gợi ý đúng `95,14%` (`1.056 / 1.110`).

Kết quả trên tập `test`:

| Model | Macro-F1 | Accuracy | Top-3 | Coverage | Gợi ý đúng |
|---|---:|---:|---:|---:|---:|
| `LinearSVC` | 0,9012 | 0,9071 | 0,9647 | – | – |
| `ce` FP32 | 0,8997 | 0,9045 | 0,9786 | 83,3% | 1.908/1.981 = 96,31% |
| **`small96` INT8 (được chọn)** | 0,8994 | 0,9054 | 0,9773 | 83,6% | 1.909/1.989 = 95,98% |

## 6. Ngưỡng quyết định và đường cong coverage

Ngưỡng được chọn tự động trên tập `dev` (`select_threshold` trong `src/bankserve/train/metrics.py`): tìm coverage lớn nhất sao cho accuracy của nhóm `suggest` đạt tối thiểu `95%` (mục tiêu coverage ≥ `50%`). Ngưỡng được chọn trên những câu mà luật chuyển nhân viên cho đi qua, còn coverage tính trên toàn bộ dev. Bản INT8 dùng ngưỡng của bản FP32 cùng lần huấn luyện. Giá trị ngưỡng lấy ở điểm giữa giữa mẫu cuối cùng được gợi ý và mẫu kế tiếp để hạn chế lật tuyến do sai số làm tròn khi export. Nếu vector TF-IDF toàn 0, API trả ngay `human_review` với `predictions: []` mà không gọi mô hình.

Một số điểm trên đường cong ngưỡng của `small96-s42` FP32 (`artifacts/runs/small96-s42/metrics.json`):

| Ngưỡng softmax | Coverage trên dev | Accuracy nhóm `suggest` |
|---:|---:|---:|
| `0,9462` | `50,83%` | `99,00%` |
| `0,8095` | `70,27%` | `97,01%` |
| `0,6947` | `78,03%` | `95,63%` |
| **`0,6477` (chọn)** | **`80,64%`** | **`95,05%`** |
| `0,5430` | `85,79%` | `93,07%` |
| `0,1208` | `95,58%` | `87,86%` |

Dòng cuối không đạt 100% vì các câu bị luật chuyển nhân viên không bao giờ được gợi ý.

## 7. FP32 so với INT8

Mô hình được xuất sang ONNX opset `18`, IR `10`. Bản `INT8` dùng lượng tử hóa động `QInt8` của ONNX Runtime (`DynamicQuantizeLinear` + `MatMulInteger`), giúp giảm kích thước tệp ONNX từ **`4.236.509` byte** xuống **`1.062.775` byte** (giảm khoảng 74,9%).

- **Đối chiếu FP32 với PyTorch (`ce-s42`, dev `1.379` câu):** trên cả `B = 1, 8, 32` và 3 thứ tự (`as_is`, `reversed`, `shuffled`), sai lệch logit tối đa là `4,77e-6`, sai lệch score tối đa `3,58e-7`, `0` câu đổi top-1 và `0` câu đổi route.
- **So sánh FP32 và INT8 trên 3 seed (`B = 1`):** macro-F1 trung bình giảm nhẹ từ `0,8819` xuống `0,8811` (`-0,0008`); tỷ lệ đổi route so với `ce` FP32 trung bình `0,17%` (`0,15%–0,22%`).
- **Độ nhạy theo batch của INT8 (`ce-s42`, `artifacts/runs/ce-s42/export_report.json`):** vì `DynamicQuantizeLinear` chọn scale chung cho cả batch, điểm số của một câu thay đổi theo các câu ghép cùng batch:

| Cấu hình chạy `ce-s42` INT8 | Macro-F1 | Đổi top-1 so với FP32 | Đổi route so với FP32 | Đổi top-1 so với chạy đơn (`B=1`) | Đổi route so với chạy đơn (`B=1`) |
|---|---:|---:|---:|---:|---:|
| `B = 1` (`as_is` / `reversed` / `shuffled`) | `0,8820` | `3` | `2` | `0` | `0` |
| `B = 8` (`as_is` / `reversed` / `shuffled`) | `0,8816` / `0,8822` / `0,8822` | `3` / `3` / `3` | `1` / `1` / `0` | `2` / `2` / `2` | `3` / `3` / `2` |
| `B = 32` (`as_is` / `reversed` / `shuffled`) | `0,8830` / `0,8823` / `0,8812` | `2` / `2` / `4` | `1` / `2` / `1` | `1` / `3` / `1` | `1` / `2` / `3` |

Bản phát hành `small96` INT8 chạy từng câu không đổi top-1 câu nào so với FP32, đổi route 4/1.379 câu. Khi ghép batch, tối đa 3 câu đổi route so với chạy đơn. API luôn gửi từng câu một nên không gặp vấn đề này. Không bật ghép batch của Triton cho bản INT8.

INT8 nhanh hơn FP32 khoảng 10% ở 32 yêu cầu đồng thời, xem [RESULTS.md](RESULTS.md).

## 8. Pruning và đối chứng

Thử nghiệm cắt cấu trúc (`pruned`) xếp hạng 128 neuron ẩn của checkpoint `ce` theo chuẩn L1 trọng số đầu vào (`W1`), cắt thật 25% neuron thấp nhất để dựng mạng `96` neuron, rồi fine-tune thêm `3` epoch với AdamW lr `0,0003`.

Để đối chứng công bằng, dự án chạy thêm hai biến thể trên cùng 3 seed (`42, 43, 44`):

- `ce-continued`: giữ nguyên `128` neuron của `ce`, fine-tune thêm `3` epoch cùng lr `0,0003`.
- `small96`: dựng mạng `96` neuron và train từ đầu đủ `13` epoch (`10 + 3`).

| Biến thể (FP32) | Macro-F1 trung bình (min–max) | Chênh macro-F1 so với `ce` (per seed: 42 / 43 / 44) | Coverage ngưỡng riêng | Coverage dùng ngưỡng `ce` | Đổi route so với `ce` | Kích thước FP32 / INT8 (byte) |
|---|---:|---|---:|---:|---:|---:|
| `ce` (128 ẩn) | `0,8819` (`0,8788–0,8837`) | đối chứng | `79,86%` | `79,86%` | `0,00%` | `4.236.509` / `1.062.775` |
| `ce-continued` (128 ẩn) | `0,8825` (`0,8822–0,8828`) | `+0,0006` (`-0,0009` / `+0,0034` / `-0,0007`) | `80,83%` | `80,95%` | `3,17%` | `4.236.509` / `1.062.775` |
| `pruned` (96 ẩn, cắt 25%) | `0,8805` (`0,8766–0,8852`) | `-0,0014` (`-0,0071` / `+0,0009` / `+0,0020`) | `78,15%` | `71,69%` | `8,80%` | `3.177.941` / `798.030` |
| `small96` (96 ẩn, từ đầu) | `0,8844` (`0,8833–0,8855`) | `+0,0025` (`-0,0004` / `+0,0056` / `+0,0023`) | `80,95%` | `80,86%` | `5,63%` | `3.177.941` / `798.030` |

**Kết quả âm cần ghi nhận:**

- Ngay sau khi cắt (trước fine-tune), macro-F1 của `pruned` tụt xuống `0,8543 / 0,8579 / 0,8610`.
- Sau fine-tune, `pruned` vẫn **thua `small96` ở cả 3 seed** (trung bình `-0,0039`, từng seed `-0,0067 / -0,0047 / -0,0004`).
- Ở seed `42`, `pruned` giảm `0,0071` macro-F1 so với `ce`, vượt giới hạn cho phép `0,005`.
- Nếu giữ nguyên ngưỡng của `ce`, coverage của `pruned` tụt từ `79,86%` xuống `71,69%` và `8,80%` câu bị đổi route.

Vì vậy, pruning theo chuẩn L1 trên MLP này không vượt trội so với huấn luyện mạng `96` neuron từ đầu.

## 9. Distillation (`kd`)

Student `kd` giữ nguyên kiến trúc `128` neuron ẩn và kích thước ONNX của `ce` (`4.236.509` byte FP32 / `1.062.775` byte INT8), huấn luyện qua 3 seed (`42, 43, 44`) với `T = 2`, `alpha = 0,5` từ hai bản teacher `4` epoch và `10` epoch.

| Biến thể (FP32) | Macro-F1 trung bình (min–max) | Chênh macro-F1 so với `ce` (per seed: 42 / 43 / 44) | Coverage ngưỡng riêng | Coverage dùng ngưỡng `ce` | Đổi route so với `ce` |
|---|---:|---|---:|---:|---:|
| `ce` (128 ẩn, đối chứng) | `0,8819` (`0,8788–0,8837`) | đối chứng | `79,86%` | `79,86%` | `0,00%` |
| `kd` — teacher 10 epoch (`0,9010`) | `0,8779` (`0,8736–0,8808`) | `-0,0040` (`-0,0101` / `+0,0006` / `-0,0024`) | `77,83%` (`77,52%–78,10%`) | `64,10%` | `16,29%` |
| `kd` — teacher 4 epoch (`0,7159`) | `0,8735` (`0,8717–0,8759`) | `-0,0084` (`-0,0121` / `-0,0059` / `-0,0073`) | `76,21%` (`74,26%–77,96%`) | `40,63%` | `39,23%` |

**Kết quả âm cần ghi nhận:**

- Dù bản thân teacher `10` epoch đạt dev macro-F1 `0,9010`, `kd` FP32 chỉ thắng `ce` ở `1/3` seed (`+0,0006` ở seed `43`) và giảm `0,0101` ở seed `42`. Bản `kd` INT8 (teacher `10` epoch) đạt macro-F1 `0,8770` (`0,8731–0,8808`), coverage ngưỡng riêng `77,88%` (`77,59%–78,10%`), coverage dùng ngưỡng `ce` `64,13%`, đổi route `16,32%`.
- Với teacher `4` epoch (`0,7159`), `kd` FP32 thua `ce` ở cả `3/3` seed (trung bình `-0,0084`, vượt mức chênh tối đa `0,005` nên bị loại theo quy tắc chọn ở [docs/STATUS.md](STATUS.md)).
- Coverage của `kd` thấp hơn `ce` ở cả hai cách chọn ngưỡng. Với ngưỡng riêng: `77,83%` (teacher 10 epoch) và `76,21%` (teacher 4 epoch), `ce` đạt `79,86%`. Nếu giữ ngưỡng của `ce`: `64,10%` và `40,63%`, đổi route `16,29%` và `39,23%`.
- Không biến thể nào thắng `ce` ở cả `3` seed, nên bản phát hành được chọn theo tốc độ và kích thước.

## 10. Hai bộ câu tự viết

Cả hai bộ khóa SHA-256 trước khi chấm và **không dùng để chỉnh model hay ngưỡng**. Luật chuyển nhân viên được viết sau khi đã thấy kết quả của bộ 40 câu, nhưng trước khi chấm bộ 60 câu. Vì vậy chỉ bộ 60 câu cho đánh giá khách quan về luật.

**40 câu kiểm tra định tính** (`benchmarks/probe_vi.jsonl`), 5 nhóm × 8 câu, kết quả của bản phát hành:

| Nhóm | Đúng nhãn | Đúng tuyến | Gợi ý sai / tổng gợi ý |
|---|---:|---:|---:|
| Câu chuẩn | 7/8 | 4/8 | 0/4 |
| Không dấu, viết tắt | 1/8 | 0/8 | 0/0 |
| Câu phủ định | 2/4 | 6/8 | 0/2 |
| Mơ hồ, nhiều ý định | – | 4/8 | 4/4 |
| Ngoài miền | – | 7/8 | 1/1 |
| **Tổng** | **10/20** | **21/40** | **5/11** |

Trước khi có luật chuyển nhân viên, `ce` FP32 gợi ý sai 9/15. Có luật, `ce` FP32 gợi ý sai 6/12.

**60 câu khó** (`benchmarks/hard_cases_vi.jsonl`): bản phát hành đi đúng hướng 42/60, chuyển đúng 8/14 câu bắt buộc. Bảng theo nhóm ở [RESULTS.md](RESULTS.md).

## 11. Giới hạn đã biết

1. **Câu phủ định:** TF-IDF (1, 2)-gram không hiểu cấu trúc phủ định nên dễ gắn nhãn sai với độ tự tin cao (ví dụ câu “Không có khoản nào bị tính hai lần…” đạt điểm `0,9825`). Luật `needs_person` chuyển câu này cho nhân viên, nhưng 6/15 câu phủ định trong bộ câu khó vẫn lọt.
2. **Câu đa ý định và mơ hồ:** bài toán là phân loại đơn nhãn; khi người dùng hỏi hai vấn đề trong cùng một câu, mô hình vẫn chọn một nhãn duy nhất và nhiều lần vượt ngưỡng `suggest` (`8/15` câu hai yêu cầu trong bộ câu khó).
3. **Tiếng Việt không dấu và tiếng lóng:** từ vựng TF-IDF học trên tiếng Việt có dấu; khi gặp câu không dấu hoặc viết tắt (`ck`, `tk`, `ko`, `dc`), phần lớn token nằm ngoài từ vựng nên mô hình đoán sai (`1/8`) và đẩy toàn bộ `8/8` câu về `human_review`.
4. **Softmax chưa hiệu chỉnh và không phải OOD detector:** giá trị `score` không phải xác suất thật đã hiệu chỉnh, và không đủ để chặn chắc chắn các câu ngoài miền ngân hàng khi câu đó tình cờ chứa từ trùng với từ vựng ngân hàng.
