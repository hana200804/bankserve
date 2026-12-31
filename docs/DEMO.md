# Kịch bản demo 3 phút (`docs/DEMO.md`)

Mọi câu thử nghiệm dưới đây lấy từ bộ `40` câu tự viết trong `benchmarks/probe_vi.jsonl` (không trích câu nào từ tập dữ liệu gốc). Chạy toàn bộ trong Windows PowerShell tại thư mục gốc của repo.

## Chuẩn bị trước khi bấm giờ

Phần quay lui cần sẵn hai phiên bản. Cách tạo phiên bản thứ hai nằm ở mốc 2:15, hãy làm trước buổi trình bày.

Mở một cửa sổ PowerShell, bật UTF-8 và định nghĩa hàm gửi JSON UTF-8 ngắn gọn (tránh lỗi mã hóa tiếng Việt trên Windows PowerShell 5.1):

```powershell
$env:PYTHONUTF8 = "1"

function Invoke-Predict($text, $topK = 3) {
    $json = @{ text = $text; top_k = $topK } | ConvertTo-Json -Compress
    $bytes = [System.Text.Encoding]::UTF8.GetBytes($json)
    Invoke-RestMethod -Method Post -Uri "http://127.0.0.1:8088/v1/predict" `
        -ContentType "application/json; charset=utf-8" -Body $bytes | ConvertTo-Json -Depth 4
}
```

## Mốc 0:00 – 0:45 | Khởi chạy demo và kiểm tra sẵn sàng

Hãy chạy lệnh `demo` dưới đây một lần trước buổi trình bày. Lần đầu trên máy trống mất từ nửa phút tới hai phút vì phải tải dữ liệu và huấn luyện.

Chạy một lệnh duy nhất để chuẩn bị/tái sử dụng model CE FP32 (seed 42), đăng ký MLflow, smoke test và mở API tại `127.0.0.1:8088`:

```powershell
uv run --no-sync python -m bankserve demo --backend ort
Invoke-RestMethod -Uri "http://127.0.0.1:8088/health/ready"
uv run --no-sync python -m bankserve smoke --backend ort
```

Điểm cần chỉ ra: `/health/ready` trả đúng `model_version`, `backend: "ort"` và `bundle_sha256` đã ghim trong `releases/current.json`.

## Mốc 0:45 – 1:15 | Gửi câu đúng (vào tuyến `suggest`)

Dùng câu `O01` trong `benchmarks/probe_vi.jsonl`:

```powershell
Invoke-Predict "Tôi muốn đặt lệnh nạp tự động mỗi khi số dư xuống dưới một trăm nghìn, chỉnh ở đâu?"
```

Kỳ vọng trên `ce-s42` FP32 (ngưỡng `0,6100`):
- Nhãn đứng đầu: `automatic_top_up`
- Điểm softmax: khoảng `0,9543`
- Tuyến: `suggest`

## Mốc 1:15 – 1:45 | Câu không dấu được chuyển nhân viên (`human_review`)

Dùng câu `I01` trong `benchmarks/probe_vi.jsonl`:

```powershell
Invoke-Predict "Quen mat ma vao app roi, gio minh dat lai ma dang nhap kieu gi vay ad?"
```

Kỳ vọng trên `ce-s42` FP32:
- Vì từ tiếng Việt không dấu nằm ngoài từ vựng có dấu của TF-IDF, điểm softmax thấp (khoảng `0,0694` < `0,6100`).
- Tuyến: `human_review` — hệ thống chuyển cho nhân viên thay vì đưa ra gợi ý sai.

## Mốc 1:45 – 2:15 | Câu phủ định: model sai, luật chặn lại

Dùng câu `N04` trong `benchmarks/probe_vi.jsonl`:

```powershell
Invoke-Predict "Không có khoản nào bị tính hai lần, tôi vừa đối chiếu xong."
```

Kỳ vọng trên `ce-s42` FP32:
- Nhãn đứng đầu: `transaction_charged_twice`, điểm khoảng `0,9741`. Model vẫn rất chắc chắn dù câu có chữ "Không". Bỏ chữ đó đi, nhãn không đổi và điểm chỉ tăng lên khoảng `0,980`.
- Tuyến: `human_review`, vì luật nhận ra câu phủ định.

Điểm cần nói thẳng: luật chỉ bắt được một phần. Trong 14 câu khó bắt buộc chuyển nhân viên, hệ thống chuyển đúng 8. Vì vậy sản phẩm chỉ dùng để gợi ý cho nhân viên xem lại.

## Mốc 2:15 – 2:45 | Diễn tập quay lui (`rollback`) và dừng dịch vụ

> `rollback` cần ít nhất hai phiên bản đã từng phát hành. Nếu máy mới chỉ chạy `demo`, hãy phát hành bản được chọn `small96` INT8 trước khi demo. Lệnh đầu huấn luyện mọi biến thể trên ba seed, mất hai tới bốn phút. Không có `private/teacher_bundle` thì nó bỏ qua distillation.
>
> ```powershell
> uv run --no-sync python -m bankserve.train.experiments
> uv run --no-sync python -c "from pathlib import Path; from bankserve.release import bundle, registry; run = Path('artifacts/runs/small96-s42'); b = bundle.build_bundle(run, 'int8', Path('artifacts/bundles/small96-int8')); v = registry.register(b, run); registry.set_alias('candidate', v); print('candidate =', v)"
> uv run --no-sync python -m bankserve promote --alias candidate
> ```
>
> `promote` in `Release gate PASS decision: no` vì bản này chỉ được phép dùng ở phạm vi `staff_review`. Đây là kết quả đúng.

Trong lúc demo, kiểm tra phiên bản đang chạy, quay lui về bản trước, xác nhận lại qua API rồi dừng sạch dịch vụ:

```powershell
Get-Content releases\current.json
uv run --no-sync python -m bankserve rollback
Invoke-RestMethod -Uri "http://127.0.0.1:8088/health/ready"
uv run --no-sync python -m bankserve smoke --backend ort
uv run --no-sync python -m bankserve stop
```

## Mốc 2:45 – 3:00 | Tóm tắt giới hạn

- Dữ liệu là tập công khai đã dịch (`GreenNode/banking77-vn`, CC BY-NC-SA 4.0), không đại diện cho khách hàng của bất kỳ ngân hàng nào.
- Mô hình chỉ gợi ý tuyến hỗ trợ; không thực hiện giao dịch, xác thực hay quyết định tín dụng.
- Điểm yếu đã ghi nhận: câu phủ định, câu đa ý định, tiếng Việt không dấu/viết tắt; điểm softmax chưa hiệu chỉnh và không phải bộ phát hiện ngoài miền.
- Kết quả chính: test macro-F1 `0,8994`, p95 `6,2` ms ở 50 yêu cầu/giây, 1.438 phản hồi/giây ở 32 yêu cầu đồng thời. Chi tiết ở [RESULTS.md](RESULTS.md).
