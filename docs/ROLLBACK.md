# Hướng dẫn phát hành và quay lui (`docs/ROLLBACK.md`)

Tài liệu này mô tả hành vi thực tế của quy trình `promote` và `rollback` cục bộ trong `src/bankserve/release/deploy.py`.

> Mục 2 đến 5 mô tả backend `ort` (mặc định). Backend `triton` có trình tự khác, xem mục 6. Việc đổi alias trong MLflow tự nó không cập nhật backend nào.

## 1. Các tệp trạng thái cần biết

- `releases/current.json`: con trỏ phiên bản đang chạy, có dạng:
  `{"version": "2", "bundle_sha256": "<sha256>", "previous": "1"}` (`previous` có thể là `null`).
- `releases/<version>/bundle/`: bản artifact bất biến đã được kiểm toàn vẹn theo `manifest.json` (`model.onnx`, `vocab.json`, `idf.npy`, `labels.json`, `config.json`).
- `releases/server.json`: ghi lại `pid`, thời điểm tạo tiến trình (`created`), `port` và `settings` của server ORT đang được quản lý.
- `releases/.deploy.lock`: khóa tệp cấp hệ điều hành để tránh hai lệnh phát hành/quay lui/dừng chạy chồng lên nhau (tự giải phóng nếu tiến trình bị ngắt).
- `artifacts/mlflow/mlflow.db`: MLflow SQLite cục bộ lưu model `bank-intent` và 3 alias `candidate`, `champion`, `previous`. API đang phục vụ **không gọi MLflow khi xử lý request**, nên việc tắt MLflow không làm gián đoạn dịch vụ.

## 2. Lệnh phát hành (`promote`) và quay lui (`rollback`)

```powershell
$env:PYTHONUTF8 = "1"

# Kích hoạt phiên bản đang gắn alias candidate (hoặc champion / previous)
uv run --no-sync python -m bankserve promote --alias candidate

# Quay lui về phiên bản lưu ở trường "previous" trong releases/current.json
uv run --no-sync python -m bankserve rollback

# Dừng server ORT cục bộ đang được quản lý
uv run --no-sync python -m bankserve stop
```

### Trình tự thực hiện của `promote` (`deploy.py`)

1. Giữ khóa `releases/.deploy.lock` và phân giải alias trong MLflow thành số phiên bản (dạng số nguyên dương).
2. Kiểm tra điều kiện: `BANKSERVE_BACKEND` là `ort` hoặc không đặt, cổng chính (`8088`) và cổng tạm (`8089`) phải khác nhau, `timeout_s` hữu hạn và dương.
3. Đọc `releases/current.json` và trạng thái tiến trình trong `releases/server.json`. Nếu server cũ đang chạy, nạp sẵn bundle cũ để phục vụ khôi phục khi cần.
4. Gọi `registry.materialize(version, releases_dir)`: tải bundle từ MLflow vào thư mục tạm, xác minh `bundle_sha256` và SHA-256 của toàn bộ tệp trong `manifest.json`, rồi chuyển sang `releases/<version>/bundle/`.
5. Bật **instance tạm** trên cổng `8089` với `--release <version> --bundle-sha256 <sha>`.
6. Kiểm chứng trên cổng `8089` (`_verify`):
   - Chờ `GET /health/ready` trả HTTP `200` với đúng `model_version`, `backend: "ort"` và `bundle_sha256`.
   - Lấy một từ có `idf > 0` trong từ vựng (để bắt buộc chạy qua ONNX, không đi vào nhánh vector 0) và gọi `POST /v1/predict` `2` lần (1 lần warm-up, 1 lần smoke), kiểm HTTP `200`, đúng `model_version`, `backend` và nhãn hợp lệ.
   - Luôn dừng instance tạm ở cổng `8089` ngay sau bước này.
7. Chuyển cổng chính `8088` (có gián đoạn ngắn khi đổi tiến trình, **không hứa zero downtime**):
   - Ghi nguyên tử `releases/current.json` mới (giữ nguyên `previous` nếu promote lại đúng `old_version`, ngược lại đặt `previous = old_version`).
   - Dừng server cũ (gửi `CTRL_BREAK_EVENT` trên Windows hoặc `SIGTERM` trên Linux, chờ tối đa 5 giây trước khi cưỡng bức dừng, rồi xóa `server.json`).
   - Khởi động server mới trên cổng `8088`, chạy lại `_verify` và ghi `releases/server.json`.
   - Đồng bộ alias MLflow: `champion -> version` và `previous -> previous`.

### Trình tự thực hiện của `rollback` (`deploy.py`)

`rollback` giữ khóa `releases/.deploy.lock`, đọc `current["previous"]` từ `releases/current.json`, rồi chạy lại đúng quy trình ở trên cho phiên bản cũ đó. Điều này đảm bảo bản quay lui cũng được kiểm hash và chạy thử trên cổng tạm `8089` trước khi thay cổng chính `8088`.

## 3. Điều gì xảy ra khi từng bước lỗi

| Điểm xảy ra lỗi | Điều gì xảy ra với dịch vụ đang chạy | Trạng thái `current.json` và MLflow |
|---|---|---|
| Alias rỗng, `previous` là `null`, hoặc sai `BANKSERVE_BACKEND` | Không đụng tới server đang chạy | Không thay đổi |
| Cổng tạm `8089` đang bị chiếm | Không đụng tới server đang chạy | Không thay đổi |
| `materialize` thất bại (thiếu tệp, sai SHA-256, đổi thứ tự/thiếu nhãn, bundle hỏng) | Không đụng tới server đang chạy | Không thay đổi |
| Instance tạm `8089` thoát sớm, quá hạn `/health/ready`, sai version hoặc fail smoke | Instance tạm bị dừng; server chính `8088` giữ nguyên | Không thay đổi |
| Server chính mới `8088` không khởi động được hoặc fail `_verify` sau khi đã tắt server cũ | Tiến trình lỗi bị dừng và **server cũ được khởi động lại** với đúng cổng, cấu hình và bundle cũ | `releases/current.json` được khôi phục về nguyên trạng (hoặc xóa nếu trước đó chưa có); alias MLflow chưa đổi |
| Cập nhật alias MLflow (`champion` hoặc `previous`) bị lỗi ở bước cuối | Server mới ở `8088` bị dừng và **server cũ được khởi động lại** | `releases/current.json` và cả hai alias MLflow (`champion`, `previous`) được khôi phục về giá trị trước đó |

## 4. Cách kiểm version đang chạy

```powershell
# 1. Hỏi trực tiếp API đang chạy
Invoke-RestMethod -Uri "http://127.0.0.1:8088/health/ready"

# 2. Đọc con trỏ phát hành cục bộ
Get-Content releases\current.json

# 3. Đọc thông tin tiến trình được quản lý
Get-Content releases\server.json

# 4. Chạy smoke test đối chiếu API với releases/current.json
uv run --no-sync python -m bankserve smoke --backend ort
```

Kết quả `/health/ready` hợp lệ có dạng:

```json
{"model_version": "1", "backend": "ort", "bundle_sha256": "<sha256>"}
```

## 5. Cách xử lý bằng tay khi khôi phục tự động gặp sự cố

Trong trường hợp hiếm khi bước tự khôi phục cũng lỗi (ví dụ cổng `8088` bị tiến trình ngoài chiếm dụng, hết đĩa hoặc máy mất điện giữa chừng):

1. **Dừng dịch vụ đang được quản lý:**

```powershell
uv run --no-sync python -m bankserve stop
```

2. **Kiểm tra tiến trình còn giữ cổng `8088` hoặc `8089`:**

```powershell
Get-NetTCPConnection -LocalPort 8088,8089 -ErrorAction SilentlyContinue | Select-Object LocalAddress, LocalPort, State, OwningProcess
```

Nếu còn tiến trình `python` của `bankserve.api.server` bị treo, dừng đúng PID đó (`Stop-Process -Id <PID>`) và xóa `releases\server.json` nếu còn sót.

3. **Kiểm tra toàn vẹn bundle muốn khôi phục (ví dụ phiên bản `1`):**

```powershell
$env:PYTHONUTF8 = "1"
uv run --no-sync python -c "from pathlib import Path; from bankserve.contracts import load_bundle; b = load_bundle(Path('releases/1/bundle')); print(b.sha256)"
```

4. **Khôi phục dịch vụ:**
   - Nếu MLflow vẫn có alias `previous` đúng, chạy:

```powershell
uv run --no-sync python -m bankserve promote --alias previous
```

   - Nếu không thể dùng MLflow tại thời điểm sự cố, cập nhật `releases\current.json` với `version` và `bundle_sha256` đã kiểm ở bước 3, rồi khởi động trực tiếp server (chạy foreground trong terminal riêng):

```powershell
$env:PYTHONUTF8 = "1"
$env:BANKSERVE_BACKEND = "ort"
uv run --no-sync python -m bankserve.api.server --host 127.0.0.1 --port 8088
```

5. **Xác nhận lại bằng smoke test:**

```powershell
uv run --no-sync python -m bankserve smoke --backend ort
```

Sau khi dịch vụ ổn định, cập nhật lại alias `champion` trong MLflow (hoặc chạy `promote` lại khi MLflow hoạt động bình thường) để `current.json` và registry khớp nhau.

## 6. Phát hành và quay lui với Triton

Cần Docker đang chạy và hai image `bankserve-api:dev`, `bankserve-triton:26.12-cpu` đã dựng sẵn. Lệnh không tự dựng hay tải image.

```powershell
$env:BANKSERVE_BACKEND = "triton"
$env:BANKSERVE_TRITON_ADDRESS = "127.0.0.1:8002"
uv run --no-sync python -m bankserve promote --alias candidate
uv run --no-sync python -m bankserve rollback
uv run --no-sync python -m bankserve stop
```

Đổi backend: dừng dịch vụ cũ bằng `stop` với `BANKSERVE_BACKEND` của nó, rồi mới đổi biến và `promote`. `stop` chỉ dừng dịch vụ của backend đang đặt. `promote` với Triton từ chối chạy khi có một stack `bankserve-*` khác hoặc server ORT được quản lý. `promote` với ORT từ chối khi cổng `8088` bận.

Trình tự (`_deploy_triton`):

1. Kiểm hash bundle, tạo `releases/<version>/triton/` (batching tắt). Nếu thư mục đã có mà khác bundle thì từ chối.
2. Ghi `releases/.triton-transaction.json`: con trỏ cũ, alias cũ, trạng thái chạy cũ.
3. Khởi động lại Triton với version mới, kiểm Triton chỉ báo đúng version đó.
4. Chạy API tạm trên cổng `8089`, kiểm `/health/ready` và smoke.
5. Đổi `current.json`, khởi động lại API chính, kiểm lại, đổi alias, xóa file ở bước 2.

**Có gián đoạn.** Chỉ có một Triton, nên API đang chạy có thể trả lỗi từ bước 3 cho tới khi bước 5 xong. Khác với `ort`, ở đó server cũ vẫn phục vụ trong lúc thử bản mới.

| Lỗi | Kết quả |
|---|---|
| Bundle hỏng | Từ chối trước khi đụng tới container |
| Lỗi ở bước 3 đến 5 | Khôi phục lần lượt Triton, con trỏ, API và alias cũ, rồi báo lỗi gốc |
| Chính bước khôi phục lỗi | Dừng ngay tại đó và giữ `.triton-transaction.json`. Con trỏ và alias không đổi trước container tương ứng. Sửa nguyên nhân rồi chạy lại `promote` |
| Tiến trình `promote` chết giữa chừng | `.triton-transaction.json` còn lại. Lệnh `promote` hoặc `rollback` kế tiếp khôi phục bản cũ trước khi làm việc của nó. Vì vậy `rollback` lúc này lùi tiếp một bản nữa. `stop` tắt container, khôi phục con trỏ và alias cũ, không bật lại dịch vụ |

Sau khi tiến trình điều phối chết, chạy lệnh sau với cùng `BANKSERVE_BACKEND`, thư mục releases và registry. Lệnh khôi phục bản cũ rồi phát hành lại chính bản đó. Nếu tiến trình chết ngay trong lần phát hành đầu tiên thì chưa có `champion`: việc dọn dẹp vẫn xong, nhưng lệnh báo `alias champion has no version`. Khi đó dùng `--alias candidate`.

```powershell
uv run --no-sync python -m bankserve promote --alias champion
```

Diễn tập trên Triton thật với bundle giả (khoảng 4 phút, cần không có stack `bankserve-*` nào khác):

```powershell
$env:BANKSERVE_TRITON_DRILL = "1"
uv run --no-sync python -m pytest tests/release/test_triton_deploy.py -q -o faulthandler_timeout=600
```

## 7. Kiểm tra điều kiện phát hành

Chạy từ thư mục gốc của repo. Dùng bundle đã đóng gói cho ứng viên, kết quả probe `hard` của đúng bundle đó và thư mục đo chính thức bằng `benchmarks.bench --suite release`.

```powershell
$bundle = "artifacts/bundles/ce-s42-fp32-SHA_CUA_BUNDLE"
$benchmark = "artifacts/bench/MA_LUOT_DO-release"
uv run --no-sync python -m bankserve gate --run artifacts/runs/ce-s42 --bundle "$bundle" --benchmark "$benchmark" --target ort-fp32
```

Lệnh đọc `export_report.json` và `metrics.json` của run. Nó lấy macro-F1 ở batch 1 từ báo cáo export của ba seed 42, 43, 44, rồi so sánh với CE FP32 trên cùng tập dev. Dùng `--reference-runs` nếu các run CE nằm ở thư mục khác. Ứng viên phát hành dùng seed 42. Lệnh tính lại số câu gợi ý và số câu gợi ý đúng trên dev bằng đúng bundle, ngưỡng và quy tắc chuyển nhân viên của API, chạy từng câu. Khoảng Wilson 95% đi kèm accuracy để tham khảo.

Ở tải HTTP 50 yêu cầu/giây, cả ba lượt phải gửi đủ 3.000 yêu cầu, không rớt lịch, có p95 không quá 50 ms và tỷ lệ lỗi dưới 0,1%. Gate đối chiếu hash của mã phục vụ, Compose, model và bundle với báo cáo đo. Gate giúp tránh nhầm lẫn, không chống được người cố ý sửa file bằng chứng trên máy. Báo cáo probe mặc định lấy từ `artifacts/probe/hard-<format>-<bundle sha>.json`. Dùng `--hard` nếu đã lưu kết quả ở nơi khác.

Gate ghi `artifacts/gate/<bundle sha>/<target>/release_decision.json`. Mỗi kiểm tra có giá trị, giới hạn, đường dẫn, SHA-256 của bằng chứng và kết quả.

| Mã thoát | Kết quả | `allowed_use` |
|---|---|---|
| 0 | `PASS` khi mọi kiểm tra đạt | `auto_suggest` |
| 1 | `FAIL` khi đủ bằng chứng và có ít nhất một kiểm tra trượt | `staff_review` nếu chỉ trượt bộ câu bắt buộc chuyển nhân viên. Các trường hợp khác là `none` |
| 2 | `INCONCLUSIVE` khi có bằng chứng thiếu, sai hash hoặc lượt đo chưa đủ điều kiện chính thức | `none` |

`promote` vẫn chuyển phiên bản sau khi qua kiểm tra khởi động và smoke. Lệnh tra cứu thư mục gate mặc định rồi báo phiên bản có quyết định `PASS` cho đúng bundle và cấu hình đang chạy hay không. Khi chỉ có `staff_review`, dùng gợi ý để nhân viên xem xét trước khi xử lý.

CI in các phát hiện Trivy của image API trong log. Lỗ hổng mức `CRITICAL` đã có bản vá làm job thất bại, trừ các ngoại lệ được ghi kèm lý do trong `.github/workflows/trivy-exceptions`.
