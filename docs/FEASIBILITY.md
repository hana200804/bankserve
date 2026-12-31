# Thử nghiệm khả thi trên laptop · 30/12/2026

[Trở lại kế hoạch](PLAN.md) · [Hướng dẫn Claude Code](../CLAUDE.md)

**Mục đích** — kiểm tra nhánh CPU trước khi cam kết kiến trúc. Đã tải hai file parquet công khai, kiểm trùng, train một baseline và một student, export ONNX, chạy INT8, thử cách tạo TF-IDF cho từng câu. Chưa chạy Colab, MLflow, Triton, HTTP, gRPC, benchmark tải dịch vụ hay CI/CD. Các lệnh `bankserve` trong kế hoạch là giao diện sẽ xây.

## Dữ liệu và tái lập

Nguồn [GreenNode/banking77-vn tại revision đã dùng](https://huggingface.co/datasets/GreenNode/banking77-vn/tree/42541b07c25a49604be129fba6d70b752be229c1), bản dịch của BANKING77. [Giấy phép CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). Thay đổi cục bộ gồm chuẩn hóa NFC, chữ thường, khoảng trắng, bỏ trùng và chia validation. Không đính kèm dữ liệu, vocab hay model.

| Kiểm tra | Kết quả quan sát |
|---|---:|
| Dòng train / test gốc | 10.003 / 2.378 |
| Câu VI phân biệt ở train / test | 9.463 / 2.326 |
| Khóa VI chung / số dòng test bị trùng VI | 255 / 287 |
| Khóa EN chung / số dòng test bị trùng EN | 6 / 6 |
| Nhóm VI nhiều nhãn trên toàn train gốc | 19 |
| Dòng train bị loại vì trùng test theo một trong hai khóa | 374 |
| Dòng loại tiếp vì thuộc nhóm đa nhãn | 29 |
| Dòng loại tiếp vì trùng với dòng đã giữ | 407 |
| Dòng còn lại trước khi chia | 9.193 |
| Train / validation dùng xét mô hình | 7.814 / 1.379 |
| Số mẫu nhỏ nhất mỗi lớp ở train / validation | 29 / 5 |

Giữ nguyên test. **Chưa chấm điểm test.** Có thể tồn tại câu gần nghĩa dù đã lọc trùng chính xác. Một số lớp có ít câu validation nên không suy rộng thay đổi rất nhỏ ở macro-F1. Tập test gốc cũng có trùng nội bộ. Nên bổ sung kết quả phụ trên các câu test phân biệt theo khóa VI trong đợt đánh giá cuối cùng và ghi rõ cách tính.

## Quan sát trên validation

| Cấu hình | Macro-F1 | Accuracy | Dung lượng file ONNX |
|---|---:|---:|---:|
| TF-IDF + LinearSVC | 0,877829 | 0,878173 | Không export |
| PyTorch MLP 10 epoch | 0,878118 | 0,875272 | Không áp dụng |
| ONNX FP32 | 0,878118 | 0,875272 | 4.239.023 byte |
| ONNX dynamic INT8 | 0,878118 | 0,875272 | 1.063.617 byte |

- Kiểm tra B=1, 8, 32 với thứ tự validation cố định. Sai lệch logits FP32 lớn nhất so với PyTorch là 4,77 × 10⁻⁶. Với INT8 là 0,08278 / 0,08648 / 0,09752. Cả hai giữ nguyên top-1 ở checkpoint 10 epoch. Đồ thị INT8 có 2 `MatMulInteger`.
- Một lần khảo sát riêng chạy đến 20 epoch cho macro-F1 FP32 0,872630 và INT8 0,872417 ở B=1, 0,871721 ở B=32. Đây là lý do phải kiểm lại theo batch. [DynamicQuantizeLinear](https://onnx.ai/onnx/operators/onnx__DynamicQuantizeLinear.html) tính scale trên tensor nên thay đổi mẫu đi kèm có thể ảnh hưởng làm tròn. Để tái hiện nhánh này riêng, đổi `range(10)` ở vòng epoch thành `range(20)` rồi đọc phần kết quả ONNX cuối.
- TF-IDF nhanh có sai lệch tuyệt đối tối đa 5,96 × 10⁻⁸ so với scikit-learn và không làm đổi top-1 ở B=1. Nó chỉ mô phỏng đúng tham số của vectorizer trong script. Kiểm lại nếu thay tokenizer, chuẩn hóa, số chiều hoặc kiểu dữ liệu.

## Thời gian xử lý trong tiến trình

Windows, i5-11400H, Python 3.12.10, CPUExecutionProvider, một luồng intra/inter-op. Mỗi cấu hình warm-up 200 lượt, sau đó 1.379 mẫu × 3 lượt, đảo thứ tự cấu hình ở lượt thứ hai. Báo trung vị ba p50 và trung vị ba p95, theo microgiây. Không kiểm soát tuyệt đối xung CPU hoặc tải nền. Đây là phép đo thăm dò.

| Phạm vi, B=1 | FP32 p50 | FP32 p95 | INT8 p50 | INT8 p95 |
|---|---:|---:|---:|---:|
| Tensor có sẵn → ORT → argmax | 102,0 | 146,86 | 36,1 | 56,42 |
| Câu đã chuẩn hóa → TF-IDF chuẩn → ORT → argmax | 499,8 | 841,80 | 385,5 | 539,10 |
| Câu đã chuẩn hóa → TF-IDF nhanh → ORT → argmax | 157,9 | 243,31 | 83,8 | 128,91 |

Lần thử trước ghi nhận INT8 p50 từ 391,4 xuống 88,5 µs khi đổi TF-IDF. Lần chạy trong bảng cho cùng xu hướng. Khi trích nguyên mã từ Markdown và chạy kiểm tra lại, p50 INT8 là 375,7 và 90,4 µs. Macro-F1, số dòng và dung lượng ONNX đều khớp. Phép đo loại trừ chuẩn hóa, HTTP/gRPC, JSON, xếp hàng, softmax, ngưỡng chuyển tuyến và ghi log. **Chưa có cơ sở công bố RPS hay độ trễ API.**

<details>
<summary>Log số liệu rút gọn từ lần chạy xác minh</summary>

```text
test overlaps 0 255 287
test overlaps 1 6 6
train conflicting VI groups 19
exclusions Counter({'duplicate': 407, 'overlap': 374, 'conflict': 29}) kept 9193
7814 1379 minimum per class 29 5
dims (7814, 8192) (1379, 8192)
LinearSVC F1,acc [0.877829, 0.878173]
epoch 5 dev F1,acc [0.873658, 0.872371]
epoch 10 dev F1,acc [0.878118, 0.875272]
model.onnx 4239023 bytes Counter({'Gemm': 2, 'Relu': 1})
B 1 F1,acc [0.878118, 0.875272] max diff 4.7683716e-06 top1 agree 1.0
vs B1 changed 0
B 8 F1,acc [0.878118, 0.875272] max diff 4.7683716e-06 top1 agree 1.0
vs B1 changed 0
B 32 F1,acc [0.878118, 0.875272] max diff 4.7683716e-06 top1 agree 1.0
vs B1 changed 0
int8.onnx 1063617 bytes Counter({'Mul': 4, 'DynamicQuantizeLinear': 2, 'MatMulInteger': 2, 'Cast': 2, 'Add': 2, 'Relu': 1})
B 1 F1,acc [0.878118, 0.875272] max diff 0.08278465 top1 agree 1.0
vs B1 changed 0
B 8 F1,acc [0.878118, 0.875272] max diff 0.08648014 top1 agree 1.0
vs B1 changed 0
B 32 F1,acc [0.878118, 0.875272] max diff 0.09751701 top1 agree 1.0
vs B1 changed 0
tfidf Linf 5.9604645e-08
model.onnx fast vs reference B1 changed 0
int8.onnx fast vs reference B1 changed 0
('model.onnx', 'model') p50,p95 us: [[105.3, 174.81], [100.3, 140.41], [102.0, 146.86]] median [102.   146.86]
('int8.onnx', 'model') p50,p95 us: [[36.9, 60.7], [35.1, 56.42], [36.1, 48.81]] median [36.1  56.42]
('model.onnx', 'sklearn') p50,p95 us: [[491.7, 841.8], [499.8, 825.73], [502.9, 871.58]] median [499.8 841.8]
('int8.onnx', 'sklearn') p50,p95 us: [[385.5, 539.1], [390.7, 607.53], [385.0, 530.66]] median [385.5 539.1]
('model.onnx', 'fast') p50,p95 us: [[151.0, 236.46], [179.6, 354.37], [157.9, 243.31]] median [157.9  243.31]
('int8.onnx', 'fast') p50,p95 us: [[83.6, 126.84], [83.8, 128.91], [85.4, 135.51]] median [ 83.8  128.91]
```

</details>

## Cách chạy lại từ thư mục dự án trong PowerShell

Đoạn lệnh tạo thư mục tạm mới, trích mã Python bên dưới, tải lại đúng revision và dùng môi trường riêng. Cách này tận dụng Python 3.12 cục bộ đã có torch 2.10.0+cpu và onnxruntime 1.32.0. Trên máy thiếu hai gói này, cài bản CPU tương ứng trong venv trước khi chạy. Không chọn venv đang phục vụ công việc khác. Không cần Docker hoặc GPU.

```powershell
$ErrorActionPreference = 'Stop'
$doc = Get-Content -Raw -Encoding UTF8 -LiteralPath 'docs\FEASIBILITY.md'
$code = [regex]::Match($doc, '(?ms)^```python\r?\n(.*?)^```\r?$').Groups[1].Value
if (-not $code) { throw 'Missing Python example' }
$dir = Join-Path ([System.IO.Path]::GetTempPath()) ('banking-probe-' + [guid]::NewGuid().ToString('N'))
New-Item -ItemType Directory -Path $dir | Out-Null
$code | Set-Content -Encoding UTF8 -LiteralPath (Join-Path $dir 'probe.py')
$previousEncoding = $env:PYTHONIOENCODING
Push-Location -LiteralPath $dir
try {
    $env:PYTHONIOENCODING = 'utf-8'
    $revision = '42541b07c25a49604be129fba6d70b752be229c1'
    foreach ($part in @('train', 'test')) {
        $uri = "https://huggingface.co/datasets/GreenNode/banking77-vn/resolve/$revision/data/$part-00000-of-00001.parquet"
        Invoke-WebRequest -UseBasicParsing -Uri $uri -OutFile "$part.parquet" -TimeoutSec 60
    }
    uv venv --python (Get-Command python).Source --system-site-packages .venv
    if ($LASTEXITCODE) { throw 'Failed to create environment' }
    $python = '.\.venv\Scripts\python.exe'
    uv pip install --python $python --only-binary :all: duckdb==2.0.1 numpy==2.6.0 scikit-learn==1.10.0 scipy==1.18.1 onnx==1.24.0 onnxscript==0.7.2 threadpoolctl==3.8.0
    if ($LASTEXITCODE) { throw 'Failed to install packages' }
    & $python -u probe.py
    if ($LASTEXITCODE) { throw 'Probe failed' }
    Write-Output $dir
} finally {
    Pop-Location
    $env:PYTHONIOENCODING = $previousEncoding
}
```

Dùng UTF-8 vì trình export PyTorch có thể in ký tự mà console Windows mặc định không mã hóa được. Script dùng DuckDB đọc parquet. Trong lần thử này trình đọc parquet của PyArrow bị Windows chặn tải DLL. Dự án chính nên khóa phiên bản và thử trên môi trường sạch riêng. Gói thử để lại hai file ONNX và dữ liệu trong thư mục tạm hiển thị cuối lệnh, không ghi vào repo.

<details>
<summary>Mã Python cho lần thử 10 epoch</summary>

```python
"""Local feasibility check only. No test-set scoring, no publishing."""

import collections as c
import hashlib
import itertools
import os
import re
import time
import unicodedata
from pathlib import Path

import duckdb
import numpy as np
import onnx
import onnxruntime as ort
import torch
from onnxruntime.quantization import QuantType, quantize_dynamic
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.svm import LinearSVC
from threadpoolctl import threadpool_limits
from torch import nn

torch.set_num_threads(1)
torch.set_num_interop_threads(1)
limits = threadpool_limits(limits=1)
seed = 42
torch.manual_seed(seed)


def norm(s):
    return " ".join(unicodedata.normalize("NFC", s).lower().split())


def read(split):
    path = Path(split + ".parquet")
    expected = {
        "train": "d2e520244a745bb2dd21602f6a708fe4548e2b6b7cd6abb335d9b18c9de8f71a",
        "test": "45cfec35a0e3566a33051cbebcb9182d309112d7027837f81b89feedcc08f50b",
    }
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected[split]:
        raise ValueError(f"Unexpected SHA-256 for {path}")
    return [
        (norm(t), norm(o), y)
        for t, o, y in duckdb.sql(f"SELECT text, og_text, label FROM read_parquet('{path}')").fetchall()
    ]


tr, te = read("train"), read("test")
V, E = ({x[i] for x in te} for i in (0, 1))
ags = c.defaultdict(set)
for t, o, y in tr:
    ags[t].add(y)
for i in (0, 1):
    seen = {x[i] for x in tr}
    print("test overlaps", i, len(seen & {r[i] for r in te}), sum(x[i] in seen for x in te))
print("train conflicting VI groups", sum(len(ys) > 1 for ys in ags.values()))
rows, counts = [], c.Counter()
v, e = set(), set()
for t, o, y in sorted(tr):
    if t in V or o in E:
        counts["overlap"] += 1
    elif len(ags[t]) > 1:
        counts["conflict"] += 1
    elif t in v or o in e:
        counts["duplicate"] += 1
    else:
        rows.append((t, y))
        v.add(t)
        e.add(o)
print("exclusions", counts, "kept", len(rows))
A, B = train_test_split(rows, test_size=0.15, stratify=[y for t, y in rows], random_state=seed)
print(
    len(A),
    len(B),
    "minimum per class",
    *[min(c.Counter(y for t, y in ds).values()) for ds in (A, B)],
)
assert all(len({y for t, y in ds}) == 77 for ds in (A, B))
vec = TfidfVectorizer(
    ngram_range=(1, 2), max_features=8192, sublinear_tf=True, lowercase=False, dtype=np.float32
)
X = vec.fit_transform([t for t, y in A])
Z = vec.transform([t for t, y in B])
Y = np.array([y for t, y in A])
G = np.array([y for t, y in B])
print("dims", X.shape, Z.shape)


def score(pred):
    return [round(x, 6) for x in (f1_score(G, pred, average="macro"), accuracy_score(G, pred))]


print("LinearSVC F1,acc", score(LinearSVC(random_state=seed).fit(X, Y).predict(Z)))
X, Y, Z = torch.from_numpy(X.toarray()), torch.from_numpy(Y), torch.from_numpy(Z.toarray())
net = nn.Sequential(nn.Linear(8192, 128), nn.ReLU(), nn.Dropout(0.2), nn.Linear(128, 77))
opt = torch.optim.AdamW(net.parameters(), lr=0.003)
for epoch in range(10):
    net.train()
    for i in torch.randperm(len(A)).split(128):
        opt.zero_grad()
        loss = nn.functional.cross_entropy(net(X[i]), Y[i])
        loss.backward()
        opt.step()
    net.eval()
    if epoch in (4, 9):
        print("epoch", epoch + 1, "dev F1,acc", score(net(Z).detach().numpy().argmax(1)))
ref = net(Z).detach().numpy()
fp, q = "model.onnx", "int8.onnx"
torch.onnx.export(
    net,
    (Z[:4],),
    fp,
    input_names=["features"],
    output_names=["logits"],
    dynamo=True,
    opset_version=18,
    dynamic_shapes=({0: torch.export.Dim("batch", min=1, max=32)},),
    external_data=False,
)
onnx.checker.check_model(fp)
quantize_dynamic(fp, q, weight_type=QuantType.QInt8)
sessopt = ort.SessionOptions()
sessopt.intra_op_num_threads = 1
sessopt.inter_op_num_threads = 1
sessopt.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
sessions = {}
for path in (fp, q):
    onnx.checker.check_model(path)
    print(
        path,
        os.stat(path).st_size,
        "bytes",
        c.Counter(n.op_type for n in onnx.load(path).graph.node),
    )
    sess = ort.InferenceSession(path, sess_options=sessopt, providers=["CPUExecutionProvider"])
    sessions[path] = sess
    z = Z.numpy()
    single = None
    for bs in (1, 8, 32):
        out = np.vstack([sess.run(None, {"features": z[i : i + bs]})[0] for i in range(0, len(B), bs)])
        print(
            "B",
            bs,
            "F1,acc",
            score(out.argmax(1)),
            "max diff",
            abs(out - ref).max(),
            "top1 agree",
            np.mean(out.argmax(1) == ref.argmax(1)),
        )
        if bs == 1:
            single = out
        print("vs B1 changed", int((single.argmax(1) != out.argmax(1)).sum()))
        if path == fp:
            np.testing.assert_allclose(out, ref, atol=1e-5, rtol=1e-4)

# Optional optimized transform for exactly this vectorizer.
tokenize = re.compile(r"(?u)\b\w\w+\b").findall
vocab, idf = vec.vocabulary_, vec.idf_


def vector_fast(normalized):
    tokens = tokenize(normalized)
    terms = tokens + [a + " " + b for a, b in itertools.pairwise(tokens)]
    counts = c.Counter(vocab[t] for t in terms if t in vocab)
    buf = np.zeros((1, len(vocab)), dtype=np.float32)
    if counts:
        idx = np.fromiter(counts, dtype=np.int32)
        vals = np.fromiter(counts.values(), dtype=np.float32)
        vals = (np.log(vals) + 1) * idf[idx]
        buf[0, idx] = vals / np.linalg.norm(vals)
    return buf


fast = np.vstack([vector_fast(t) for t, y in B])
print("tfidf Linf", np.abs(fast - z).max())
np.testing.assert_allclose(fast, z, atol=1e-6, rtol=1e-5)
for name, s in sessions.items():

    def pred1(xs, s=s):
        return np.array([s.run(None, {"features": row[None, :]})[0].argmax() for row in xs])

    print(name, "fast vs reference B1 changed", int((pred1(fast) != pred1(z)).sum()))


# CPU, B=1. Excludes network, queuing, JSON and HTTP. dev texts already normalized.
def micro(path, with_vec):
    run = sessions[path].run

    def once(i):
        if with_vec == "fast":
            inp = vector_fast(B[i][0])
        elif with_vec == "sklearn":
            inp = vec.transform([B[i][0]]).toarray()
        else:
            inp = z[i : i + 1]
        return run(None, {"features": inp})[0].argmax(1)

    for i in range(200):
        once(i)
    samples = []
    for i in range(len(B)):
        start = time.perf_counter_ns()
        once(i)
        samples.append((time.perf_counter_ns() - start) / 1000)
    return np.percentile(samples, [50, 95])


cases = [(k, v) for v in ("model", "sklearn", "fast") for k in (fp, q)]
results = {k: [] for k in cases}
for j in range(3):
    for key in cases if j % 2 == 0 else cases[::-1]:
        results[key].append(micro(*key))
for key, obs in results.items():
    print(key, "p50,p95 us:", np.round(obs, 2).tolist(), "median", np.median(obs, axis=0))
```

</details>
