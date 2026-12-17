# numpy-grad-compiler

選配的編譯器加速器，給 [numpy-grad](https://github.com/ryansoq/numpy-grad) 用。

| Repo | 定位 |
|---|---|
| numpy-grad | AI Framework（自動微分，eager，好讀好學） |
| nami-lm | AI Model & Application |
| numpy-grad-compiler | AI Compiler & Hardware Backend（本 repo，選配） |

鐵則：numpy-grad 和 nami-lm 不依賴這個 repo；這裡只「讀」numpy-grad。沒裝或失敗就退回 eager。

路線：v0 推論（trace → JSON IR → 逐元素融合 → OpenCL kernel）→ v1 訓練（backward 圖、AdamW 融合）。

設計草稿：[docs/design.md](docs/design.md)

## v0：推論（trace → IR → 驗證 → 融合 → 執行）

```python
from numpy_grad_compiler import trace, compile_graph
g = trace(model, [ids], params=model)   # 跑一次 eager，記下每個 op（不改 numpy-grad）
g.save("step.ir.json")                  # JSON，一個節點一行
fast = compile_graph(g, backend="auto") # 驗證 → 融合 → OpenCL；不行就退回 NumPy
logits = fast(ids)[0]
```

| 檔案 | 做什麼 |
|---|---|
| `numpy_grad_compiler/trace.py` | 暫時把 `numpy_grad.ops` 的函式換成「呼叫原本的 op + 記一筆」，結束後換回來 |
| `numpy_grad_compiler/validate.py` | op 都認得、輸入先定義、形狀照 NumPy 規則對得上 |
| `numpy_grad_compiler/fuse.py` | 只用一次、形狀相同的逐元素 op 串成一個 `fused` 節點 |
| `numpy_grad_compiler/opencl.py` | 一個 fused 節點 → 一個 OpenCL kernel（廣播用索引算式寫死在原始碼裡） |
| `numpy_grad_compiler/device.py` | v0.1：整張圖在 GPU（參數只上傳一次、每個節點一個 kernel、tiled GEMM + epilogue） |
| `numpy_grad_compiler/runtime.py` | eager 直譯器（用 numpy-grad 自己的 op）、NumPy 融合後端、退回機制 |
| `numpy_grad_compiler/models.py` | 只用 `numpy_grad.nn` 重建 nami-lm 形狀的模型（不 import nami-lm） |

後端：`opencl`（整張圖在 GPU，見 device.py）、`numpy`（產生的 NumPy 函式，分塊跑讓暫存留在快取）、`eager`（不融合）、
`auto`（預設，可用 `NGC_BACKEND` 改）。OpenCL 起不來就警告並用 NumPy；某個 fused
節點執行失敗就警告並把它逐個 op 用 eager 跑。

IR 比 design.md 的草稿多一個 `consts`：forward 自己做出來的數字和陣列（`x * 0.5` 的 0.5、
causal mask、`np.arange(T)`）。小的直接寫進 JSON；參數值不寫進 JSON，留在 `Graph.values`。

### 安裝與測試

numpy-grad 不能 pip install，所以用路徑：`NUMPY_GRAD_PATH`，或 `./.deps/numpy-grad`，或旁邊的 `../numpy-grad`。

```bash
mkdir -p .deps/numpy-grad && git -C ../numpy-grad archive main | tar -x -C .deps/numpy-grad
python -m unittest discover -s tests -t .          # 只用 CPU
NGC_TEST_OPENCL=1 python -m unittest tests.test_runtime   # 另外在 OpenCL 裝置上跑 kernel
python benchmarks/nami_forward.py                  # 量時間（NGC_BACKEND=opencl 加上 GPU）
```

### 目前的數字（2026-12-17，i7-4770K + RX 6600 XT（gfx1032, AMD APP 3652.0），NumPy 2.5.5，GPU 沒有別人在用）

nami-lm 形狀（vocab 5715、d 128、d_ff 256、8 heads、4 層、B 8 × T 64），float32，116 個 IR 節點、8 個融合。
`NGC_BACKEND=opencl python benchmarks/nami_forward.py --steps --kernels 12`：

| | 時間 | 和 eager 的最大差 | 和 float64 的最大差 |
|---|---|---|---|
| numpy-grad eager | 174–189 ms | — | 1.65e-5 |
| IR + 融合（NumPy） | 187 ms | 0 | 1.65e-5 |
| **IR + OpenCL（v0.1，整張圖在 GPU）** | **9.1–9.3 ms** | 1.72e-5 | 1.57e-5 |

v0.1 一步一步（每步都量過）：

| OpenCL | 時間 | 和 eager 的差 | 和 float64 的差 |
|---|---|---|---|
| v0：只有 fused 節點在 GPU，每次上傳/讀回 | 196 ms | 6.4e-6 | 1.60e-5 |
| 1：資料留在 GPU，matmul 還在 CPU（每個 matmul 讀回再上傳） | 208 ms | 9.0e-6 | 1.61e-5 |
| 2：matmul 改成 OpenCL tiled GEMM | 9.06 ms | 1.72e-5 | 1.57e-5 |
| 2b：逐元素鏈融進 GEMM 的 epilogue（17 個） | 9.09 ms | 1.72e-5 | 1.57e-5 |
| 2b，GEMM 用 double 累加（`NGC_GEMM_ACC=double`） | 13.5 ms | 1.60e-5 | 5.9e-6 |

誤差標準為什麼改了：見 [design.md](docs/design.md) 的「誤差標準」。簡單說，eager 自己的 float32 誤差就有 1.65e-5，
matmul 一離開 OpenBLAS 加總順序就不同，所以 GPU 路徑要求「和 float64 的差 ≤ eager 的」和「和 eager 的相對差 < 1e-5」。

一次呼叫 9.1 ms 花在哪：GPU 上 73 個 kernel 共 2.4 ms（5715 的 logits GEMM 佔 1.35 ms），
加上 kernel 之間的空檔共約 3.5 ms；讀回 11.7 MB 的 logits 到新的陣列約 3.4–6 ms（PCIe 加上作業系統給新記憶體分頁）。
epilogue 省下的是 GPU 上的讀寫，在這個大小看不出來。下一步最有用的是不要讀回 logits（loss/argmax 也在 GPU 上算）。

單獨的 `(x @ W + b).gelu()`（512×128 @ 128×256）：eager 4.07 ms、NumPy 融合 3.42 ms、OpenCL（GEMM + epilogue）0.71 ms。

OpenCL 測試（venv 裡裝 pyopencl）：`NGC_TEST_OPENCL=1 .venv/Scripts/python -m unittest discover -s tests -t .`
在裝置上跑每個逐元素 op 和整個 nami-lm 形狀的 forward，警告當錯誤（不能偷偷退回 eager）。
