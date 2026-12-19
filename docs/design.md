# numpy-grad IR 草稿 v0（2026-12-17）

> 目標：保持簡單、好學。numpy-grad 只負責「把計算圖寫出來」；numpy-grad-compiler 讀它來優化。
> 基準：numpy-grad 5d81494。相關：[[growth]]、nami-lm、Code Review P0。

## 三層分工
| 層 | 做什麼 | 依賴 |
|---|---|---|
| 1 numpy-grad | 照舊 eager 執行；多一個 `trace()` 輸出 IR | 只有 NumPy（OpenCL 選用） |
| 2 nami-lm | 模型和應用，不用改 | 1 |
| 3 numpy-grad-compiler | 讀 IR → 優化 → 產生 kernel；失敗就退回 1 | 1 的 IR 格式 |

**鐵則：1 和 2 永遠不 import 3。**

## 1 這邊只加一個東西
```python
from numpy_grad import trace
g = trace(lambda x, y: model_forward(x, y), example_inputs)   # 跑一次 eager，順便記錄
g.save("step.ir.json")                                        # 純資料，人眼可讀
```
實作想法：Tensor 本來就有 `_parents`，`trace` 只在每個 op 建立結果時記一筆（op 名、輸入 id、shape、dtype、屬性）。不 trace 時零成本。

## IR 格式（JSON，一個節點一行）
```json
{
  "version": 0,
  "inputs":  [{"id": "x", "shape": [8, 64], "dtype": "int32"}],
  "params":  [{"id": "W_emb", "shape": [5715, 128], "dtype": "float32"}],
  "nodes": [
    {"id": "t1", "op": "embedding", "in": ["W_emb", "x"],  "shape": [8, 64, 128]},
    {"id": "t2", "op": "matmul",    "in": ["t1", "W_q"],   "shape": [8, 64, 128]},
    {"id": "t3", "op": "add",       "in": ["t2", "b_q"],   "shape": [8, 64, 128]},
    {"id": "t4", "op": "gelu",      "in": ["t3"],          "shape": [8, 64, 128]},
    {"id": "t5", "op": "sum",       "in": ["t4"], "attr": {"axis": -1, "keepdims": false}, "shape": [8, 64]}
  ],
  "outputs": ["t5"]
}
```
- `op` 只能用 ops.py 已有的名字：add sub mul div neg pow_scalar matmul sum mean exp log relu gelu silu sqrt softmax transpose reshape embedding masked_fill dropout layer_norm cross_entropy。
- v0 只記 **forward**；backward 由 3 自己用同一份規則推（之後再說）。
- 沒有控制流（nami-lm 的 forward 本來就是直線）。

## 3 的第一步（只做一件事）
1. 讀 IR → 檢查（每個 op 認得、shape 對得上）。
2. **融合**：連續的逐元素 op（matmul 後面的 add → gelu）合成一個 OpenCL kernel。
3. 驗收：同一個輸入，融合版和 eager 版輸出差 < 1e-5；量 nami-lm 一步 forward 的時間。

之後才考慮：刪除死節點、記憶體重用、backward、RISC-V 向量、NPU 模擬器。

## 待 Ryan 決定
- IR 用 JSON（好讀）還是 Python dict（好改）？我建議 JSON。
- `trace` 放進 numpy-grad 主線，還是先放在 compiler repo 裡試？我建議先放 compiler repo，穩定了再搬進 1。

## 決定（2026-12-17 Ryan：「依據妳建議」）
- IR 用 JSON。
- trace() 先放 compiler repo 試，穩定再搬進 numpy-grad。
- 分階段：v0 推論（只 forward）→ v1 訓練（IR 上自動推 backward 圖，加 AdamW 更新融合）。
- 三個專案完全分開、互不影響（Ryan 12/17）：compiler 只「讀」numpy-grad，trace() 在 compiler 裡包住 numpy-grad 的 ops 來記錄，numpy-grad 一行都不用改。

## v0 實作筆記（2026-12-17）
- IR 多了 `consts`（forward 自己做的常數：`x * 0.5`、causal mask、`np.arange(T)`），≤64 個元素的值寫進 JSON。
- `fused` 節點：`{"op": "fused", "in": [外部輸入], "attr": {"body": [原本的節點...]}}`，沿用最後一個節點的 id。
- 融合規則：逐元素、中間值只被下一個用、形狀相同；可以不相鄰（SwiGLU 的 silu → matmul → mul）。
- nami-lm 形狀的 forward 裡 matmul 佔 ~84%，逐元素只有 ~9%：要讓整步變快，下一步是把資料留在裝置上（或融合 matmul 的 epilogue），不是更多逐元素融合。

## v0.1：整個 forward 留在 GPU（2026-12-17）
- `compile_graph(g, backend="opencl")` 現在用 `device.DeviceGraph`：建一次計畫，參數和常數只上傳一次、一直留在 GPU；
  只靠參數/常數的節點（`W.T`、`embedding(pos_emb, arange(T))`）在建立時用 host 算好，當參數上傳（folding）。
  每次呼叫：上傳輸入 → 依序 enqueue 每個 kernel → 讀回輸出。中間值都不離開 GPU。
- 每種節點都有 kernel：fused/單一逐元素（v0 的 kernel）、reshape（同一個 buffer）、transpose（索引算式寫死）、
  embedding、softmax/layer_norm（最後一軸，一個 work-item 一列）、matmul（16×16 tiled GEMM，batch 照 NumPy 廣播）。
  不認得的 op 在 host 跑（讀回、用 numpy-grad 的 op、再上傳），數量記在 `n_host`；nami-lm 形狀是 0。
- **matmul epilogue**：matmul 的結果如果只被一個形狀相同的逐元素鏈用（`+ 殘差`、`* scale → masked_fill`、
  `silu(x) * gate`、`gelu`），那條鏈在 GEMM 寫回之前就在暫存器裡算完。nami-lm 形狀有 17 個（每層 4 個 + head 1 個）。
  這是 backend 自己的計畫，IR 不變。
- 參數只在建立時讀一次：改了參數值（訓練）要重新 `compile_graph`。

### 誤差標準（2026-12-17 定，取代 GPU 路徑的「和 eager 差 < 1e-5」）
matmul 不在 OpenBLAS 算，加總順序就不同。eager 本身是 float32：nami-lm 形狀的輸出（最大約 7）和 float64 版差 **1.65e-5**，
所以任何不同加總順序的 float32 實作和 eager 的差都會落在這個量級。試過照 OpenBLAS 的順序對齊位元：它的順序會隨列的位置和
矩陣大小改變，不可行。所以 GPU 路徑的標準是：
1. 和 float64 真值的差 ≤ eager 和 float64 的差（至少和 eager 一樣準）；
2. 和 eager 的相對差 < 1e-5 × max|輸出|。

matmul 留在 CPU 時（`DeviceGraph(matmul="host")`），維持和 eager 絕對差 < 1e-5。

為了讓其他 op 盡量和 NumPy 同一個捨入：`FP_CONTRACT OFF`（不自動合成 fma）、`-cl-fp32-correctly-rounded-divide-sqrt`、
`x ** 3` 用 `pown`（NumPy 是一次 powf）、layer_norm/softmax 的列加總照 NumPy 的 pairwise 順序（8 個累加器，>128 對半切）。
GEMM 用 `fma` 依 k 順序累加；`NGC_GEMM_ACC=double` 改用 double 累加（每個輸出只捨入一次，和 float64 差 5.9e-6，但比較慢）。

| nami-lm 形狀 | 和 eager 的最大差 | 和 float64 的最大差 |
|---|---|---|
| eager float32 | 0 | 1.65e-5 |
| GPU，matmul 在 CPU | 9.0e-6 | 1.61e-5 |
| GPU，float 累加（預設） | 1.72e-5 | 1.57e-5 |
| GPU，double 累加 | 1.60e-5 | 5.9e-6 |

### v0.1 量到的（GPU 沒人用時，2026-12-17 16:53）
eager 174–189 ms → OpenCL 9.1–9.3 ms（約 20 倍）。一次呼叫：kernel 在 GPU 上 2.4 ms（logits GEMM 1.35 ms）、
含啟動空檔約 3.5 ms；讀回 11.7 MB logits 3.4 ms（重用陣列）到 6.1 ms（新陣列，作業系統要給新分頁）。
pinned 記憶體讀回只要 2.2 ms，但再複製到新陣列又變 5.6 ms；直接回傳同一個陣列會讓呼叫者手上的舊結果被覆寫，所以沒做。
下一步：loss/argmax 在 GPU 上算，不讀回 logits；之後才值得把 GEMM 改成每個 work-item 算多個輸出。

## v1：訓練（2026-12-19）
- **backward 在 IR 上推**（`autodiff.backward`）：forward IR 後面接 backward 節點，規則逐條抄 numpy-grad 的 `_backward`，
  gradient 累加順序照 numpy-grad 的 `Tensor._topo`（同一個反覆 DFS），每個 backward op 都有 NumPy 參考實作
  （同一個式子、同一個順序）。所以 CPU 上整個訓練圖和 numpy-grad `loss.backward()` **逐 bit 相同**：這是 v1 的真值。
  numpy-grad 一行沒改；新的 op（`matmul_nt/tn`、`unbroadcast`、`*_grad`…）只存在 compiler 的 IR 裡，`validate` 認得它們。
- **只對需要的值求 gradient**：numpy-grad 也會算常數的 gradient 再丟掉，不影響任何 bit。
- **GPU 計畫是 backend 的事**，IR 不變：view（reshape/transpose 變索引函式）、GEMM（三種 matmul 同一個 kernel，
  batch 加總、split-K、epilogue、「只透過加法」的多個乘積共用 accumulator、同形狀互不相依的 GEMM 一次 launch）、
  逐列 kernel、embedding gradient 用排序過的位置、AdamW 在一個大 buffer 上。
- **為什麼一步是 GPU-bound 而不是 launch-bound**：pyopencl + AMD 一次 launch 只要 1.3–2.3 µs（量過），
  真正讓 host 和 GPU 一前一後的是 host 指標的複製（連 non-blocking 都等 queue 空）。所以每步的輸入用 pinned staging +
  device 端複製，loss 留在 GPU 上。
- **誤差標準**：CPU 逐 bit；GPU 每個 gradient max |gpu − cpu| ≤ 1e-4 × max |cpu|（量到 5.3e-6），AdamW kernel 逐 bit，
  N 步 loss 曲線每步相對差 < 1e-3（30 步量到 1.9e-4）；GPU 跑兩次逐 bit 相同。
