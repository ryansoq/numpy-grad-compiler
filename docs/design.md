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
