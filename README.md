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

## v0.2：nami-lm 推論在 GPU 上（greedy 生成，考試、OpenAI 相容 server）

從 nami-lm 的 checkpoint 資料夾（`model_weights.json` + `tokenizer_vocab.json` + `phase0_qa.jsonl`，例如
`nami-lm/runs/best`）讀權重和詞表**當資料**，不 import nami-lm，也不寫進那個資料夾。

```bash
python -m numpy_grad_compiler.nami_lm chat <model_dir> "Nami是誰？"         # 一問一答
python -m numpy_grad_compiler.nami_lm exam <model_dir> --batch 8 \
       --nami <nami-lm repo> --temps D:/Nami/logs/temps.csv --out exam.json # 考 exam v2，和 nami-lm 比
python -m numpy_grad_compiler.nami_serve <model_dir>                        # http://127.0.0.1:18809/v1
```

| 檔案 | 做什麼 |
|---|---|
| `numpy_grad_compiler/nami_lm.py` | 讀 checkpoint、WordTokenizer、web_chat.chat 的前後處理、greedy 生成（cpu / opencl）、exam v2 |
| `numpy_grad_compiler/nami_serve.py` | `/v1/chat/completions`（含 stream）、`/v1/models`；前處理抄自 nami-lm 的 openai_server.py |

**從 nami-lm 抄過來的**（nami-lm 改了這裡要跟著改）：模型（`models.NamiShaped`，同樣的 `numpy_grad.nn` 層）、
WordTokenizer、`web_chat.chat` 的流程（`_normalize` → `_pick_prompt` → 留最後 40 個 token →
`generate(max_new=40, temperature=0.05, rep penalty 1.6 / 最近 12 個, EOS ∎)` → `_trim_answer`）、
`privacy.row_is_private`、exam v2 的計分（`hit_v2`）、server 的前處理（只看最後一則 user 訊息、去掉 Orca/OpenCode 的包裝、
只留本人的那一行、最多最後 48 個字）。題目從 `exam2_items.py` 用 `ast` 讀字面值，不執行那個檔案。
server 沒有抄 nami-lm 的 Orca 回信 tool call 和 MEMORY tidy-up；有 tools 的請求也只回文字。

nami-lm 的 `generate()` 除以 temperature、softmax、取 argmax，其實就是 greedy（沒用到亂數）。這裡在 host 上對
logits 那一列做一模一樣的運算，所以兩條路只差在 logits。

後端：
- `cpu`：numpy-grad eager，一次一句、剛好那個長度，和 nami-lm 同樣的 op 同樣的順序（參考答案）。
- `opencl`：v0.1 的 DeviceGraph。只 trace 一張 `(B, 64)` 的圖：句子補 0 到 64（causal attention，後面補的不會影響前面），
  再用 one-hot `sel (B, 1, 64)` 在 head 之前挑出每句最後一個位置，所以只算、只讀回 `(B, 1, vocab)` 的 logits。
  每次呼叫跑 B 句；考試時 B 個位子一直有人，一句結束就換下一題。每一步都重算整句（還沒有 KV cache）。

### 數字（2026-12-18，同一台機器，GPU 和另一個 worker 共用，nami-lm runs/best = e7a-twostage-s42）

exam v2（420 題）：

| | 分數 | 和 nami-lm 同答案 | 生成時間 | 整個考試（含載入、編譯） |
|---|---|---|---|---|
| nami-lm `exam.py --v2`（numpy-grad CPU） | 114/420 | — | — | 30.6–37.6 s（另起一個 process） |
| 這裡 `--backend cpu` | 114/420 | 420/420 | 32.2 s | 33.1 s |
| 這裡 `--backend opencl --batch 1` | 114/420 | 419/420 | 10.1 s | 12.0 s |
| **這裡 `--backend opencl --batch 8`** | **114/420** | **419/420** | **2.83 s** | **4.9 s** |
| 這裡 `--backend opencl --batch 32` | 114/420 | 419/420 | 2.33 s | 9.4 s（編譯 6.2 s） |

（第一次編譯 kernel 約 7 s，之後 pyopencl 有快取約 1 s。）分項分數完全一樣：para 77/195、everyday 7/90、reason 5/45、ocean 3/42、unknown 22/48。

唯一不同的一題 `妳喜歡大海嗎？`：nami-lm「我喜歡學大海洋，也剛小魚會陪著他睡覺。」，GPU「我喜歡學大海，也寶水很怕」（兩個都算對）。
第 7 個 token 是平手：CPU 上「洋」30.464470 vs「，」30.464464，只差 6e-6（float32 在 30 附近約 3 個 ulp），
而 GPU 這一列 logits 和 CPU 差最多 2.3e-5（GEMM 加總順序不同，見 design.md 的誤差標準），所以順序翻過來。
不是 bug；要一模一樣只能讓 GPU 用和 OpenBLAS 一樣的加總順序。

server（18809，GPU）和 nami-lm 自己的 18808 答案逐字相同，每個請求約 20–60 ms：

| 問 | 18809 回答 |
|---|---|
| Nami是誰？ | 厲害的AI工程師夥伴 誰養什麼時候？Ryan是工程師 ship的 |
| 妳是誰？ | 我是 nami-lm，能幫她的？ |
| Kaspa是什麼？ | 基於BlockDAG的區塊鏈 用什麼共識？GhostDag協議 |
| 現在幾點？ | 我看不到時鐘，請坐著卡欠腳踏車。 |

測試：`tests/test_nami_lm.py`（用小的隨機 checkpoint，只用 CPU；`NGC_TEST_OPENCL=1` 加跑 GPU；
`NAMI_LM_DIR=<runs/best>` 加跑真的 checkpoint）。
