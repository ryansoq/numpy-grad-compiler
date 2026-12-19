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
（v0.2 的 server 沒有抄 Orca 回信 tool call 和 MEMORY tidy-up；v0.3 補上了，見下面。）

nami-lm 的 `generate()` 除以 temperature、softmax、取 argmax，其實就是 greedy（沒用到亂數）。這裡在 host 上對
logits 那一列做一模一樣的運算，所以兩條路只差在 logits。

後端：
- `cpu`：numpy-grad eager，一次一句、剛好那個長度，和 nami-lm 同樣的 op 同樣的順序（參考答案）。
- `opencl`：v0.1 的 DeviceGraph。只 trace 一張 `(B, 64)` 的圖：句子補 0 到 64（causal attention，後面補的不會影響前面），
  再用 one-hot `sel (B, 1, 64)` 在 head 之前挑出每句最後一個位置，所以只算、只讀回 `(B, 1, vocab)` 的 logits。
  每次呼叫跑 B 句；考試時 B 個位子一直有人，一句結束就換下一題。每一步都重算整句（v0.3 加了 KV cache，見下面）。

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

## v0.3：KV cache，以及 18809 可以取代 18808

### 1. 和 nami-lm 的 openai_server.py 行為一樣

`nami_serve.py` 現在照抄（不 import）nami-lm `openai_server.py` 的：
- **Orca 回信 scaffold**（`NAMI_MAIL_REPLY=0` 關掉）：請求有 shell tool（bash 等），而且**最後一則** user 訊息是有
  `[Reply: orca orchestration reply --id msg_… [--from …] --body` 的 Orca 信，就回**一個** tool call，內容剛好是
  `orca orchestration reply --id <id> [--from <id>] --body '<答案>'`；那個 tool 的結果回來後，回一般文字。
  一樣的安全字元檢查（`msg_[0-9a-f]+`、`--from` 只收 `[A-Za-z0-9_:.\-]`）、一樣的單引號跳脫、去控制字元、最多 400 字；
  不會送出別的指令。
- **MEMORY tidy-up**：回 `MEMORY.md unchanged`。
- 一樣的回應格式（`tool_calls`、`finish_reason`、stream 的 chunk）。

測試：`tests/test_nami_serve.py`（nami-lm `tests/test_mail_reply.py` 的案例，用假模型，只用 CPU）；
`tests/test_nami_serve_parity.py`（`NAMI_LM_REPO=<nami-lm>`）：用 nami-lm 自己的 venv 另起一個 process 跑它的
`openai_server.py`（小的隨機 checkpoint 在暫存資料夾、`NAMI_DEVICE=cpu`、不寫 .pyc、feedback log 在暫存資料夾），
16 種請求 × scaffold 開/關，送一模一樣的 JSON 給兩邊，id 和時間以外逐字比對（`NGC_TEST_OPENCL=1` 時也比 GPU KV 路徑）。全部一樣。
`benchmarks/compare_servers.py` 對兩個正在跑的 server 做同樣的比較（切換前檢查用）。

和 18808 實際比（2026-12-18 11:18，runs/best = e7a-twostage-s42，18809 用 GPU + KV cache）：22 個請求 21 個逐字相同，
唯一不同是 v0.2 就知道的 `妳喜歡大海嗎？`（第 7 個 token 兩個 logits 只差 6e-6，GPU 加總順序翻過來，兩個答案都算對；
和 KV cache 無關，不用 cache 的 GPU 路徑也一樣）。每個請求 18808 約 75–210 ms，18809 約 20–90 ms。

### 2. KV cache（`nami_lm.py` 的 `decode_forward` / `KVCache` / `generate_kv`）

一張 decode 圖：每次呼叫每個位子餵一個 token，K/V cache 留在 GPU 上。
- `K' = K * keep + k * write`（keep/write 是 one-hot），其他位置的 bits 完全不動；這個節點用 `DeviceGraph` 新的
  `inplace` 直接寫回 cache 的 input buffer（只有「這個 input 唯一的使用者、逐元素、形狀一樣」才允許），cache 不讀回、不再上傳。
- attention 用 MultiHeadAttention 一樣的運算，對全部 64 個位置算，causal mask 當 input：遮住的變 -1e9、softmax 後剛好 0、
  `0 * v` 不加任何東西。GEMM 每個輸出元素沿 K 的加總順序和 M 無關（`FP_CONTRACT OFF`），所以**每一步的 logits 和不用 cache
  的整句 forward 逐 bit 相同**（測試：`test_opencl_kv_cache_is_bitwise_the_full_graph`）。
- K 存成轉置的 `(B,H,hd,T)`，`q @ K` 不用轉置；T=1 時拆/合 head 只是 reshape；中間都是 2-D `(B, d)`，
  所以 5715 寬的 logits GEMM 是一次 M=B，而不是 B 次 M=1。
- prompt：考試（B>1）時 prompt 的 token 也一個一個餵，和別的位子共用同一次呼叫；B=1（server）時用一張 P=1 的
  prefill 圖（同一個 OpenCL context）一次讀完 prompt，再在 GPU 上把 K/V 複製進 cache（`--prefill auto|on|off`）。

```bash
python -m numpy_grad_compiler.nami_lm exam <model_dir> --batch 8 --kv both --temps D:/Nami/logs/temps.csv   # 不用/用 cache 各考一次並比對
python -m numpy_grad_compiler.nami_lm chat <model_dir> "Nami是誰？" [--no-kv]
python -m numpy_grad_compiler.nami_serve <model_dir> [--no-kv]
```

exam v2（420 題，runs/best 的複本，2026-12-18 11:08–11:21；**GPU 同時有另一個 worker 在訓練**（負載 30–90%），所以時間會跳）：

| | 分數 | 和不用 cache 同答案 / 同 token ids | 生成時間 | 每個新 token | 整個考試（含載入、編譯） |
|---|---|---|---|---|---|
| B=8，不用 cache | 114/420 | — | 3.73–5.37 s | 0.54–0.78 ms | 5.9–7.6 s |
| **B=8，KV cache** | 114/420 | **420/420 / 420/420** | **2.78–3.38 s** | **0.41–0.49 ms** | **3.8–4.4 s** |
| B=1，不用 cache | 114/420 | — | 14.7–19.4 s | 2.13–2.83 ms | 16.8–21.6 s |
| **B=1，KV cache + prefill** | 114/420 | **420/420 / 420/420** | **13.0–14.8 s** | **1.89–2.16 ms** | **14.7–19.5 s** |

（6864 個新 token。B=8 用 cache 要 1290 次呼叫，不用是 863 次，因為 prompt 也要一個一個餵；每次便宜很多。
B=8 每次讀 prompt 都用 prefill 圖反而比較慢（4.73 s），所以考試預設不用。整個考試時間有一部分是第一次編譯 kernel，約 1–7 s。）

單次呼叫（臨時的小程式，每種 200 次取平均，重複 3 次，同樣有訓練在跑）：

| | B=1 | B=8 |
|---|---|---|
| 整句圖（v0.2，74 個 kernel） | 2.1–3.9 ms | 3.4–6.3 ms |
| decode 一步（70 個 kernel） | 1.07–1.18 ms | 1.29–1.50 ms |
| prefill（P=1） | 1.56–1.59 ms | — |

decode 一步 GPU 上只有 0.1–0.4 ms，其他是 70 個 kernel 的排程和 Python。exam 裡每個 token 比這多的部分是 Python 的排程、
`pick_next`（約 0.05 ms）和 prefill。要再快就要減少 kernel 數（例如 Wq/Wk/Wv 合成一個 GEMM）。

測試：`tests/test_nami_lm.py` 加了 KV 的測試（numpy 後端 CPU 上跑；`NGC_TEST_OPENCL=1` 逐 bit 比 GPU；
`NAMI_LM_DIR` 真的 checkpoint）。

### 3. 用 18809 取代 18808（Ryan 決定要不要換；這裡只寫怎麼做）

現在：nami-lm 的 bot 用 `C:\Users\ryan\AppData\Local\opencode-dl\nami-opencode.cmd`，它設
`OPENCODE_CONFIG=%~dp0nami-lm.opencode.json` 再跑 `bin\opencode.exe`；那個 json 的 provider `nami-lm` 是
`"baseURL": "http://127.0.0.1:18808/v1"`（nami-lm 的 `openai_server.py`）。換的方法是**兩個 server 都開著，只改 baseURL**，
所以 18808 一直在，退回只要改回來。18809 不肯開在 18808 上（`nami_serve` 拒絕這個 port），兩個不會互搶。

1. 開 18809（GPU，KV cache 預設開）。需要一個有 numpy + pyopencl 的 python（例如 nami-lm 的 venv 的 python；
   只是借用直譯器，nami-lm 不會 import 這個 repo）和 numpy-grad：
   ```bat
   cd /d <numpy-grad-compiler>
   set NUMPY_GRAD_PATH=D:\numpy-grad
   C:\Users\ryan\orca\workspaces\nami-lm\albatross\.venv\Scripts\python.exe -m numpy_grad_compiler.nami_serve ^
       C:\Users\ryan\orca\workspaces\nami-lm\albatross\runs\best
   ```
   預設 `127.0.0.1:18809`；`--no-kv` 不用 cache、`--backend cpu` 不用 GPU、`NAMI_MAIL_REPLY=0` 關回信 scaffold（和 18808 一樣）。
   權重只在啟動時讀一次（只讀）：nightly 換了 runs/best 之後要重開 18809（18808 也是第一次請求時讀一次）。
2. 檢查：`curl http://127.0.0.1:18809/health`，再 `python benchmarks/compare_servers.py`（對 18808 和 18809 送同樣的 22 個請求，
   只會拿到文字或 tool call，不會執行任何東西）。預期除了 `妳喜歡大海嗎？`（見上面）全部 SAME。
3. 換：把 `C:\Users\ryan\AppData\Local\opencode-dl\nami-lm.opencode.json` 裡的
   `"baseURL": "http://127.0.0.1:18808/v1"` 改成 `"baseURL": "http://127.0.0.1:18809/v1"`，然後重開 bot 的 OpenCode
   （`nami-opencode.cmd` 本身不用改）。model 名字一樣是 `nami-lm`。
4. **退回**：把 baseURL 改回 `18808`、重開 bot 的 OpenCode。18808 沒關，所以馬上就好；不要 18809 了就把它的視窗關掉。

注意：18809 一次只算一個請求（一張 GPU 圖，用 lock），18808 也是；GPU 被訓練佔滿時 18809 會慢一點，但仍比 CPU 快。
GPU 不能用時（驅動、別的程式卡住）用 `--backend cpu`，答案和 18808 逐字相同（v0.2：420/420）。

## 可攜模型包（bundle，格式 v1，2026-12-18 Ryan 同意）

規格：[docs/bundle-format.md](docs/bundle-format.md)。一個資料夾，numpy-grad（eager）和這個 compiler 都能跑，不需要原本的 Python 模型：

| 檔案 | 內容 |
|---|---|
| `manifest.json` | 格式版本、每個檔案的 sha256、模型名稱、輸入輸出的形狀和 dtype（最後寫，當機寫一半就沒有它） |
| `graph.json` | **沒融合**的 trace 圖：每個節點都是 numpy-grad 已有的 op |
| `weights.npz` | 參數和常數，key 就是 graph.json 裡的 id（`blocks.0.mha.Wq.W`、`c2`…） |
| `compiled/<backend>/` | 只有 compiler 用：融合後的圖、kernel 原始碼、**fusion map**（每個 kernel 跑了哪些原始節點）。是從 bundle 推出來的快取，不是 bundle 的一部分，隨時可以重建 |

```python
from numpy_grad_compiler import trace, save_bundle, load_bundle, compile_bundle, dump_fusion_map
save_bundle(trace(model, [ids], params=model), "nami.bundle", name="nami-lm")
g = load_bundle("nami.bundle")                  # 先對 sha256，再檢查圖和權重；被改過就拒絕
fast = compile_bundle("nami.bundle", "numpy")   # 順便寫 compiled/numpy/plan.json
print(dump_fusion_map(fast.plan))
```

```bash
python -m numpy_grad_compiler.bundle export-nami <nami-lm runs/best> nami.bundle   # 只讀 runs/best
python -m numpy_grad_compiler.bundle check nami.bundle
python -m numpy_grad_compiler.bundle fusion-map nami.bundle --backend numpy
python -m numpy_grad_compiler.bundle profile nami.bundle --backend numpy   # CPU 每步時間 -> compiled/numpy/timings.json
python -m numpy_grad_compiler.viz nami.bundle -o nami.html                 # 一個 HTML 檔，點開就能看圖
```

**看圖**：`tools/viz/bundle_viewer.html` 是單一靜態檔（JS 內嵌、不連網路）。直接打開再把 bundle 資料夾拖進去，
或用上面的 `viz` 指令把 JSON 嵌進去。由上往下畫 DAG（輸入、參數、常數、op 樣式不同，輸出有 OUT 標記）；
點節點看 attr、輸入輸出 id、形狀和參數名；`blocks.N` 收成可展開的群組；有 plan.json 時每個 kernel 一個顏色、
列出它跑了哪些原始節點；有 timings.json（格式見規格附錄 A）時依每步毫秒數上色並畫長條；可搜 op 或參數名。

驗證（`tests/test_bundle.py`，只用 CPU）：toy 模型（float32/float64）、nami-lm 形狀、以及 `NAMI_LM_DIR=runs/best`，
存 → 讀 → 跑的輸出和 eager numpy-grad **位元相同**（eager、NumPy 融合後端、以及測試裡一個只照規格寫的 30 行讀取器）。
改一個位元組、改圖、少檔案、版本太新、偷加權重、pickle 都會被拒絕。

## v1：在 GPU 上訓練（IR 自動微分 → 融合 → OpenCL，AdamW 一個 kernel）

```python
from numpy_grad_compiler.training import TrainGraph
tg  = TrainGraph(model, batch=8, seq=64)        # trace 一步 → backward（IR 上推）→ fuse
gpu = tg.gpu_trainer(lr=2e-3, weight_decay=0.02, max_norm=0.5)   # nami-lm 的設定
for x, y in batches:
    gpu.step(x, y, w, lr=cur_lr)                # forward + backward + clip + AdamW，全在 GPU
losses = gpu.losses()                           # loss 留在 GPU 上，要的時候才讀
ref = tg.cpu_trainer(lr=2e-3, weight_decay=0.02, max_norm=0.5)   # 參考答案：和 numpy-grad 逐 bit 相同
```

loss 是 nami-lm 的 `weighted_lm_loss`（LM-01）：`mean(w * cross_entropy(logits, targets, reduction="none"))`，
每個位置一個權重。nami-lm 每句一個權重、同一批長度一樣：`(B, 1)` 廣播到 T 和這裡的 `(B, T)` 是一樣的數字。
比較短的一批可以補到 T，補的位置權重 0、真的位置乘 T / L（causal attention：後面補的不影響前面），
loss 和 gradient 都和長度 L 的那批一樣（`test_padding_with_zero_weight_is_the_short_batch`）。

| 檔案 | 做什麼 |
|---|---|
| `numpy_grad_compiler/autodiff.py` | `backward(ir)`：在 forward IR 後面接上 backward 節點，規則就是 numpy-grad 每個 op 的 `_backward`，累加順序照 numpy-grad 的 `Tensor._topo`；每個 backward op 都有 NumPy 參考實作（同樣的式子、同樣的順序） |
| `numpy_grad_compiler/train_device.py` | 整個訓練步驟在一個 OpenCL 裝置上（見下面） |
| `numpy_grad_compiler/training.py` | `TrainGraph`、CPU 參考 trainer（IR + numpy-grad 自己的 `clip_grad_norm_`、`nn.AdamW`）、GPU trainer |
| `benchmarks/train_gpu.py` | tokens/s、每個 kernel 的時間 → `timings.json`（bundle-format.md 附錄 A，`"device": "gpu"`） |
| `benchmarks/train_compare.py` | 同樣的 init、同樣的 batch、同樣的步數：compiler GPU vs numpy-grad（CPU / OpenCL） |
| `benchmarks/gpu_session.py`, `gpu_run.py` | 共用 GPU 的規矩：`D:/gpu-train.lock`、09:00–18:30、每次 ≤ 20 分、間隔 ≥ 5 分、95 °C 停 |

**train_device.py 怎麼排**（計畫一次，之後每步只 enqueue）：
- **view**：reshape / transpose 不跑 kernel；值是「buffer + 索引函式」，GEMM 的運算元和逐元素 kernel 的輸入直接用索引函式讀，
  所以拆/合 head、`k^T`、matmul backward 的 swapaxes 都不複製。
- **GEMM**：`matmul`、`matmul_nt`（`g @ b^T`）、`matmul_tn`（`a^T @ g`）是同一個 kernel（64×64 tile、每個 work-item 4×4，
  或 16×16）。`unbroadcast(matmul_tn(x, g))`（權重的 gradient 要對 batch 加總）是一個 GEMM，reduction 跑過 batch × 列；
  work-group 太少時 split-K（`d logits @ E`：M=512、N=128、K=5715）。
- **融合**：forward 的逐元素鏈（scale + causal mask、SwiGLU）照 v0.1 放進 GEMM 的 epilogue；一個值被好幾個 matmul 用時，
  它的 gradient 是幾個乘積的和（`gq Wq^T + gk Wk^T + gv Wv^T`），只透過加法到結果的乘積共用一個 accumulator，
  一個 GEMM 算完；形狀一樣、互不相依的 GEMM（Q/K/V、四層的權重 gradient）一次 launch。每步 195 → 154 個 kernel。
- **列**：layer_norm（順便把每列的 mean/rstd 存起來給 backward）、softmax、兩個的 backward、cross_entropy 和它的 backward
  （5715 個 logits 一個 work-group）。embedding 的 gradient：host 把位置照 token 穩定排序（和 `np.add.at` 同順序），每個輸出元素加自己的列。
- **AdamW**：參數、gradient、m、v 各是**一個** buffer（每個參數是對齊的 sub-buffer），所以 grad norm 兩個 kernel、
  clip + AdamW 一個 kernel，不管有幾個參數。式子和 float32 常數照 numpy-grad 的 `AdamW.step`：同樣的 gradient 進來，出來的 bits 一樣。
- **I/O**：這個驅動（AMD APP 3652，Windows）任何從 host 指標的複製（連 non-blocking、連 pinned）都會等 queue 空，
  把 host 和 GPU 變成一前一後。所以每步要上傳的（ids、targets、權重、embedding 的排序）放在**一個** device buffer，
  從 3 個輪流、一直 map 著的 pinned staging buffer 用 device 端的複製上去；loss 和 grad norm 用 device 端的複製寫進 GPU 上的環，
  `losses()` 時才讀。每步 6.7 → 5.8 ms。

### 誤差標準和測試（`tests/test_autodiff.py`）

| | 標準 | 量到的 |
|---|---|---|
| CPU：每個 op 的 backward（27 種，float32 和 float64）、整個 nami-lm 形狀的 40 個 gradient | 和 numpy-grad `loss.backward()` **逐 bit 相同** | 相同 |
| CPU：N 步（IR backward + numpy-grad 的 clip / AdamW）vs numpy-grad 自己的 loop | loss 和參數**逐 bit 相同** | 相同（5 步） |
| GPU：每個 op 的 gradient、nami-lm 形狀（B 8 × T 64）的 40 個 gradient | max \|gpu − cpu\| ≤ 1e-4 × max \|cpu\|（每個 gradient） | **5.3e-6** |
| GPU：fused clip + AdamW kernel | 給一樣的 gradient，參數**逐 bit 相同** | 相同（3 步） |
| GPU：grad norm | 相對 1e-5 | 通過 |
| GPU：30 步 loss 曲線 | 每步相對差 < 1e-3 | **1.9e-4** |
| GPU：同樣的輸入跑兩次 | loss 和參數逐 bit 相同（沒有 atomics） | 相同 |

GEMM 的加總順序和 OpenBLAS 不同（見 v0.1 的誤差標準），所以 GPU 只能「float32 捨入的範圍內」，不是逐 bit。

### 數字（2026-12-19，i7-4770K + RX 6600 XT（gfx1032），GPU 和另一個 worker 輪流用）

nami-lm 的形狀：vocab 5715（runs/best 的詞表）、d 128、d_ff 256、8 heads、4 層、1.1M 參數、T 64；
資料是 nami-lm 的 `data/tinystories_zh/stories_zh_tw.jsonl`（11.06M 字），每 65 個 token 一個視窗。
每步：forward + backward + clip 0.5 + AdamW（wd 0.02），tokens/s 算每步 B×T 個被預測的 token。

| | ms / 步 | tokens/s | 22M 字一遍 |
|---|---|---|---|
| numpy-grad eager（CPU） | 266 | 1.9k | 3.2 小時 |
| numpy-grad 自己的 OpenCL trainer（nami-lm `NAMI_DEVICE=cl`） | 16.8 | 30.5k | 12.0 分 |
| **這裡 v1，B 8**（nami-lm 的 batch） | **5.81** | **88.1k** | **4.2 分** |
| 這裡 v1，B 32 | 16.1 | 126.9k | 2.9 分 |

B 8 一步：GPU 上 154 個 kernel 共約 3.9–4.3 ms（logits GEMM forward 0.27 ms、backward 0.22 + 0.19 ms、AdamW 0.13 ms），
host enqueue 1.2 ms。（字 ≈ token：詞表是字級的，英文字母串和數字串才合成一個 token。）

**同樣的步數比 loss**（同樣的 init（GPTMini 的 Xavier）、同樣的 batch，B 8、lr 2e-3 前 100 步線性 warmup，1000 步）：

| | 時間 | loss 最後 50 步平均 | held-out（64 個沒訓練過的視窗） |
|---|---|---|---|
| numpy-grad（CPU，參考） | 266 s | 4.4544 | 4.4947 |
| **這裡 v1 GPU** | 6.8 s（含編譯和 trace） | **4.4552** | 4.5000 |
| numpy-grad OpenCL | 17.1 s | 4.4558 | 4.5081 |

每步 loss 和 numpy-grad 的差：第 1–100 步最多 7.0e-6，到第 300 步最多 4.9e-4；之後 float32 的小差異慢慢放大
（訓練是混沌的），單步最多差 0.054，但最後 100 步的平均只差 0.003（4.4767 vs 4.4800）。numpy-grad 自己的 OpenCL
trainer 也一樣：前 100 步最多 1.5e-5、單步最多 0.11、平均差 0.003（而且它跑兩次結果不一樣：4.4610 / 4.4558）。

```bash
python benchmarks/train_gpu.py --model-dir <nami-lm>/runs/best \
    --data <nami-lm>/data/tinystories_zh/stories_zh_tw.jsonl --batch 8 32 --ng-cl-steps 100 --out runs/v1
python benchmarks/train_compare.py run --impl compiler-gpu --steps 1000 --model-dir ... --data ... --out gpu.json
python benchmarks/train_compare.py compare ng.json gpu.json
NGC_TEST_OPENCL=1 python -m unittest tests.test_autodiff
```

### v1b（2026-12-19）：三個 op 補齊、訓練 nami-lm 真的模型

- **layer_norm 有 beta、cross_entropy `reduction="mean"`、dropout（p > 0）** GPU trainer 都支援了。
  dropout：`trace()` 把它記成 `mul(x, keep)`，`keep` 是多出來的圖輸入（`role: "dropout_mask"`），
  `trace.dropout_masks(ir, rng)` 照 numpy-grad 的式子抽（`random_sample(shape) >= p`、除以 `1 - p`，同一個 `np.random`
  流），所以同一個 seed 在 CPU 上和 numpy-grad **逐 bit 相同**（`test_dropout_seeded_mask_is_bitwise_numpy_grad`），
  GPU 在 1e-4 內（`test_every_op_grad_on_device` 現在每個 op 都跑，含 dropout 的三個例子）。numpy-grad 沒改。
- **幾張圖共用一組權重**：`TrainStep(share=...)` / `gpu_trainer(share=...)`：參數、gradient、AdamW 的 m/v、步數、loss 環共用；
  `TrainGraph(unweighted=True)` 多一個輸出（沒加權的平均 CE），每步留在 GPU 上，一個 epoch 讀一次。
- **`python -m numpy_grad_compiler.nami_train`**：在 nami-lm 的 checkout 裡取代 `train.py --auto`。用它自己的 `GPTMini`、
  語料、詞表、init、lr 排程、`np.random` 呼叫順序（所以 batch 一模一樣），長度分桶補到 8 張圖之一（T = 8…64，
  補的位置權重 0），寫出一樣的 `model_weights.json`、`tokenizer_vocab.json`、`experiments.jsonl` 和 nightly 會讀的 log。
- **A/B**（`benchmarks/nami_ab.py`，兩份 nami-lm 的複本跑它們自己的 `nightly.py --no-synth --stage1 runs/stage1`，
  只換 train.py 那一步）：同樣從 runs/stage1、同樣的凍結語料（runs/best/phase0_qa.jsonl）、同樣 61 個 epoch（22,204 步）：

| | 訓練時間 | ms / 步 | loss ep 0 / 10 / 20 / 60 | exam v1 | v2 | fluency | strict | nightly.decide |
|---|---|---|---|---|---|---|---|---|
| A：numpy-grad OpenCL（nightly 原本的路） | 1020.5 s | 46.0 | 4.3571 / 1.0007 / 0.2066 / 0.1055 | 105 | 112 | 74.4 | 48 | REVERT |
| **B：compiler GPU** | **90.7 s** | **4.09** | 4.3571 / 1.0006 / 0.2084 / 0.1055 | 104 | 119 | 70.4 | 47 | REVERT |
| runs/best（昨晚 03:02 numpy-grad，同語料，65 ep） | 1203 s | 50.8 | 4.3571 / 1.0008 / 0.2076 / 0.1055 | 107 | 114 | 73.4 | 48 | — |

  數字在 `benchmarks/results/v1b-2026-12-19/nami_ab.json`。兩邊的差都在 numpy-grad 自己跑兩次的差的範圍內
  （exam 一個 seed 的標準差：v1 約 5.6、v2 約 7.5）。8 張圖第一次編譯 97 s，之後 pyopencl 的快取 3.3 s。
