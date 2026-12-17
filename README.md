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
