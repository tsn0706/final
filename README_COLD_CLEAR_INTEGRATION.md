# Cold Clear integration

這版已經把 Headtris 的 Cold Clear 卡接到 Flask 後端 `/api/ai/decide`。

## 第一次使用

1. 安裝 Rust： https://rustup.rs/
2. 在專案根目錄執行：

```bash
cd cold-clear-master
cargo build --release -p c-api
cd ..
python app.py
```

3. 打開網站後選 `Cold Clear` 卡。

## 檢查是否載入成功

打開：

```text
http://127.0.0.1:5000/api/health
```

看到 `cold_clear.available: true` 代表 Flask 找到 Cold Clear 的動態函式庫。

## 如果還沒編譯

Cold Clear 卡會嘗試連後端；如果後端找不到函式庫，前端會自動 fallback 回內建簡易 AI，避免整個遊戲壞掉。

## 目前整合方式

```text
JS BotController
→ POST /api/ai/decide
→ Python ctypes
→ cold-clear c-api
→ 回傳 expectedCells
→ JS 對照 Headtris 合法落點
→ forcePlacement()
```

這樣做的好處是：Cold Clear 不直接控制前端移動路徑，而是只提供「最終落點」。如果 Cold Clear 回傳的落點在 Headtris 規則中找不到，前端會拒絕該操作並 fallback，這可以抓出旋轉表/判定差異。
