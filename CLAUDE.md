# 台股模擬操盤 Multi-Agent 系統（期末專題）

## 專案目標
用 Microsoft Agent Framework (MAF) 建立一個「模擬」台股自動操盤的多重 Agent 系統。
- 只做模擬交易（paper trading），**絕對不接真實券商下單 API**
- 重點是 Agent 架構與可解釋的決策，不是追求報酬率
- 發表時為開盤時間，需支援即時模式，並保留歷史回放模式作為備案

## 課程規定的技術（必須遵守）
- 語言：Python，開發環境 VS Code
- Agent 框架：Microsoft Agent Framework (MAF)
- 模型：Azure OpenAI（正式 Demo）、Ollama（本機開發測試）
- 介面：Chainlit（開發時可用 MAF DevUI 除錯）
- 要用到的 MAF 功能：串流輸出、多輪對話、函數呼叫、網路搜尋、自建 MCP Server、檔案系統操作、多重 Agent、Agent Skills

> MAF 是較新的框架，API 可能與你的訓練資料不同。
> 寫 MAF 程式碼前，先參考 `course_examples/` 資料夾裡的課堂範例寫法；
> 不確定時先查官方文件，不要憑記憶猜 API。

## 系統架構
```
使用者（Chainlit）
   └── 協調者 Agent（Orchestrator）
        ├── 技術分析 Agent ── 台股資料 MCP Server（報價、K 線、指標）
        ├── 新聞情緒 Agent ── 網路搜尋
        ├── 風控 Agent     ── 部位上限、停損規則檢查
        └── 交易執行 Agent ── 模擬帳戶 MCP Server（下單、持倉、損益）
```

## 目錄結構
```
mcp_servers/
  twstock_data/      # 台股資料 MCP Server
  paper_account/     # 模擬帳戶 MCP Server（檔案型，JSON 存檔）
agents/              # 各 Agent 定義
skills/              # Agent Skills（技術分析方法、交易策略規則）
tools/               # 純 Python 計算函數（指標、損益）
app.py               # Chainlit 入口
config.py            # 模型、模式、預算設定
data/                # 交易紀錄、持倉、每日報告、回放用歷史資料
tests/
```

## 核心規則（重要）
1. **數字一律由 Python 計算**：均線、RSI、KD、損益、部位大小都寫成函數，LLM 只負責解讀與決策，不讓 LLM 自己算數字。
2. **每筆交易都要有理由**：交易執行 Agent 記錄每筆單的依據（技術面、新聞面、風控結果）。
3. **風控 Agent 有否決權**：沒通過風控檢查的單不能下。
4. **人機協作**：下單前在 Chainlit 顯示確認按鈕（可在 config 關閉以便自動模式）。
5. **兩種模式**：`MODE=live`（即時）與 `MODE=replay`（歷史回放），介面上可一鍵切換。

## 資料來源
- 盤後資料：證交所官方 OpenAPI（https://openapi.twse.com.tw）
- 歷史 K 線：yfinance（代號加 `.TW`，例如 `2330.TW`）
- 即時報價：mis.twse.com.tw（非正式 API）
  - **每 5 秒最多 1 次請求**，同一檔股票結果快取至少 5 秒
  - 逐筆交易下可能沒有當盤成交價，需改用最佳買賣價推估
  - 失敗時要能優雅降級（顯示錯誤並建議切換 replay 模式），不可讓程式崩潰
- 非交易時段（13:30 後、假日）即時模式要能偵測並提示

## 模型預算控管（總預算 100 美元）
- 開發與 Demo 都用 Azure OpenAI；**預設全部用 mini 等級模型**
- 只有在 mini 決策品質明顯不足時，才把協調者換成較強模型
- 保留 `MODEL_PROVIDER=ollama` 選項（課程有教，可作為斷網或額度用完時的備案）
- 即時模式**不要每分鐘自動分析**：改成每 15–30 分鐘一次，或由使用者按按鈕觸發
- 單元測試一律 mock LLM 回應，不實際呼叫 API
- 每個 Agent 迴圈設定最大回合數上限，避免無限迴圈燒錢
- 記錄每次呼叫的 token 用量到 `data/usage_log.csv`，並在 Chainlit 顯示累計花費估算
- 在 config 設定花費上限，超過就停止呼叫 Azure 並提示
- 另外在 Azure 入口網站設定預算警示（手動）

## 開發步驟（一次完成一項，測試通過再做下一項）
- [ ] 1. 環境建置：虛擬環境、requirements.txt、`.env.example`（不要提交 `.env`）
- [ ] 2. `tools/`：指標計算函數 + 單元測試
- [ ] 3. 台股資料 MCP Server（含快取與限速）+ 測試
- [ ] 4. 模擬帳戶 MCP Server（初始資金、下單、持倉、損益，存 JSON）+ 測試
- [ ] 5. 單一 Agent 跑通：技術分析 Agent 呼叫 MCP，用 Ollama 測試
- [ ] 6. 其他子 Agent：新聞情緒、風控、交易執行
- [ ] 7. 協調者 Agent 串起多重 Agent 流程
- [ ] 8. Agent Skills：技術分析方法、交易策略規則
- [ ] 9. Chainlit 介面：串流顯示各 Agent 思考過程、下單確認按鈕、模式切換、持倉與損益面板
- [ ] 10. 歷史回放模式
- [ ] 11. 用量紀錄與預算上限
- [ ] 12. 切換 Azure OpenAI 做整合測試
- [ ] 13. Demo 彩排：開盤時段實測、手動觸發分析按鈕、回放備案

## 協作方式
- 每完成一個步驟，用簡短的中文說明這段程式碼怎麼運作（組員要能在 Q&A 回答）
- 修改前先說明計畫，大改動先確認
- 程式碼註解用繁體中文
- API key 一律從環境變數讀取，不寫死在程式碼裡
