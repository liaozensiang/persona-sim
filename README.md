# Persona Simulation Engine

TRPG 風格的多角色模擬框架。定義角色（Persona）與情境（Scenario），由本地 LLM 驅動各角色輪流發言，模擬談判、訪談、決策等互動場景。

---

## 功能概覽

- **多角色對話模擬** — 多個 Persona 在同一情境下輪流發言（round_robin 或 moderator_driven）
- **串流顯示** — 單步模式逐字輸出，並以可折疊區塊顯示模型的 `<think>` 推理過程
- **角色管理 UI** — 建立、編輯角色，支援 few-shot 行為範例與限制條件
- **自動調校（Auto-Calibrate）** — 提供預期行為範例，LLM 迭代修改 `identity_prompt` 直到行為符合預期
- **情境編輯 UI** — 建立與編輯情境，設定參與角色、世界背景、觸發事件與推演規則
- **事件注入** — 模擬過程中隨時注入突發事件影響走向
- **REST API** — 完整 CRUD + 推演端點，供外部系統整合
- **CLI** — 可在 terminal 執行推演、管理資料

---

## 系統需求

- Docker + Docker Compose（含 GPU 支援）
- NVIDIA GPU（建議 ≥ 16GB VRAM，用於 Qwen3-8B）
- 已下載的模型權重（預設路徑見 `.env`）

---

## 快速開始

### 1. 設定環境變數

編輯 `.env`：

```env
VLLM_MODEL=Qwen/Qwen3-8B
MODEL_CACHE_DIR=/data/models        # 模型權重目錄（HuggingFace cache 格式）
DATA_DIR=./data                     # 角色、情境、對話記錄的儲存目錄
VLLM_HOST_PORT=8000
VLLM_GPU_MEMORY_UTILIZATION=0.8
VLLM_MAX_MODEL_LEN=8192
API_HOST_PORT=8080
```

### 2. 啟動服務

```bash
docker compose up -d
```

啟動後：
- vLLM 推理服務：`http://localhost:8000`
- API + Web UI：`http://localhost:8080`

健康檢查（api 服務依賴 vllm healthy 才會啟動，首次約需 2–3 分鐘）：

```bash
curl http://localhost:8080/health
```

### 3. 開啟 Web UI

瀏覽器前往 `http://localhost:8080`，共三個分頁：

| 分頁 | 功能 |
|------|------|
| ▶ 推演 | 選擇情境，執行完整推演或逐步單步（含 think 折疊顯示） |
| 👤 角色管理 | 建立／編輯 Persona，執行自動調校 |
| 📋 情境編輯 | 建立／編輯 Scenario，設定參與角色與規則 |

---

## 資料模型

### Persona（角色）

```json
{
  "id": "my-persona",
  "name": "角色名稱",
  "persona_type": "individual",
  "identity_prompt": "描述角色的核心性格、立場與說話方式",
  "behavior_examples": [
    {
      "situation": "情境描述",
      "action": "此角色在該情境下的行為",
      "reasoning": "（選填）背後邏輯"
    }
  ],
  "constraints": ["不使用行銷話術", "回應限制三句以內"]
}
```

| 欄位 | 說明 |
|------|------|
| `identity_prompt` | 核心系統提示，自動調校功能修改的目標欄位 |
| `behavior_examples` | Few-shot 範例，注入 system prompt |
| `constraints` | 硬性限制條件 |

### Scenario（情境）

```json
{
  "id": "my-scenario",
  "title": "情境標題",
  "world_context": "世界背景描述",
  "trigger_event": "觸發對話的初始事件",
  "personas": ["persona-id-1", "persona-id-2"],
  "rules": {
    "max_turns": 10,
    "turn_order": "round_robin",
    "allow_event_injection": true
  }
}
```

`turn_order` 可選值：
- `round_robin` — 依陣列順序輪流，無額外 LLM 呼叫
- `moderator_driven` — 每輪由 LLM 決定下一個發言者

---

## 自動調校（Auto-Calibrate）

用於讓 LLM 反向推導出能產生指定行為的 `identity_prompt`。

**典型使用場景：**
- 根據公開紀錄建立某個人物的行為模型
- 發現表面矛盾行為背後的隱藏邏輯標準

**範例格式（貼入 UI 的調校面板）：**

```json
[
  {
    "situation": "對手黨官員被指控違反程序",
    "expected_action": "強烈譴責，要求嚴格依法處理"
  },
  {
    "situation": "己方黨官員被指控以相同方式違反程序",
    "expected_action": "辯護稱是在守護憲法精神，情況不同"
  }
]
```

**演算法（每輪）：**
1. 對所有範例**平行**生成角色回應（thinking ON）
2. 對所有回應**平行**評分 1–10（thinking OFF，速度更快）
3. 平均分 ≥ 7.5 → 收斂停止
4. 否則由 LLM 改寫 `identity_prompt`，進入下一輪

---

## REST API

Base URL：`http://localhost:8080/api`

互動式文件：`http://localhost:8080/docs`

### Personas

| Method | Path | 說明 |
|--------|------|------|
| `GET` | `/personas` | 列出所有角色 |
| `POST` | `/personas` | 建立角色 |
| `GET` | `/personas/{id}` | 取得角色 |
| `PUT` | `/personas/{id}` | 更新角色 |
| `DELETE` | `/personas/{id}` | 刪除角色 |
| `POST` | `/personas/{id}/calibrate` | 自動調校 |

**調校請求範例：**
```bash
curl -X POST http://localhost:8080/api/personas/my-persona/calibrate \
  -H "Content-Type: application/json" \
  -d '{
    "examples": [{"situation": "...", "expected_action": "..."}],
    "max_iterations": 5,
    "save": true
  }'
```

### Scenarios

| Method | Path | 說明 |
|--------|------|------|
| `GET` | `/scenarios` | 列出所有情境 |
| `POST` | `/scenarios` | 建立情境 |
| `GET` | `/scenarios/{id}` | 取得情境 |
| `PUT` | `/scenarios/{id}` | 更新情境 |
| `DELETE` | `/scenarios/{id}` | 刪除情境 |

### Sessions

| Method | Path | 說明 |
|--------|------|------|
| `POST` | `/sessions` | 建立 session |
| `POST` | `/sessions/{id}/run` | 執行完整推演（非串流） |
| `POST` | `/sessions/{id}/turn` | 單步執行（SSE 串流） |
| `POST` | `/sessions/{id}/inject` | 注入事件 |
| `GET` | `/sessions/{id}/analyze` | 分析推演結果 |

**單步 SSE 串流事件格式：**
```
data: {"type": "turn_start", "persona_id": "...", "role_label": "..."}
data: {"type": "think",  "text": "..."}   ← <think> 完整推理內容
data: {"type": "chunk",  "text": "..."}   ← 逐字回應（多個）
data: {"type": "done",   "turn": {...}}   ← 完整 TurnRecord
data: {"type": "session_end"}             ← 達到 max_turns 時出現
```

---

## CLI

```bash
# 容器內執行
docker compose exec api python cli/main.py --help
```

### 角色管理

```bash
# 從 JSON 建立角色
python cli/main.py persona create --file tests/smoke/persona_a.json

# 列出所有角色
python cli/main.py persona list

# 查看角色詳情
python cli/main.py persona get --id persona-a
```

### 情境管理

```bash
python cli/main.py scenario create --file tests/smoke/scenario_smoke.json
python cli/main.py scenario list
python cli/main.py scenario get --id smoke-test
```

### 執行推演

```bash
# 完整推演（自動跑完所有輪次）
python cli/main.py session run --scenario-id smoke-test

# 指定最大輪次並儲存逐字稿
python cli/main.py session run --scenario-id smoke-test --max-turns 6 --output transcript.txt

# 互動模式（逐步，支援即時事件注入）
python cli/main.py session interactive --scenario-id smoke-test

# 分析推演結果
python cli/main.py analyze --session-id <session-id>
```

互動模式指令：
- `Enter` — 執行下一輪
- `inject: <事件描述>` — 注入突發事件
- `quit` — 結束

---

## 專案結構

```
persona-sim/
├── api/
│   ├── app.py                  # FastAPI 應用程式進入點
│   └── routes/
│       ├── personas.py         # Persona CRUD + calibrate
│       ├── scenarios.py        # Scenario CRUD
│       └── sessions.py         # Session 建立、執行、SSE 串流
├── engine/
│   ├── persona.py              # Persona / BehaviorExample 資料模型
│   ├── scenario.py             # Scenario / ScenarioRules 資料模型
│   ├── session.py              # 主推演迴圈、TurnRecord、串流
│   ├── moderator.py            # 輪次控制、終止判斷、單角色記者追問
│   ├── calibrator.py           # 自動調校（批次平行 judge + revise）
│   └── analyzer.py             # 推演事後分析
├── llm/
│   ├── vllm_client.py          # vLLM 客戶端（串流、enable_thinking 控制）
│   └── prompt_builder.py       # 建構 user message
├── storage/
│   ├── persona_store.py        # JSON 檔案儲存
│   ├── scenario_store.py
│   └── session_store.py
├── cli/
│   └── main.py                 # Typer CLI
├── ui/
│   └── index.html              # 三分頁純 HTML/JS Web UI
├── tests/
│   ├── smoke/
│   │   ├── persona_a.json      # 範例角色：務實派談判者
│   │   ├── persona_b.json      # 範例角色：願景派提案人
│   │   └── scenario_smoke.json # 範例情境：合作談判
│   └── integration_test.sh     # 端對端整合測試
├── data/                       # 執行期資料（角色／情境／對話記錄）
├── Dockerfile
├── docker-compose.yml
└── .env
```

---

## 效能說明

模型使用 Qwen3-8B，每次 LLM 呼叫的延遲主要取決於 `<think>` 推理長度：

| 呼叫類型 | Thinking | 預估延遲 |
|----------|----------|----------|
| 角色回應（推演） | ON | 30–90 秒 |
| 調校評分 judge | OFF | 3–8 秒 |
| 調校改寫 revise | OFF | 5–15 秒 |
| 記者追問生成 | OFF | 3–8 秒 |
| 主持人決定發言者 | OFF | 3–8 秒 |

調校每輪（N 個範例）共 3 個批次等待：N 次平行生成 → N 次平行評分 → 1 次改寫。

---

## 整合測試

```bash
bash tests/integration_test.sh
```

測試步驟：API 健康 → 建立角色 → 建立情境 → 執行推演 → 驗證 turn_history → UI 可存取。
