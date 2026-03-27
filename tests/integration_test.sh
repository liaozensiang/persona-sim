#!/bin/bash
set -e
BASE="http://localhost:8080"

echo "=== Integration Test ==="

# 1. API health
echo -n "[1] API health... "
curl -sf "$BASE/health" > /dev/null && echo "OK" || (echo "FAIL" && exit 1)

# 2. 建立角色
echo -n "[2] Create personas... "
python cli/main.py persona create --file tests/smoke/persona_a.json > /dev/null
python cli/main.py persona create --file tests/smoke/persona_b.json > /dev/null
echo "OK"

# 3. 建立情境
echo -n "[3] Create scenario... "
python cli/main.py scenario create --file tests/smoke/scenario_smoke.json > /dev/null
echo "OK"

# 4. 執行推演（API）
echo -n "[4] Run session via API... "
SESSION=$(curl -sf -X POST "$BASE/api/sessions" \
  -H "Content-Type: application/json" \
  -d '{"scenario_id":"smoke-test"}' | python3 -c "import sys,json; d=json.load(sys.stdin); print(d.get('id') or d.get('session_id'))")
curl -sf -X POST "$BASE/api/sessions/$SESSION/run" \
  -H "Content-Type: application/json" \
  -d '{}' > /tmp/result.json
echo "OK"

# 5. 驗證結果
echo -n "[5] Validate result... "
TURNS=$(python3 -c "import json; d=json.load(open('/tmp/result.json')); print(len(d['turn_history']))")
if [ "$TURNS" -ge 1 ]; then echo "OK (${TURNS} turns)"; else echo "FAIL: 0 turns" && exit 1; fi

# 6. UI 可存取
echo -n "[6] UI accessible... "
curl -sf "$BASE/" > /dev/null && echo "OK" || (echo "FAIL" && exit 1)

echo ""
echo "=== All tests passed ==="
