#!/usr/bin/env bash
# Sends the 10 brief scenarios to a running API and prints route + answer, then checks the
# authentication boundary (401 without key, 403 on user_id mismatch, operator queue 200).
set -euo pipefail
BASE_URL="${BASE_URL:-http://localhost:8000}"
URL="${URL:-$BASE_URL/chat}"
API_KEY="${API_KEY:-demo-cliente1988-key}"
OPERATOR_KEY="${OPERATOR_KEY:-demo-operator-key}"

payload() {  # payload <message> [user_id]
  python3 -c 'import json,sys; print(json.dumps({"message": sys.argv[1], "user_id": sys.argv[2]}))' "$1" "${2:-cliente1988}"
}

expect_status() {  # expect_status <expected> <label> <curl args...>
  local expected="$1" label="$2"; shift 2
  local code
  code="$(curl -s -o /dev/null -w '%{http_code}' "$@")"
  if [[ "$code" != "$expected" ]]; then
    echo "FAIL $label: expected $expected, got $code" >&2
    exit 1
  fi
  echo "ok   $label -> $code"
}

messages=(
  "What's the difference between the Get Clássica and the Get Smart?"
  "What's the weather forecast in Porto Alegre tomorrow?"
  "When will the money from yesterday's sales be deposited?"
  "Do I need a bank account to receive my sales via Pix?"
  "My card machine won't connect to the internet, what should I do?"
  "How does receivables advance (antecipação) work with Getnet?"
  "What's the euro exchange rate today?"
  "My card machine is showing a transaction decline error."
  "How many installments can I split a sale into with the crediário?"
  "Can I sell through WhatsApp using the Payment Link?"
)

for m in "${messages[@]}"; do
  echo "=== $m"
  curl -sf -X POST "$URL" -H 'Content-Type: application/json' -H "X-API-Key: ${API_KEY}" \
    -d "$(payload "$m")" \
    | python3 -c 'import json,sys; b=json.load(sys.stdin); assert b["route"] and b["answer"], b; print(b["route"], b["agents"], "escalated=%s" % b["escalated"]); print(b["answer"][:400])'
done
echo "smoke: ${#messages[@]}/${#messages[@]} scenarios returned 200 with a route"

echo "=== auth boundary"
expect_status 401 "chat without API key" \
  -X POST "$URL" -H 'Content-Type: application/json' -d "$(payload "hi")"
expect_status 403 "chat with mismatched user_id (IDOR)" \
  -X POST "$URL" -H 'Content-Type: application/json' -H "X-API-Key: ${API_KEY}" -d "$(payload "hi" cliente2024)"
expect_status 200 "operator ticket queue" \
  "$BASE_URL/operator/tickets?status=open" -H "X-API-Key: ${OPERATOR_KEY}"
echo "smoke: auth boundary checks passed"
