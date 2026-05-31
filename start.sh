#!/bin/bash
set -e

ROOT="$(cd "$(dirname "$0")" && pwd)"

echo "=== 启动后端 WebSocket 服务器 ==="
(cd "$ROOT/backend" && python3 main.py --port 8765) &
BACK_PID=$!

echo "=== 启动前端 HTTP 服务器 ==="
(cd "$ROOT/frontend" && node server.js) &
FRONT_PID=$!

echo ""
echo "✓ 后端 WebSocket: ws://localhost:8765"
echo "✓ 前端界面:      http://localhost:3000"
echo ""
echo "按 Ctrl+C 停止所有服务"

trap "kill $BACK_PID $FRONT_PID 2>/dev/null; exit" INT TERM
wait
