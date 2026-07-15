"""
FastAPI WebSocket backend for the LLM security research prototype.
Exposes /ws/chat and serves a minimal browser frontend at /.
"""

import json
import os

import uvicorn
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse

from app.websocket_manager import WebSocketManager

_BACKEND = os.getenv("LLM_BACKEND", "mock").lower()
if _BACKEND == "ollama":
    from app.ollama_llm import generate_response
else:
    from app.mock_llm import generate_response

app = FastAPI(title="LLM WebSocket Security Research Prototype")
manager = WebSocketManager()

_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <title>LLM WebSocket Security Demo</title>
  <style>
    * { box-sizing: border-box; margin: 0; padding: 0; }
    body { font-family: monospace; background: #1a1a2e; color: #e0e0e0;
           display: flex; flex-direction: column; align-items: center;
           min-height: 100vh; padding: 32px 16px; }
    h2 { color: #e94560; margin-bottom: 6px; }
    #meta { font-size: 0.72em; color: #888; margin-bottom: 16px; }
    #chat-box {
      width: 100%; max-width: 720px; height: 420px;
      background: #16213e; border: 1px solid #0f3460;
      border-radius: 6px; overflow-y: auto; padding: 12px;
      margin-bottom: 10px; display: flex; flex-direction: column; gap: 8px;
    }
    .bubble { max-width: 78%; padding: 8px 12px; border-radius: 6px;
              line-height: 1.5; font-size: 0.9em; word-break: break-word; }
    .user-wrap  { display: flex; justify-content: flex-end; }
    .bot-wrap   { display: flex; justify-content: flex-start; }
    .user-bubble { background: #e94560; color: #fff; }
    .bot-bubble  { background: #0f3460; color: #d0d0d0; }
    #input-row { display: flex; gap: 8px; width: 100%; max-width: 720px; }
    #msg-input { flex: 1; padding: 10px; background: #16213e;
                 border: 1px solid #0f3460; color: #e0e0e0;
                 border-radius: 6px; font-family: monospace; }
    #msg-input:focus { outline: none; border-color: #e94560; }
    button { padding: 10px 20px; background: #e94560; color: #fff;
             border: none; border-radius: 6px; cursor: pointer;
             font-family: monospace; font-size: 0.9em; }
    button:hover { background: #c73652; }
    button:disabled { background: #555; cursor: default; }
  </style>
</head>
<body>
  <h2>LLM WebSocket Security Research Demo</h2>
  <div id="meta">Connecting…</div>
  <div id="chat-box"></div>
  <div id="input-row">
    <input id="msg-input" type="text" placeholder="Type a message and press Enter…" autocomplete="off" disabled />
    <button id="send-btn" onclick="sendMessage()" disabled>Send</button>
  </div>

  <script>
    const ws = new WebSocket("ws://" + location.host + "/ws/chat");
    let sessionId = null;

    ws.onopen = () => {
      document.getElementById("meta").textContent = "Connected — waiting for session…";
    };

    ws.onmessage = (event) => {
      const data = JSON.parse(event.data);
      if (data.type === "session_init") {
        sessionId = data.session_id;
        document.getElementById("meta").textContent = "Session: " + sessionId;
        document.getElementById("msg-input").disabled = false;
        document.getElementById("send-btn").disabled = false;
        document.getElementById("msg-input").focus();
        return;
      }
      appendBubble(data.content, "bot");
    };

    ws.onclose = () => {
      document.getElementById("meta").textContent = "Disconnected";
      document.getElementById("msg-input").disabled = true;
      document.getElementById("send-btn").disabled = true;
    };

    ws.onerror = () => {
      document.getElementById("meta").textContent = "Connection error";
    };

    function sendMessage() {
      const input = document.getElementById("msg-input");
      const text = input.value.trim();
      if (!text || ws.readyState !== WebSocket.OPEN) return;
      ws.send(JSON.stringify({ content: text }));
      appendBubble(text, "user");
      input.value = "";
    }

    function appendBubble(text, role) {
      const box = document.getElementById("chat-box");
      const wrap = document.createElement("div");
      wrap.className = role === "user" ? "user-wrap" : "bot-wrap";
      const bubble = document.createElement("div");
      bubble.className = "bubble " + (role === "user" ? "user-bubble" : "bot-bubble");
      bubble.textContent = text;
      wrap.appendChild(bubble);
      box.appendChild(wrap);
      box.scrollTop = box.scrollHeight;
    }

    document.getElementById("msg-input").addEventListener("keydown", (e) => {
      if (e.key === "Enter") sendMessage();
    });
  </script>
</body>
</html>"""


@app.get("/", response_class=HTMLResponse)
async def get_frontend() -> HTMLResponse:
    return HTMLResponse(content=_HTML)


@app.websocket("/ws/chat")
async def websocket_chat(websocket: WebSocket) -> None:
    await websocket.accept()
    session_id = manager.create_session()

    # Inform client of its session ID
    await websocket.send_text(json.dumps({"type": "session_init", "session_id": session_id}))

    # Record session start
    manager.log_message(
        session_id=session_id,
        raw_message="SESSION_START",
        direction="server_to_client",
        message_type="system",
        created_by="system",
    )

    try:
        while True:
            raw = await websocket.receive_text()

            # Accept both raw strings and JSON-wrapped {"content": "..."} payloads
            try:
                user_text = json.loads(raw).get("content", raw)
            except (json.JSONDecodeError, AttributeError):
                user_text = raw

            # Log incoming user message
            manager.log_message(
                session_id=session_id,
                raw_message=user_text,
                direction="client_to_server",
                message_type="text",
                created_by="user",
            )

            # Generate and log LLM response
            response_text = generate_response(user_text, session_id)
            manager.log_message(
                session_id=session_id,
                raw_message=response_text,
                direction="server_to_client",
                message_type="text",
                created_by=_BACKEND,
            )

            await websocket.send_text(
                json.dumps({"type": "message", "content": response_text, "session_id": session_id})
            )

    except WebSocketDisconnect:
        manager.log_message(
            session_id=session_id,
            raw_message="SESSION_END",
            direction="server_to_client",
            message_type="system",
            created_by="system",
        )
        manager.remove_session(session_id)


if __name__ == "__main__":
    uvicorn.run("app.main:app", host="0.0.0.0", port=8000, reload=True)
