import React, { useState, useRef, useEffect } from "react";
import "./App.css";

const API_URL = "http://127.0.0.1:8000/chat"; // FastAPI endpoint

function App() {
  const [messages, setMessages] = useState([]);
  const [input, setInput] = useState("");
  const [loading, setLoading] = useState(false);
  const [debugMode, setDebugMode] = useState(false);
  const [useThinking, setUseThinking] = useState(false);
  const chatBodyRef = useRef(null);
  const textareaRef = useRef(null);

  // Scroll to bottom when messages change
  useEffect(() => {
    if (chatBodyRef.current) {
      chatBodyRef.current.scrollTop = chatBodyRef.current.scrollHeight;
    }
  }, [messages, loading]);

  // Auto-resize textarea
  useEffect(() => {
    const el = textareaRef.current;
    if (!el) return;
    el.style.height = "auto";
    el.style.height = el.scrollHeight + "px";
  }, [input]);

  const handleSubmit = async (e) => {
    e.preventDefault();
    const trimmed = input.trim();
    if (!trimmed || loading) return;

    setLoading(true);
    setInput("");

    if (textareaRef.current) {
      textareaRef.current.style.height = "auto";
    }

    // History to send to backend: all previous turns + this user message
    const historyPayload = [
      ...messages,                 // previous chat turns
      { role: "user", content: trimmed },  // current user turn
    ];

    // Add user message + empty assistant message locally for UI
    const newMessages = [
      ...messages,
      { role: "user", content: trimmed },
      { role: "assistant", content: "" },
    ];
    const assistantIndex = newMessages.length - 1;
    setMessages(newMessages);

    try {
      const res = await fetch(API_URL, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          message: trimmed,
          history: historyPayload,
          debug_mode: debugMode,
          use_thinking_model: useThinking,
        }),
      });

      if (!res.ok) {
        throw new Error(`HTTP ${res.status}`);
      }

      if (!res.body) {
        throw new Error("Stream not supported in this browser/response.");
      }

      const reader = res.body.getReader();
      const decoder = new TextDecoder("utf-8");

      while (true) {
        const { value, done } = await reader.read();
        if (done) break;

        const chunk = decoder.decode(value, { stream: true });
        if (!chunk) continue;

        // Append chunk to last assistant message
        setMessages((prev) => {
          const updated = [...prev];
          const msg = updated[assistantIndex];

          if (!msg) return prev;
          updated[assistantIndex] = {
            ...msg,
            content: msg.content + chunk,
          };
          return updated;
        });
      }
    } catch (err) {
      const errorMsg = `Error: API 요청 중 문제가 발생했습니다. (${err.message})`;
      setMessages((prev) => {
        const updated = [...prev];
        if (updated[assistantIndex]) {
          updated[assistantIndex] = {
            ...updated[assistantIndex],
            content: errorMsg,
          };
        } else {
          updated.push({ role: "assistant", content: errorMsg });
        }
        return updated;
      });
    } finally {
      setLoading(false);
    }
  };

  const handleKeyDown = (e) => {
    // Enter: send, Shift+Enter: new line
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      handleSubmit(e);
    }
  };

  return (
    <div className="app-wrapper">
      <div className="card">
        <div className="card-header">
          <div className="header-left">
            <div className="logo-circle">
              <svg
                width="24"
                height="24"
                viewBox="0 0 24 24"
                fill="none"
                xmlns="http://www.w3.org/2000/svg"
              >
                <path
                  d="M12 2L2 7L12 12L22 7L12 2Z"
                  stroke="currentColor"
                  strokeWidth="2"
                  strokeLinecap="round"
                  strokeLinejoin="round"
                />
                <path
                  d="M2 17L12 22L22 17"
                  stroke="currentColor"
                  strokeWidth="2"
                  strokeLinecap="round"
                  strokeLinejoin="round"
                />
                <path
                  d="M2 12L12 17L22 12"
                  stroke="currentColor"
                  strokeWidth="2"
                  strokeLinecap="round"
                  strokeLinejoin="round"
                />
              </svg>
            </div>
            <div className="header-titles">
              <div className="header-title">Enterprise AI</div>
              <div className="header-subtitle">Powered by EXAONE 3.5</div>
            </div>
          </div>
          <div className="header-right">
            <label className="debug-toggle">
              <span className="debug-label">Thinking Mode</span>
              <input
                type="checkbox"
                className="debug-checkbox"
                checked={useThinking}
                onChange={() => setUseThinking(!useThinking)}
                disabled={loading}
              />
              <span className="debug-slider"></span>
            </label>

            <label className="debug-toggle">
              <span className="debug-label">Debug Mode</span>
              <input
                type="checkbox"
                className="debug-checkbox"
                checked={debugMode}
                onChange={() => setDebugMode(!debugMode)}
              />
              <span className="debug-slider"></span>
            </label>
            <div className="status-pill">
              <span className="status-dot" />
              <span>Online</span>
            </div>
          </div>
        </div>

        <div className="card-body" ref={chatBodyRef}>
          {messages.length === 0 && (
            <div className="empty-state">오늘은 무엇을 도와드릴까요?</div>
          )}
          {messages.map((m, idx) => {
            if (loading && idx === messages.length - 1 && m.role === "assistant" && !m.content) {
              return null;
            }
            return (
              <div
                key={idx}
                className={`chat-message ${m.role === "user" ? "user" : "assistant"
                  }`}
              >
                {m.content.split("\n").map((line, i) => {
                  // Check if line starts with ** and ends with ** (or just contains it as a title)
                  const titleMatch = line.match(/^\*\*(.*?)\*\*[:]?$/);
                  if (titleMatch) {
                    return (
                      <div key={i} className="message-subtitle">
                        {titleMatch[1]}
                      </div>
                    );
                  }

                  // Check for markdown headers (###, ##, #)
                  const headerMatch = line.match(/^(#{1,6})\s+(.*)$/);
                  if (headerMatch) {
                    return (
                      <div key={i} className="message-subtitle">
                        {headerMatch[2]}
                      </div>
                    );
                  }

                  // Handle normal bold text inside the line
                  const parts = line.split(/(\*\*.*?\*\*)/g);
                  return (
                    <div key={i} className="message-line">
                      {parts.map((part, j) => {
                        if (part.startsWith("**") && part.endsWith("**")) {
                          return <strong key={j}>{part.slice(2, -2)}</strong>;
                        }
                        return <span key={j}>{part}</span>;
                      })}
                    </div>
                  );
                })}
              </div>
            );
          })}

          {loading && messages.length > 0 && messages[messages.length - 1].role === "assistant" && messages[messages.length - 1].content === "" && (
            <div className="chat-message assistant">
              <div className="typing-indicator">
                <span className="typing-dot" />
                <span className="typing-dot" />
                <span className="typing-dot" />
              </div>
            </div>
          )}
        </div>

        <div className="card-footer">
          <form id="chat-form" onSubmit={handleSubmit}>
            <div className="input-container">
              <textarea
                id="chat-input"
                className="textarea"
                rows={1}
                ref={textareaRef}
                value={input}
                onChange={(e) => setInput(e.target.value)}
                onKeyDown={handleKeyDown}
                placeholder="Type your message..."
              />
              <button
                id="send-btn"
                type="submit"
                className="send-btn"
                disabled={loading || !input.trim()}
              >
                <span className="send-icon-text">↑</span>
              </button>
            </div>
            <div className="helper-text">
              Press Enter to send · Shift + Enter for new line
            </div>
          </form>
        </div>
      </div>
    </div>
  );
}

export default App;
