import React, { useState, useRef, useEffect } from "react";
import ReactMarkdown from "react-markdown";
import CVAnalysis from "./components/CVAnalysis";
import { apiUrl } from "./api";

import "./App.css";

function App() {
  const [messages, setMessages] = useState([]);
  const [input, setInput] = useState("");
  const [loading, setLoading] = useState(false);
  const [debugMode, setDebugMode] = useState(false);
  const [useThinking, setUseThinking] = useState(false);
  const [useLightModel, setUseLightModel] = useState(false);
  const [activeTab, setActiveTab] = useState('chat');
  const chatBodyRef = useRef(null);
  const textareaRef = useRef(null);
  const messagesEndRef = useRef(null);

  // Scroll to bottom when messages change
  useEffect(() => {
    if (messagesEndRef.current) {
      messagesEndRef.current.scrollIntoView({ behavior: "smooth" });
    }
  }, [messages, loading]);

  // Listen for job search results from CV Analysis button
  useEffect(() => {
    const handleJobResults = (event) => {
      const { message } = event.detail;
      setMessages(prev => [...prev, {
        role: 'assistant',
        content: message
      }]);
    };

    window.addEventListener('addJobResults', handleJobResults);
    return () => window.removeEventListener('addJobResults', handleJobResults);
  }, []);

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

    // History to send to backend: previous turns only. The current turn is sent as message.
    const historyPayload = messages;

    // Add user message + empty assistant message locally for UI
    const newMessages = [
      ...messages,
      { role: "user", content: trimmed },
      { role: "assistant", content: "" },
    ];
    const assistantIndex = newMessages.length - 1;
    setMessages(newMessages);

    try {
      const res = await fetch(apiUrl("/chat"), {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          message: trimmed,
          history: historyPayload,
          debug_mode: debugMode,
          use_thinking_model: useThinking,
          use_light_model: useLightModel,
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
      const errorMsg = `오류: API 요청 중 문제가 발생했습니다. (${err.message})`;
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
    <div className="app-container">
      <div className="app-layout">
        <div className="sidebar">
          <div className="sidebar-header">
            <div className="header-title">엔터프라이즈 AI</div>
            <div className="header-subtitle">EXAONE 3.5 기반</div>
          </div>

          <nav className="sidebar-nav">
            <div className={`nav-indicator ${activeTab}`} />
            <button
              className={`nav-item ${activeTab === 'chat' ? 'active' : ''}`}
              onClick={() => setActiveTab('chat')}
            >
              <span className="icon">💬</span> 채팅
            </button>
            <button
              className={`nav-item ${activeTab === 'cv' ? 'active' : ''}`}
              onClick={() => setActiveTab('cv')}
            >
              <span className="icon">📄</span> 이력서 분석
            </button>
          </nav>

          <div className="sidebar-footer">
            <div className="model-toggle-container">
              <label className="toggle-label">사고 모드</label>
              <label className="switch">
                <input
                  type="checkbox"
                  checked={useThinking}
                  onChange={(e) => setUseThinking(e.target.checked)}
                />
                <span className="slider round"></span>
              </label>
            </div>
            <div className="model-toggle-container">
              <label className="toggle-label">경량 모델</label>
              <label className="switch">
                <input
                  type="checkbox"
                  checked={useLightModel}
                  onChange={(e) => setUseLightModel(e.target.checked)}
                />
                <span className="slider round"></span>
              </label>
            </div>
            <div className="debug-toggle-container">
              <label className="toggle-label">디버그 모드</label>
              <label className="switch">
                <input
                  type="checkbox"
                  checked={debugMode}
                  onChange={(e) => setDebugMode(e.target.checked)}
                />
                <span className="slider round"></span>
              </label>
            </div>
          </div>
        </div>

        <div className="main-content">
          <div className="card">
            <div className="card-header">
              <div className="header-title">{activeTab === 'chat' ? '채팅 워크스페이스' : '이력서 분석'}</div>
            </div>

            <div className="card-body" ref={chatBodyRef}>
              {/* Chat tab - show/hide with CSS */}
              <div style={{ display: activeTab === 'chat' ? 'flex' : 'none', flexDirection: 'column', height: '100%', gap: '16px' }}>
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
                      {m.role === "user" ? (
                        <div className="message-line">{m.content}</div>
                      ) : (
                        <div className="message-line">
                          <ReactMarkdown
                            components={{
                              a: (props) => {
                                const { node, ...linkProps } = props;
                                void node;
                                return (
                                  <a {...linkProps} target="_blank" rel="noopener noreferrer" style={{ color: '#007bff', textDecoration: 'underline' }} />
                                );
                              },
                              strong: (props) => {
                                const { node, ...strongProps } = props;
                                void node;
                                return (
                                  <strong {...strongProps} style={{ fontWeight: 'bold' }} />
                                );
                              }
                            }}
                          >
                            {m.content}
                          </ReactMarkdown>
                        </div>
                      )}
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

              {/* CV Analysis tab - show/hide with CSS, keeps component mounted */}
              <div style={{ display: activeTab === 'cv' ? 'block' : 'none' }}>
                <CVAnalysis useLightModel={useLightModel} />
              </div>
            </div>

            {activeTab === 'chat' && (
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
                      placeholder="메시지를 입력하세요..."
                    />
                    <button
                      id="send-btn"
                      type="submit"
                      className="send-btn"
                      disabled={loading || !input.trim()}
                    >
                      <svg width="24" height="24" viewBox="0 0 24 24" fill="none" xmlns="http://www.w3.org/2000/svg" style={{ minWidth: '24px' }}>
                        <path d="M12 19V5M5 12l7-7 7 7" stroke="currentColor" strokeWidth="2.5" strokeLinecap="round" strokeLinejoin="round" />
                      </svg>
                    </button>
                  </div>
                  <div className="helper-text">
                    Enter: 전송 · Shift + Enter: 줄바꿈
                  </div>
                </form>
              </div>
            )}
          </div>
        </div>
      </div>
    </div>
  );
}

export default App;
