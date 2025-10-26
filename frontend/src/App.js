// src/App.js
import React, { useState } from "react";
import axios from "axios";
import "./App.css";

const API_BASE_URL =
  process.env.REACT_APP_API_BASE_URL || "http://localhost:8000";

function App() {
  const [query, setQuery] = useState("");
  const [messages, setMessages] = useState([]); // Stores { type: 'user' | 'assistant', text: '...' }
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);

  const handleSend = async () => {
    if (!query.trim()) return;

    const userMessage = { type: "user", text: query };
    setMessages((prevMessages) => [...prevMessages, userMessage]);
    setLoading(true);
    setError(null);
    setQuery(""); // Clear input after sending

    try {
      const response = await axios.post(`${API_BASE_URL}/query`, { query });
      const assistantMessage = {
        type: "assistant",
        text: response.data.answer,
      };
      setMessages((prevMessages) => [...prevMessages, assistantMessage]);
    } catch (err) {
      console.error("Error fetching RAG response:", err);
      setError("Failed to get an answer. Please try again.");
      setMessages((prevMessages) => [
        ...prevMessages,
        { type: "assistant", text: "Error: Could not retrieve an answer." },
      ]);
    } finally {
      setLoading(false);
    }
  };

  const handleKeyPress = (e) => {
    if (e.key === "Enter" && !loading) {
      handleSend();
    }
  };

  return (
    <div className="App">
      <h1>RAG Knowledge Assistant</h1>

      <div className="chat-container">
        {messages.map((msg, index) => (
          <div
            key={index}
            className={`message ${
              msg.type === "user" ? "user-message" : "assistant-message"
            }`}
          >
            {msg.text}
          </div>
        ))}
        {loading && (
          <div className="loading-indicator">Assistant is typing...</div>
        )}
        {error && <div className="error-message">{error}</div>}
      </div>

      <div className="input-area">
        <input
          type="text"
          value={query}
          onChange={(e) => setQuery(e.target.value)}
          onKeyPress={handleKeyPress}
          placeholder="Ask a question..."
          disabled={loading}
        />
        <button onClick={handleSend} disabled={loading}>
          Send
        </button>
      </div>
    </div>
  );
}

export default App;
