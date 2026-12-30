import { useState, useEffect, useRef, useCallback } from 'react'

const API_BASE = import.meta.env.VITE_API_BASE_URL || 'http://localhost:8000'

function formatApiError(detail, fallback) {
  if (!detail) return fallback
  if (typeof detail === 'string') return detail
  if (Array.isArray(detail)) {
    return detail.map((item) => item.msg || JSON.stringify(item)).join('; ')
  }
  return JSON.stringify(detail)
}

function renderInlineFormatting(text) {
  const parts = []
  const regex = /(\*\*\*[^*]+\*\*\*|\*\*[^*]+\*\*|\*[^*\n]+\*|`[^`]+`)/g
  let lastIndex = 0
  let match
  let key = 0

  while ((match = regex.exec(text)) !== null) {
    if (match.index > lastIndex) {
      parts.push(text.slice(lastIndex, match.index))
    }
    const token = match[0]
    if (token.startsWith('***') && token.endsWith('***')) {
      parts.push(<strong key={key++}><em>{token.slice(3, -3)}</em></strong>)
    } else if (token.startsWith('**') && token.endsWith('**')) {
      parts.push(<strong key={key++}>{token.slice(2, -2)}</strong>)
    } else if (token.startsWith('*') && token.endsWith('*')) {
      parts.push(<em key={key++}>{token.slice(1, -1)}</em>)
    } else if (token.startsWith('`') && token.endsWith('`')) {
      parts.push(<code key={key++} className="inline-code">{token.slice(1, -1)}</code>)
    }
    lastIndex = regex.lastIndex
  }
  if (lastIndex < text.length) {
    parts.push(text.slice(lastIndex))
  }
  return parts
}

function FormattedMessage({ content }) {
  if (!content) return null
  const lines = content.split('\n')
  const elements = []
  let i = 0
  let key = 0

  while (i < lines.length) {
    const line = lines[i]
    const trimmed = line.trim()

    if (!trimmed) {
      i++
      continue
    }

    // Horizontal rule (---, ***, ___)
    if (/^([-*_])\1{2,}$/.test(trimmed)) {
      elements.push(<hr key={key++} className="md-hr" />)
      i++
      continue
    }

    // Markdown table block
    if (trimmed.startsWith('|') && trimmed.endsWith('|')) {
      const tableLines = []
      while (i < lines.length && lines[i].trim().startsWith('|')) {
        tableLines.push(lines[i].trim())
        i++
      }
      const parseRow = (r) => r.slice(1, -1).split('|').map((c) => c.trim())
      const rows = tableLines
        .filter((r) => !/^\|[\s:-]+\|$/.test(r.replace(/\|/g, '|').replace(/[^|:\-\s]/g, 'x')))
        .filter((r) => !/^[\s|:-]+$/.test(r))
      if (rows.length > 0) {
        const header = parseRow(rows[0])
        const body = rows.slice(1).map(parseRow)
        elements.push(
          <div key={key++} className="md-table-wrap">
            <table className="md-table">
              <thead>
                <tr>{header.map((cell, ci) => <th key={ci}>{renderInlineFormatting(cell)}</th>)}</tr>
              </thead>
              <tbody>
                {body.map((r, ri) => (
                  <tr key={ri}>{r.map((cell, ci) => <td key={ci}>{renderInlineFormatting(cell)}</td>)}</tr>
                ))}
              </tbody>
            </table>
          </div>
        )
        continue
      }
    }

    // Headings
    const headingMatch = trimmed.match(/^(#{1,3})\s+(.*)$/)
    if (headingMatch) {
      elements.push(
        <div key={key++} className="md-heading">
          {renderInlineFormatting(headingMatch[2])}
        </div>
      )
      i++
      continue
    }

    // Unordered list (* or -)
    if (/^[-*•]\s+/.test(trimmed)) {
      const items = []
      while (i < lines.length && /^[-*•]\s+/.test(lines[i].trim())) {
        items.push(lines[i].trim().replace(/^[-*•]\s+/, ''))
        i++
      }
      elements.push(
        <ul key={key++} className="md-list">
          {items.map((item, idx) => <li key={idx}>{renderInlineFormatting(item)}</li>)}
        </ul>
      )
      continue
    }

    // Ordered list (1. 2. ...)
    if (/^\d+\.\s+/.test(trimmed)) {
      const items = []
      while (i < lines.length && /^\d+\.\s+/.test(lines[i].trim())) {
        items.push(lines[i].trim().replace(/^\d+\.\s+/, ''))
        i++
      }
      elements.push(
        <ol key={key++} className="md-list">
          {items.map((item, idx) => <li key={idx}>{renderInlineFormatting(item)}</li>)}
        </ol>
      )
      continue
    }

    // Regular paragraph line
    elements.push(
      <p key={key++} className="md-paragraph">
        {renderInlineFormatting(line)}
      </p>
    )
    i++
  }

  return <>{elements}</>
}

function App() {
  // Authentication State
  const [token, setToken] = useState(localStorage.getItem('token') || '')
  const [user, setUser] = useState(null)
  
  // Auth Form State
  const [isLogin, setIsLogin] = useState(true)
  const [email, setEmail] = useState('')
  const [password, setPassword] = useState('')
  const [username, setUsername] = useState('')
  const [errorMsg, setErrorMsg] = useState('')
  const [loadingAuth, setLoadingAuth] = useState(false)

  // Chat State
  const [chats, setChats] = useState([])
  const [currentChatId, setCurrentChatId] = useState('')
  const [messages, setMessages] = useState([])
  const [inputText, setInputText] = useState('')
  const [generating, setGenerating] = useState(false)
  const [sidebarOpen, setSidebarOpen] = useState(true)
  
  // Citation Preview State
  const [activeCitation, setActiveCitation] = useState(null)

  // Document Ingestion State
  const [uploadingDoc, setUploadingDoc] = useState(false)
  const [uploadStatus, setUploadStatus] = useState(null)

  const messagesEndRef = useRef(null)

  const handleLogout = useCallback(() => {
    setToken('')
    localStorage.removeItem('token')
  }, [])

  const fetchUserProfile = useCallback(async () => {
    try {
      const res = await fetch(`${API_BASE}/api/auth/me`, {
        headers: { 'Authorization': `Bearer ${token}` }
      })
      if (res.ok) {
        const data = await res.json()
        setUser(data)
      } else {
        handleLogout()
      }
    } catch (err) {
      console.error(err)
      handleLogout()
    }
  }, [token, handleLogout])

  const fetchChatsList = useCallback(async () => {
    try {
      const res = await fetch(`${API_BASE}/api/chats`, {
        headers: { 'Authorization': `Bearer ${token}` }
      })
      if (res.ok) {
        const data = await res.json()
        setChats(data)
      }
    } catch (err) {
      console.error(err)
    }
  }, [token])

  // Fetch current user details if token exists
  useEffect(() => {
    if (token) {
      localStorage.setItem('token', token)
      fetchUserProfile()
      fetchChatsList()
    } else {
      localStorage.removeItem('token')
      setUser(null)
      setChats([])
      setMessages([])
      setCurrentChatId('')
    }
  }, [token, fetchUserProfile, fetchChatsList])

  // Scroll to bottom on new messages
  useEffect(() => {
    messagesEndRef.current?.scrollIntoView({ behavior: 'smooth' })
  }, [messages, generating])

  const handleAuthSubmit = async (e) => {
    e.preventDefault()
    setErrorMsg('')
    setLoadingAuth(true)

    const endpoint = isLogin ? '/api/auth/login' : '/api/auth/register'
    const body = isLogin 
      ? { email, password } 
      : { username, email, password, role: 'Employee' }

    try {
      const res = await fetch(`${API_BASE}${endpoint}`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(body)
      })
      const data = await res.json()
      
      if (!res.ok) {
        throw new Error(formatApiError(data.detail, 'Authentication failed'))
      }

      if (isLogin) {
        setToken(data.token)
      } else {
        // Switch to login view after successful registration
        setIsLogin(true)
        setErrorMsg('Registration successful! Please login.')
      }
    } catch (err) {
      setErrorMsg(err.message)
    } finally {
      setLoadingAuth(false)
    }
  }

  const selectChat = async (chatId) => {
    setCurrentChatId(chatId)
    try {
      const res = await fetch(`${API_BASE}/api/chats/${chatId}`, {
        headers: { 'Authorization': `Bearer ${token}` }
      })
      if (res.ok) {
        const data = await res.json()
        setMessages(data.messages || [])
      }
    } catch (err) {
      console.error(err)
    }
  }

  const startNewChat = async () => {
    try {
      const res = await fetch(`${API_BASE}/api/chats/create`, {
        method: 'POST',
        headers: { 'Authorization': `Bearer ${token}` }
      })
      if (res.ok) {
        const data = await res.json()
        await fetchChatsList()
        selectChat(data.id)
      }
    } catch (err) {
      console.error(err)
    }
  }

  const deleteChat = async (chatId, e) => {
    e.stopPropagation()
    if (!confirm('Are you sure you want to delete this conversation?')) return
    
    try {
      const res = await fetch(`${API_BASE}/api/chats/${chatId}`, {
        method: 'DELETE',
        headers: { 'Authorization': `Bearer ${token}` }
      })
      if (res.ok) {
        if (currentChatId === chatId) {
          setCurrentChatId('')
          setMessages([])
        }
        fetchChatsList()
      }
    } catch (err) {
      console.error(err)
    }
  }

  const handleDocumentUpload = async (e) => {
    const file = e.target.files[0]
    if (!file) return

    setUploadingDoc(true)
    setUploadStatus({ type: 'info', message: 'Ingesting document...' })

    const formData = new FormData()
    formData.append('file', file)

    try {
      const res = await fetch(`${API_BASE}/api/documents/upload`, {
        method: 'POST',
        headers: {
          'Authorization': `Bearer ${token}`
        },
        body: formData
      })
      const data = await res.json()

      if (res.ok) {
        setUploadStatus({ 
          type: 'success', 
          message: `Ingested ${data.chunks_count} chunks successfully.` 
        })
      } else {
        throw new Error(formatApiError(data.detail, 'Ingestion failed'))
      }
    } catch (err) {
      setUploadStatus({ type: 'error', message: err.message })
    } finally {
      setUploadingDoc(false)
      e.target.value = ''
      setTimeout(() => setUploadStatus(null), 5000)
    }
  }

  const sendMessage = async (textToSend) => {
    const text = textToSend || inputText
    if (!text.trim()) return

    let activeId = currentChatId
    
    // Create new chat session if none is active
    if (!activeId) {
      try {
        const res = await fetch(`${API_BASE}/api/chats/create`, {
          method: 'POST',
          headers: { 'Authorization': `Bearer ${token}` }
        })
        if (res.ok) {
          const data = await res.json()
          activeId = data.id
          setCurrentChatId(activeId)
        } else {
          return
        }
      } catch (err) {
        console.error(err)
        return
      }
    }

    // Update UI immediately with user message
    const tempUserMsg = {
      id: Math.random().toString(),
      role: 'user',
      content: text,
      timestamp: new Date().toISOString()
    }
    setMessages(prev => [...prev, tempUserMsg])
    setInputText('')
    setGenerating(true)

    try {
      const res = await fetch(`${API_BASE}/api/chats/${activeId}/message`, {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
          'Authorization': `Bearer ${token}`
        },
        body: JSON.stringify({ message: text })
      })
      const data = await res.json()
      
      if (res.ok) {
        // Update messages with final assistant answer
        setMessages(prev => {
          // Remove temp message if any and append user + assistant messages
          return [...prev.filter(m => m.id !== tempUserMsg.id), 
                  data.user_message || tempUserMsg, 
                  data.message]
        })
        fetchChatsList()
      } else {
        throw new Error(formatApiError(data.detail, 'Failed to generate response'))
      }
    } catch (err) {
      setMessages(prev => [
        ...prev,
        {
          id: Math.random().toString(),
          role: 'assistant',
          content: `Error: ${err.message}`,
          timestamp: new Date().toISOString()
        }
      ])
    } finally {
      setGenerating(false)
    }
  }

  const handleSuggestionClick = (prompt) => {
    sendMessage(prompt)
  }

  // Get color class for roles
  const getRoleClass = (r) => {
    if (r === 'Supervisor') return 'role-manager'
    return 'role-employee'
  }

  if (!token) {
    return (
      <div className="auth-container">
        <div className="auth-card">
          <div className="auth-header">
            <h1 className="auth-title">Enterprise Knowledge System 2.0</h1>
            <p className="auth-subtitle">
              {isLogin ? 'Login to your account' : 'Create a new employee account'}
            </p>
          </div>
          
          {errorMsg && (
            <div style={{ color: '#f2b8b5', background: 'rgba(242,184,181,0.1)', padding: '12px', borderRadius: '8px', marginBottom: '20px', fontSize: '0.9rem' }}>
              {errorMsg}
            </div>
          )}

          <form onSubmit={handleAuthSubmit}>
            {!isLogin && (
              <div className="form-group">
                <label className="form-label">Full Name</label>
                <input
                  type="text"
                  className="form-input"
                  required
                  value={username}
                  onChange={(e) => setUsername(e.target.value)}
                  placeholder="John Doe"
                />
              </div>
            )}
            
            <div className="form-group">
              <label className="form-label">Work Email</label>
              <input
                type="email"
                className="form-input"
                required
                value={email}
                onChange={(e) => setEmail(e.target.value)}
                placeholder="name@company.com"
              />
            </div>

            <div className="form-group">
              <label className="form-label">Password</label>
              <input
                type="password"
                className="form-input"
                required
                value={password}
                onChange={(e) => setPassword(e.target.value)}
                placeholder="••••••••"
              />
            </div>

            <button type="submit" className="auth-btn" disabled={loadingAuth}>
              {loadingAuth ? 'Processing...' : isLogin ? 'Sign In' : 'Register'}
            </button>
          </form>

          <div className="auth-footer">
            {isLogin ? (
              <>
                New employee?{' '}
                <span className="auth-link" onClick={() => setIsLogin(false)}>
                  Register clearance
                </span>
              </>
            ) : (
              <>
                Already registered?{' '}
                <span className="auth-link" onClick={() => setIsLogin(true)}>
                  Sign In
                </span>
              </>
            )}
          </div>
          
          <div style={{ marginTop: '20px', paddingTop: '15px', borderTop: '1px solid rgba(255,255,255,0.05)', fontSize: '0.8rem', color: 'var(--text-muted)', textAlign: 'center' }}>
            <strong>Demo Accounts:</strong><br />
            supervisor@company.com / supervisor123 (Supervisor)<br />
            employee@company.com / employee123 (Employee)
          </div>
        </div>
      </div>
    )
  }

  return (
    <div className="app-layout">
      {/* Collapsible Sidebar */}
      <aside className={`sidebar ${sidebarOpen ? '' : 'collapsed'}`}>
        <div className="sidebar-header">
          <button className="new-chat-btn" onClick={startNewChat}>
            <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
              <path d="M12 5v14M5 12h14"/>
            </svg>
            New Chat
          </button>
        </div>

        <div className="sidebar-scroll">
          <div className="sidebar-section-title">Recent conversations</div>
          <div className="chat-list">
            {chats.map((chat) => (
              <div 
                key={chat.id} 
                className={`chat-item ${currentChatId === chat.id ? 'active' : ''}`}
                onClick={() => selectChat(chat.id)}
              >
                <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" style={{ marginRight: '10px', flexShrink: 0 }}>
                  <path d="M21 15a2 2 0 0 1-2 2H7l-4 4V5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2z"/>
                </svg>
                <div className="chat-item-title">{chat.title}</div>
                


                <button className="delete-chat-btn" onClick={(e) => deleteChat(chat.id, e)}>
                  <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
                    <polyline points="3 6 5 6 21 6"/>
                    <path d="M19 6v14a2 2 0 0 1-2 2H7a2 2 0 0 1-2-2V6m3 0V4a2 2 0 0 1 2-2h4a2 2 0 0 1 2 2v2"/>
                  </svg>
                </button>
              </div>
            ))}
            {chats.length === 0 && (
              <div style={{ padding: '0 8px', fontSize: '0.85rem', color: 'var(--text-muted)' }}>
                No chats yet
              </div>
            )}
          </div>

          {user?.role === 'Supervisor' && (
            <div className="supervisor-upload-section" style={{ marginTop: '24px', padding: '16px 8px', borderTop: '1px solid rgba(255,255,255,0.05)' }}>
              <div style={{ fontSize: '0.75rem', textTransform: 'uppercase', color: 'var(--text-muted)', letterSpacing: '0.8px', marginBottom: '8px', paddingLeft: '8px' }}>
                Supervisor Console
              </div>
              <input 
                type="file" 
                accept=".pdf" 
                id="pdf-upload-input" 
                style={{ display: 'none' }} 
                onChange={handleDocumentUpload}
                disabled={uploadingDoc}
              />
              <button 
                className="new-chat-btn" 
                style={{ width: '100%', gap: '8px', fontSize: '0.82rem', padding: '10px 14px', background: 'rgba(211, 179, 252, 0.08)', borderColor: 'rgba(211, 179, 252, 0.25)', color: '#d3b3fc' }}
                onClick={() => document.getElementById('pdf-upload-input').click()}
                disabled={uploadingDoc}
              >
                <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
                  <path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4M17 8l-5-5-5 5M12 3v12"/>
                </svg>
                {uploadingDoc ? 'Ingesting...' : 'Ingest PDF Document'}
              </button>
              {uploadStatus && (
                <div style={{ fontSize: '0.72rem', marginTop: '8px', paddingLeft: '8px', color: uploadStatus.type === 'success' ? '#a8c7fa' : uploadStatus.type === 'info' ? '#d3b3fc' : '#f2b8b5' }}>
                  {uploadStatus.message}
                </div>
              )}
            </div>
          )}
        </div>

        <div className="sidebar-footer">
          {user && (
            <div className="user-profile">
              <div className="user-avatar">
                {user.username?.charAt(0)?.toUpperCase() || '?'}
              </div>
              <div className="user-details">
                <span className="user-name">{user.username}</span>
                <span className={`user-role-badge ${getRoleClass(user.role)}`}>
                  {user.role}
                </span>
              </div>
            </div>
          )}
          <button className="logout-btn" onClick={handleLogout}>
            Log Out
          </button>
        </div>
      </aside>

      {/* Main Chat Workspace */}
      <main className="chat-area">
        <header className="chat-area-header">
          <button className="menu-toggle" onClick={() => setSidebarOpen(!sidebarOpen)}>
            <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
              <line x1="3" y1="12" x2="21" y2="12"/>
              <line x1="3" y1="6" x2="21" y2="6"/>
              <line x1="3" y1="18" x2="21" y2="18"/>
            </svg>
          </button>
          <div className="chat-header-title">Enterprise Knowledge System 2.0</div>
          <div style={{ marginLeft: 'auto', fontSize: '0.85rem', color: 'var(--text-muted)' }}>
            RBAC Protocol Level: <strong style={{ color: user?.role === 'Supervisor' ? '#d3b3fc' : '#a8c7fa' }}>{user?.role}</strong>
          </div>
        </header>

        {messages.length === 0 && !generating ? (
          /* Welcome screen like Gemini */
          <div className="chat-empty-container">
            <div className="welcome-section">
              <h1 className="welcome-title">
                Hello, <span className="welcome-gradient">{user?.username ? user.username.split(' ')[0] : 'there'}</span>
              </h1>
              <p className="welcome-subtitle">Ask anything about the Employee Handbook.</p>
            </div>
            
            <div className="suggestions-grid">
              <div className="suggestion-card" onClick={() => handleSuggestionClick("What are the sick leave benefits at the company?")}>
                <p className="suggestion-text">What are the sick leave benefits at the company?</p>
                <div className="suggestion-icon">→</div>
              </div>
              <div className="suggestion-card" onClick={() => handleSuggestionClick("Show me the policy regarding holidays and paid time off.")}>
                <p className="suggestion-text">Show me the policy regarding holidays and paid time off.</p>
                <div className="suggestion-icon">→</div>
              </div>
              <div className="suggestion-card" onClick={() => handleSuggestionClick("How are salary reviews or personnel file access managed?")}>
                <p className="suggestion-text">How are salary reviews or personnel file access managed?</p>
                <div className="suggestion-icon">→</div>
              </div>
              <div className="suggestion-card" onClick={() => handleSuggestionClick("What is the company policy on harassment?")}>
                <p className="suggestion-text">What is the company policy on harassment?</p>
                <div className="suggestion-icon">→</div>
              </div>
            </div>
          </div>
        ) : (
          /* Messages Area */
          <div className="messages-container">
            {messages.map((msg) => (
              <div key={msg.id} className="message-wrapper">
                <div className={`message-icon ${msg.role}`}>
                  {msg.role === 'user' ? 'U' : 'AI'}
                </div>
                <div className="message-content-box">
                  <div className="message-sender-name">
                    {msg.role === 'user' ? 'You' : 'Assistant'}
                  </div>
                  <div className="message-text">
                    {msg.role === 'assistant' ? <FormattedMessage content={msg.content} /> : msg.content}
                  </div>
                  
                  {/* Automated Citations Display */}
                  {msg.role === 'assistant' && msg.sources && msg.sources.length > 0 && (
                    <div className="citations-box">
                      <div className="citations-header">
                        <svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.5">
                          <path d="M12 22c5.523 0 10-4.477 10-10S17.523 2 12 2 2 6.477 2 12s4.477 10 10 10z"/>
                          <path d="M12 16v-4"/>
                          <path d="M12 8h.01"/>
                        </svg>
                        Automated Citations (Authorized References)
                      </div>
                      <div className="citations-list">
                        {msg.sources.map((src, index) => (
                          <div 
                            key={index} 
                            className="citation-tag"
                            onClick={() => setActiveCitation(src)}
                          >
                            <span>[{index + 1}] {src.source} (p. {src.page})</span>
                            <span className="citation-score">Match: {Math.round(src.score * 100)}%</span>
                          </div>
                        ))}
                      </div>
                    </div>
                  )}
                </div>
              </div>
            ))}
            
            {/* Loading Indicator */}
            {generating && (
              <div className="message-wrapper">
                <div className="message-icon assistant">AI</div>
                <div className="message-content-box">
                  <div className="message-sender-name">Assistant</div>
                  <div className="generating-indicator">
                    <div className="generating-bar"></div>
                  </div>
                </div>
              </div>
            )}
            <div ref={messagesEndRef} />
          </div>
        )}

        {/* Input Bar */}
        <div className="input-area-container">
          <div className="input-box-wrapper">
            <textarea
              className="input-box"
              placeholder="Ask a question about employee policies..."
              rows="1"
              value={inputText}
              onChange={(e) => setInputText(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === 'Enter' && !e.shiftKey) {
                  e.preventDefault()
                  sendMessage()
                }
              }}
              disabled={generating}
            />
            <div className="input-actions">
              <button 
                className={`send-message-btn ${inputText.trim() ? 'active' : ''}`}
                onClick={() => sendMessage()}
                disabled={generating || !inputText.trim()}
              >
                <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.5">
                  <line x1="22" y1="2" x2="11" y2="13"/>
                  <polygon points="22 2 15 22 11 13 2 9 22 2"/>
                </svg>
              </button>
            </div>
          </div>
          <div className="input-disclaimer">
            RBAC Protocol Active. Document ingestion is restricted to Supervisors; all chats are isolated per user.
          </div>
        </div>
      </main>

      {/* Citation Preview Drawer */}
      {activeCitation && (
        <div className="citation-drawer-overlay" onClick={() => setActiveCitation(null)}>
          <div className="citation-drawer" onClick={(e) => e.stopPropagation()}>
            <div className="drawer-header">
              <div className="drawer-title">Reference Citation Details</div>
              <button className="close-drawer-btn" onClick={() => setActiveCitation(null)}>×</button>
            </div>
            
            <div className="drawer-body">
              <div className="drawer-meta-grid">
                <div className="drawer-meta-card">
                  <div className="drawer-meta-label">Document Source</div>
                  <div className="drawer-meta-value">{activeCitation.source}</div>
                </div>
                <div className="drawer-meta-card">
                  <div className="drawer-meta-label">Page Number</div>
                  <div className="drawer-meta-value">Page {activeCitation.page}</div>
                </div>
                <div className="drawer-meta-card">
                  <div className="drawer-meta-label">Retrieval Score</div>
                  <div className="drawer-meta-value">{(activeCitation.score * 100).toFixed(1)}%</div>
                </div>
                <div className="drawer-meta-card">
                  <div className="drawer-meta-label">Security Clearance</div>
                  <div className="drawer-meta-value" style={{ color: user?.role === 'Supervisor' ? '#d3b3fc' : '#a8c7fa' }}>
                    {user?.role || 'Employee'} Level
                  </div>
                </div>
              </div>
              
              <div className="drawer-content-section">
                <div className="drawer-content-title">Handbook Excerpt</div>
                <div className="drawer-content-text">
                  {(activeCitation.preview || '').replace(/\\n/g, '\n')}
                </div>
              </div>
            </div>
          </div>
        </div>
      )}
    </div>
  )
}

export default App
