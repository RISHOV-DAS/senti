import { useEffect, useMemo, useState } from 'react'
import { Activity, ArrowUpRight, BarChart3, Check, ChevronDown, CircleHelp, FlaskConical, LoaderCircle, MessageSquareText, Microscope, Search, ShieldCheck, Sparkles, Target, X } from 'lucide-react'

const examples = [
  { target: 'Phone X', text: 'The battery lasts all day and the photos look fantastic.' },
  { target: 'Phone X', text: 'The price is ridiculous for what you get.' },
  { target: 'Phone X', text: 'The device comes in three colors and two storage sizes.' },
  { target: 'Phone X', text: 'Not bad at all; the camera is surprisingly sharp.' },
]

const pct = (n) => `${Number(n || 0).toFixed(1)}%`
const API_BASE = import.meta.env.VITE_API_URL || ''

export default function App() {
  const [target, setTarget] = useState('Phone X')
  const [text, setText] = useState(examples[0].text)
  const [mode, setMode] = useState('target_aware')
  const [status, setStatus] = useState(null)
  const [result, setResult] = useState(null)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const [activeTab, setActiveTab] = useState('analyze')
  const [experimentData, setExperimentData] = useState(null)
  const [sourceMode, setSourceMode] = useState('topic')
  const [postUrl, setPostUrl] = useState('')
  const [keywordText, setKeywordText] = useState('')

  useEffect(() => {
    fetch(`${API_BASE}/api/health`).then(r => r.json()).then(setStatus).catch(() => setStatus({ status: 'offline', model: 'demo_lexicon' }))
  }, [])

  useEffect(() => {
    if (activeTab !== 'experiments') return
    fetch(`${API_BASE}/api/experiments`).then(r => r.json()).then(setExperimentData).catch(() => setExperimentData(null))
  }, [activeTab])

  const posts = useMemo(() => text.split(/\n+/).map(value => value.trim()).filter(Boolean), [text])
  const topicKeywords = useMemo(() => keywordText.split(',').map(value => value.trim()).filter(Boolean), [keywordText])
  async function analyze() {
    if (!target.trim() || (sourceMode === 'text' && !posts.length) || (sourceMode === 'url' && !postUrl.trim())) return
    setBusy(true); setError('')
    try {
      const route = sourceMode === 'topic' ? 'topic' : sourceMode === 'url' ? 'url' : 'text'
      const response = await fetch(`${API_BASE}/api/analyze/${route}`, {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(sourceMode === 'topic'
          ? { topic: target.trim(), keywords: topicKeywords, count: 100, mode }
          : sourceMode === 'url'
            ? { target: target.trim(), url: postUrl.trim(), mode }
            : { target: target.trim(), texts: posts, mode }),
      })
      const data = await response.json()
      if (!response.ok) throw new Error(data.detail || 'Analysis failed')
      setResult(data)
    } catch (err) {
      setError(sourceMode === 'topic' && /twifork|x session/i.test(err.message)
        ? 'Twifork needs an X cookie session. Set its cookie-file path in the project .env, then restart the backend.'
        : sourceMode === 'url' && /twifork|x session/i.test(err.message)
          ? 'Twifork needs an X cookie session. Set its cookie-file path in the project .env, then restart the backend.'
          : `${err.message}. Start the API at http://127.0.0.1:8000 and try again.`)
    } finally { setBusy(false) }
  }

  function loadSample() {
    setTarget('Phone X')
    setText(examples.map(item => item.text).join('\n'))
    setResult(null); setError('')
  }

  const aggregate = result?.aggregate
  const sentimentTone = aggregate?.overall_sentiment || 'neutral'

  return (
    <div className="app-shell">
      <aside className="sidebar">
        <div className="brand"><div className="brand-mark"><Activity size={19} strokeWidth={2.5} /></div><span>Context<span className="brand-light">Lab</span></span></div>
        <div className="workspace-label">RESEARCH WORKSPACE</div>
        <button className={`nav-item ${activeTab === 'analyze' ? 'active' : ''}`} onClick={() => setActiveTab('analyze')}><Search size={17}/><span>Analyze sentiment</span><span className="nav-badge">01</span></button>
        <button className={`nav-item ${activeTab === 'experiments' ? 'active' : ''}`} onClick={() => setActiveTab('experiments')}><FlaskConical size={17}/><span>Experiments</span></button>
        <div className="sidebar-bottom">
          <div className="side-note"><div className="side-note-icon"><ShieldCheck size={17}/></div><div><strong>Research mode</strong><span>Demo predictions are labeled clearly.</span></div></div>
          <div className="profile"><div className="avatar">SL</div><div className="profile-copy"><strong>Sentiment Lab</strong><span>Local project</span></div><ChevronDown size={16} className="profile-chevron"/></div>
        </div>
      </aside>

      <main className="main-area">
        <header className="topbar"><div className="breadcrumb">Workspace <span>/</span> <strong>{activeTab === 'analyze' ? 'Analysis' : 'Experiments'}</strong></div><div className="top-actions"><span className={`connection ${status?.status === 'ok' ? 'connected' : ''}`}><i />{status?.status === 'ok' ? 'API connected' : 'API offline'}</span><button className="icon-button" title="About this project"><CircleHelp size={18}/></button></div></header>

        {activeTab === 'analyze' ? <>
          <section className="page-heading"><div><div className="eyebrow"><Sparkles size={14}/> TARGET-CONDITIONED NLP</div><h1>Understand how people feel<br className="desktop-break"/> about what matters.</h1><p>Analyze social posts with the target in context, then explore the sentiment behind the signal.</p></div><div className="heading-icon"><Microscope size={25}/></div></section>

          <div className="content-grid">
            <section className="panel input-panel">
              <div className="panel-heading"><div className="panel-icon purple"><Target size={18}/></div><div><h2>Set up an analysis</h2><p>Choose what to analyze and provide the posts.</p></div><span className="step-count">01 / 02</span></div>
              <label className="field-label" htmlFor="target">TARGET OR TOPIC <span>Required</span></label>
                <div className="target-input"><Target size={17}/><input id="target" maxLength={100} value={target} onChange={e => setTarget(e.target.value)} placeholder="e.g. a company, product, or topic" /></div>
              <div className="source-tabs" role="tablist" aria-label="Post source"><button className={sourceMode === 'topic' ? 'selected' : ''} onClick={() => setSourceMode('topic')}>Search X · 100</button><button className={sourceMode === 'text' ? 'selected' : ''} onClick={() => setSourceMode('text')}>Paste text</button><button className={sourceMode === 'url' ? 'selected' : ''} onClick={() => setSourceMode('url')}>Post URL</button></div>
                {sourceMode === 'topic' ? <>
                  <label className="field-label keyword-label" htmlFor="topic-keywords">CONTEXT KEYWORDS <span>Optional · up to 10</span></label>
                  <div className="target-input"><Search size={15}/><input id="topic-keywords" maxLength={200} value={keywordText} onChange={e => setKeywordText(e.target.value)} placeholder="e.g. battery, camera quality" /></div>
                  <div className="provider-note topic-note"><Activity size={15}/><span>Topic: up to 100 characters. Keywords: comma-separated, up to 10 phrases, 40 characters each and 200 characters total. Search is limited to English and results must mention the topic or a keyword.</span></div>
                </> : sourceMode === 'text' ? <>
                <div className="field-label posts-label"><label htmlFor="posts">POST TEXT</label><span>{posts.length} {posts.length === 1 ? 'post' : 'posts'} · one per line</span></div>
                <textarea id="posts" value={text} onChange={e => setText(e.target.value)} placeholder="Paste posts about the target, one per line…" rows={7}/>
                <div className="input-footer"><button className="text-button" onClick={loadSample}><Sparkles size={14}/> Load sample posts</button><span>Up to 500 posts</span></div>
              </> : <>
                <div className="field-label posts-label"><label htmlFor="post-url">X/TWITTER POST URL</label><span>Single post</span></div>
                <div className="target-input url-input"><input id="post-url" value={postUrl} onChange={e => setPostUrl(e.target.value)} placeholder="https://x.com/account/status/…" /></div>
                <div className="provider-note"><CircleHelp size={14}/> Fetches the post through your configured Twifork X session. Text mode works offline.</div>
              </>}
              <div className="mode-row"><div><strong>Include target as context</strong><span>Compare tweet-only vs target-aware input</span></div><button className={`switch ${mode === 'target_aware' ? 'on' : ''}`} onClick={() => setMode(mode === 'target_aware' ? 'tweet_only' : 'target_aware')} aria-label="Toggle target-aware mode"><i/></button></div>
              <button className="primary-button" onClick={analyze} disabled={busy || !target.trim() || (sourceMode === 'text' ? !posts.length : sourceMode === 'url' && !postUrl.trim())}>{busy ? <><LoaderCircle className="spin" size={17}/> Analyzing…</> : <><BarChart3 size={17}/> {sourceMode === 'topic' ? 'Fetch 100 & analyze' : 'Analyze sentiment'} <ArrowUpRight size={16}/></>}</button>
              {error && <div className="error-box"><X size={16}/><span>{error}</span></div>}
              <div className="privacy-note"><ShieldCheck size={14}/> Analysis history is stored locally on this machine.</div>
            </section>

            <section className="results-column">
              {result ? <>
                <div className="panel result-panel">
                  <div className="result-top"><div><div className="result-kicker"><span className={`sentiment-dot ${sentimentTone}`}/>{aggregate.overall_sentiment.toUpperCase()} OVERALL</div><h2>Sentiment toward <span>{result.target}</span></h2></div><span className="result-count">{result.total_posts}{result.requested_posts ? ` / ${result.requested_posts}` : ''} posts</span></div>
                  {result.insights?.length > 0 && <div className="insight-list"><strong>Overall insight</strong>{result.insights.map((insight, index) => <p key={index}>{insight}</p>)}</div>}
                  {result.warnings?.map((warning, index) => <div className="provider-note result-warning" key={index}><CircleHelp size={14}/>{warning}</div>)}
                  <div className="distribution">
                    {['positive', 'neutral', 'negative'].map(label => <div className="dist-row" key={label}><div className="dist-label"><i className={`legend-dot ${label}`}/><span>{label}</span><strong>{aggregate[label]}</strong></div><div className="track"><i className={label} style={{ width: pct(aggregate[`${label}_pct`]) }}/></div><span className="dist-percent">{pct(aggregate[`${label}_pct`])}</span></div>)}
                  </div>
                  <div className="score-card"><div className="score-icon"><Activity size={17}/></div><div><strong>Sentiment score</strong><span>−1 negative · 0 balanced · +1 positive</span></div><b className={aggregate.sentiment_score > 0 ? 'positive-text' : aggregate.sentiment_score < 0 ? 'negative-text' : ''}>{aggregate.sentiment_score > 0 ? '+' : ''}{aggregate.sentiment_score.toFixed(2)}</b></div>
                </div>
                <div className="panel posts-panel"><div className="posts-head"><div><h2>Post-level predictions</h2><p>Each post scored against <b>{result.target}</b></p></div><span className="model-chip"><i/>{result.predictions[0]?.model}</span></div><div className="post-list">{result.predictions.map((item, index) => <article className="post-card" key={`${index}-${item.text}`}><div className={`post-sentiment ${item.sentiment}`}><span/></div><div className="post-content"><p>{item.text}</p><div className="post-meta"><span className={`label-pill ${item.sentiment}`}>{item.sentiment}</span><span>Confidence <b>{Math.round(item.confidence * 100)}%</b></span>{item.author && <span>@{item.author}</span>}{item.url && <a href={item.url} target="_blank" rel="noreferrer">View post</a>}</div></div><div className="confidence"><strong>{Math.round(item.confidence * 100)}%</strong><span>confidence</span></div></article>)}</div></div>
                <div className="demo-disclaimer"><CircleHelp size={15}/><span>{result.predictions[0]?.model === 'demo_lexicon' ? 'Demo mode uses a small lexicon baseline. Treat these predictions as illustrative, not research results.' : 'Model predictions are estimates; review class-level metrics before drawing research conclusions.'}{result.source === 'twifork_x_search' || result.source === 'twifork_x_url' ? ' X posts come from Twifork and may be limited by X availability and account rate limits.' : ''}</span></div>
              </> : <div className="panel empty-state"><div className="empty-graphic"><div className="empty-orbit orbit-one"/><div className="empty-orbit orbit-two"/><div className="empty-core"><MessageSquareText size={23}/></div><div className="float-dot dot-one"/><div className="float-dot dot-two"/><div className="float-dot dot-three"/></div><h2>Your insights will appear here</h2><p>Run an analysis to see how sentiment shifts when the target is included as context.</p><div className="empty-divider"/><div className="how-it-works"><div><span>1</span><div><strong>Add a target</strong><small>What are people talking about?</small></div></div><div><span>2</span><div><strong>Paste posts</strong><small>One or more posts, one per line</small></div></div><div><span>3</span><div><strong>Explore the signal</strong><small>Distribution and individual scores</small></div></div></div></div>}
            </section>
          </div>
          <footer className="page-footer"><span><Activity size={14}/> Context Sentiment Lab</span><span>Target-aware analysis · Local research prototype</span><button><CircleHelp size={14}/> Methodology</button></footer>
        </> : <section className="panel experiments-view"><div className="eyebrow"><FlaskConical size={14}/> MODEL EVALUATION</div><h1>Experiment tracking</h1><p>Metrics are read from local artifacts produced by the training commands.</p><div className="experiment-warning"><CircleHelp size={17}/><div><strong>Demo predictions are not model evaluation.</strong><span>Use an authorized target-labeled CSV and follow <code>docs/METHODOLOGY.md</code> before reporting results. Missing values stay blank until a model has been trained.</span></div></div><div className="experiment-table"><div className="table-head"><span>MODEL</span><span>INPUT</span><span>MACRO F1</span><span>STATUS</span></div>{['Naive Bayes','BiLSTM','BERT'].flatMap(model => ['tweet_only','target_aware'].map(modeKey => {const file = experimentData?.experiments?.[model]; const metric = model === 'Naive Bayes' ? file?.models?.[modeKey] : file?.runs?.[modeKey]; return <div className="table-row" key={model+modeKey}><strong>{model}</strong><span>{modeKey === 'tweet_only' ? 'Tweet only' : 'Target + tweet'}</span><span>{Number.isFinite(metric?.macro_f1) ? metric.macro_f1.toFixed(3) : '—'}</span><span className={metric ? 'trained-status' : 'pending-status'}>{metric ? 'Trained' : 'Not trained'}</span></div>}))}</div></section>}
      </main>
    </div>
  )
}
