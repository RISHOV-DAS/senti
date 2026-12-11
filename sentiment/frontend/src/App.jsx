import { useEffect, useMemo, useState } from 'react'
import { Activity, ArrowUpRight, BarChart3, ChevronDown, CircleHelp, FlaskConical, LoaderCircle, MessageSquareText, Microscope, Search, ShieldCheck, Sparkles, Target, X } from 'lucide-react'

const examples = [
  { target: 'Phone X', text: 'The battery lasts all day and the photos look fantastic.' },
  { target: 'Phone X', text: 'The price is ridiculous for what you get.' },
  { target: 'Phone X', text: 'The device comes in three colors and two storage sizes.' },
  { target: 'Phone X', text: 'Not bad at all; the camera is surprisingly sharp.' },
]

const pct = (n) => `${Number(n || 0).toFixed(1)}%`
const CONFIDENCE_THRESHOLD = 0.6
const API_BASE = import.meta.env.VITE_API_URL || ''

export default function App() {
  const [target, setTarget] = useState('Phone X')
  const [text, setText] = useState(examples[0].text)
  const [mode, setMode] = useState('target_aware')
  const [status, setStatus] = useState(null)
  const [result, setResult] = useState(null)
  const [selectedModel, setSelectedModel] = useState('Naive Bayes')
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
    let response
    try {
      const route = sourceMode === 'topic' ? 'topic' : sourceMode === 'url' ? 'url' : 'text'
      response = await fetch(`${API_BASE}/api/analyze/${route}`, {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(sourceMode === 'topic'
          ? { topic: target.trim(), keywords: topicKeywords, count: 100, mode }
          : sourceMode === 'url'
            ? { target: target.trim(), url: postUrl.trim(), mode }
            : { target: target.trim(), texts: posts, mode }),
      })
      const data = await response.json().catch(() => ({}))
      if (!response.ok) throw new Error(typeof data.detail === 'string' ? data.detail : 'Analysis failed')
      setResult(data)
    } catch (err) {
      if (sourceMode === 'topic' && response?.status === 503) {
        setError(err.message)
      } else if (response) {
        setError(err.message || `The API returned HTTP ${response.status}.`)
      } else {
        setError(`Could not reach the API at ${API_BASE || 'the Vite /api proxy'}. Start the backend at http://127.0.0.1:8000 and try again.`)
      }
    } finally { setBusy(false) }
  }

  function loadSample() {
    setTarget('Phone X')
    setText(examples.map(item => item.text).join('\n'))
    setResult(null); setError('')
  }

  const modelResult = result?.model_results?.[selectedModel]
  const selectedModelLabel = selectedModel === 'BiLSTM' ? 'TD-BiLSTM' : selectedModel
  const applyConfidenceFilter = result?.source === 'twscrape_x_search'
  const displayedPredictions = useMemo(
    () => {
      const predictions = modelResult?.predictions || []
      return applyConfidenceFilter
        ? predictions.filter(item => item.confidence >= CONFIDENCE_THRESHOLD)
        : predictions
    },
    [modelResult, applyConfidenceFilter],
  )
  const aggregate = useMemo(() => {
    const counts = { positive: 0, neutral: 0, negative: 0 }
    displayedPredictions.forEach(item => { counts[item.sentiment] += 1 })
    const total = displayedPredictions.length
    const positivePct = total ? counts.positive / total * 100 : 0
    const neutralPct = total ? counts.neutral / total * 100 : 0
    const negativePct = total ? counts.negative / total * 100 : 0
    let overall = counts.positive === counts.negative
      ? 'neutral'
      : counts.positive > counts.negative ? 'positive' : 'negative'
    if (counts.neutral > Math.max(counts.positive, counts.negative)) overall = 'neutral'
    return {
      ...counts,
      positive_pct: positivePct,
      neutral_pct: neutralPct,
      negative_pct: negativePct,
      sentiment_score: total ? (counts.positive - counts.negative) / total : 0,
      overall_sentiment: overall,
    }
  }, [displayedPredictions])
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
                <div className="provider-note"><CircleHelp size={14}/> Fetches this X post with Twscrape and your configured cookie session. Text mode works offline.</div>
              </>}
              <div className="mode-row"><div><strong>Include target as context</strong><span>Compare tweet-only vs target-aware input</span></div><button className={`switch ${mode === 'target_aware' ? 'on' : ''}`} onClick={() => setMode(mode === 'target_aware' ? 'tweet_only' : 'target_aware')} aria-label="Toggle target-aware mode"><i/></button></div>
              <button className="primary-button" onClick={analyze} disabled={busy || !target.trim() || (sourceMode === 'text' ? !posts.length : sourceMode === 'url' && !postUrl.trim())}>{busy ? <><LoaderCircle className="spin" size={17}/> Analyzing…</> : <><BarChart3 size={17}/> {sourceMode === 'topic' ? 'Fetch 100 & analyze' : 'Analyze sentiment'} <ArrowUpRight size={16}/></>}</button>
              {error && <div className="error-box"><X size={16}/><span>{error}</span></div>}
              <div className="privacy-note"><ShieldCheck size={14}/> Analysis history is stored locally on this machine.</div>
            </section>

            <section className="results-column">
              {result ? <>
                <section className="model-switcher" aria-label="Prediction results by model">
                  <div className="model-switcher-heading"><div><strong>COMPARE MODEL PREDICTIONS</strong><span>Each model scored the same posts independently.</span></div><span>{result.mode === 'target_aware' ? 'Target + text' : 'Text only'}</span></div>
                  <div className="model-tabs" role="tablist" aria-label="Choose model results">
                    {[{ key: 'Naive Bayes', label: 'Naive Bayes' }, { key: 'BiLSTM', label: 'TD-BiLSTM' }, { key: 'BERT', label: 'BERT' }].map(({ key: modelName, label }) => {
                      const modelStatus = result.model_results?.[modelName]?.status
                      const available = modelStatus === 'available'
                      const statusLabel = available ? 'Trained' : modelStatus === 'not_applicable' ? 'Not applicable' : 'Not trained'
                      return <button key={modelName} role="tab" aria-selected={selectedModel === modelName} className={`model-tab ${selectedModel === modelName ? 'selected' : ''}`} onClick={() => setSelectedModel(modelName)}><strong>{label}</strong><span className={available ? 'model-available' : modelStatus === 'not_applicable' ? 'model-na' : 'model-pending'}>{statusLabel}</span></button>
                    })}
                  </div>
                </section>
                {modelResult?.status === 'available' ? <>
                <div className="panel result-panel">
                  <div className="result-top"><div><div className="result-kicker">{displayedPredictions.length ? <><span className={`sentiment-dot ${sentimentTone}`}/>{aggregate.overall_sentiment.toUpperCase()} OVERALL</> : applyConfidenceFilter ? 'NO HIGH-CONFIDENCE POSTS' : 'NO POSTS'}</div><h2>Sentiment toward <span>{result.target}</span></h2></div><span className="result-count">{displayedPredictions.length}{applyConfidenceFilter ? ' confident' : ''}{result.requested_posts ? ` / ${result.requested_posts}` : ''} posts</span></div>
                  {result.warnings?.map((warning, index) => <div className="provider-note result-warning" key={index}><CircleHelp size={14}/>{warning}</div>)}
                  <div className="distribution">
                    {['positive', 'neutral', 'negative'].map(label => <div className="dist-row" key={label}><div className="dist-label"><i className={`legend-dot ${label}`}/><span>{label}</span><strong>{aggregate[label]}</strong></div><div className="track"><i className={label} style={{ width: pct(aggregate[`${label}_pct`]) }}/></div><span className="dist-percent">{pct(aggregate[`${label}_pct`])}</span></div>)}
                  </div>
                  <div className="score-card"><div className="score-icon"><Activity size={17}/></div><div><strong>Sentiment score</strong><span>−1 negative · 0 balanced · +1 positive</span></div><b className={aggregate.sentiment_score > 0 ? 'positive-text' : aggregate.sentiment_score < 0 ? 'negative-text' : ''}>{aggregate.sentiment_score > 0 ? '+' : ''}{aggregate.sentiment_score.toFixed(2)}</b></div>
                </div>
                {displayedPredictions.length ? <div className="panel posts-panel"><div className="posts-head"><div><h2>{applyConfidenceFilter ? `${selectedModelLabel} · confident tweet groups` : `${selectedModelLabel} · post predictions`}</h2><p>{applyConfidenceFilter ? 'Only predictions at 60% confidence or higher are shown.' : <>Showing all predictions for <b>{result.target}</b>.</>}</p></div><span className="model-chip"><i/>{selectedModelLabel}</span></div><div className="sentiment-groups">{['positive', 'negative', 'neutral'].map(label => {const items = displayedPredictions.filter(item => item.sentiment === label); return items.length ? <section className={`sentiment-group ${label}`} key={label}><div className="sentiment-group-heading"><h3>{label}</h3><span>{items.length}</span></div><div className="post-list">{items.map((item, index) => <article className="post-card" key={`${selectedModel}-${label}-${index}-${item.text}`}><div className={`post-sentiment ${item.sentiment}`}><span/></div><div className="post-content"><p>{item.text}</p><div className="post-meta"><span className={`label-pill ${item.sentiment}`}>{item.sentiment}</span><span>Confidence <b>{Math.round(item.confidence * 100)}%</b></span>{item.author && <span>@{item.author}</span>}{item.url && <a href={item.url} target="_blank" rel="noreferrer">View post</a>}</div></div><div className="confidence"><strong>{Math.round(item.confidence * 100)}%</strong><span>confidence</span></div></article>)}</div></section> : null})}</div></div> : <div className="panel posts-panel confidence-empty"><h2>{applyConfidenceFilter ? 'No predictions meet the confidence threshold' : 'No post predictions are available'}</h2><p>{applyConfidenceFilter ? `${selectedModelLabel} produced no tweet scores at 60% confidence or higher.` : 'No predictions were returned for this analysis.'}</p></div>}
                <div className="demo-disclaimer"><CircleHelp size={15}/><span>{selectedModelLabel} estimates are shown here for the selected input mode. Review its class-level metrics before drawing research conclusions.{result.source === 'twscrape_x_search' ? ' Search results come from twscrape and may be limited by X availability and account rate limits.' : ''}</span></div>
                </> : <div className="panel model-unavailable"><div className="unavailable-mark"><CircleHelp size={18}/></div><div><span className="eyebrow">{modelResult?.status === 'not_applicable' ? 'NOT APPLICABLE' : 'MODEL NOT AVAILABLE'}</span><h2>{selectedModelLabel}{modelResult?.status === 'not_applicable' ? ' requires a target-aware run' : ' has not been trained'}</h2><p>{modelResult?.message || 'Train this model and save its artifacts to enable predictions.'} The other model results remain available in the tabs above.</p></div></div>}
              </> : <div className="panel empty-state"><div className="empty-graphic"><div className="empty-orbit orbit-one"/><div className="empty-orbit orbit-two"/><div className="empty-core"><MessageSquareText size={23}/></div><div className="float-dot dot-one"/><div className="float-dot dot-two"/><div className="float-dot dot-three"/></div><h2>Your insights will appear here</h2><p>Run an analysis to see how sentiment shifts when the target is included as context.</p><div className="empty-divider"/><div className="how-it-works"><div><span>1</span><div><strong>Add a target</strong><small>What are people talking about?</small></div></div><div><span>2</span><div><strong>Paste posts</strong><small>One or more posts, one per line</small></div></div><div><span>3</span><div><strong>Explore the signal</strong><small>Distribution and individual scores</small></div></div></div></div>}
            </section>
          </div>
          <footer className="page-footer"><span><Activity size={14}/> Context Sentiment Lab</span><span>Target-aware analysis · Local research prototype</span><button><CircleHelp size={14}/> Methodology</button></footer>
        </> : <section className="panel experiments-view"><div className="eyebrow"><FlaskConical size={14}/> MODEL EVALUATION</div><h1>Experiment tracking</h1><p>Metrics are read from local artifacts produced by the training commands.</p><div className="experiment-table"><div className="table-head"><span>MODEL</span><span>INPUT</span><span>MACRO F1</span><span>STATUS</span></div>{['Naive Bayes','BiLSTM','BERT'].flatMap(model => ['tweet_only','target_aware'].map(modeKey => {const file = experimentData?.experiments?.[model]; const metric = model === 'Naive Bayes' ? file?.models?.[modeKey] : file?.runs?.[modeKey]; const notApplicable = model === 'BiLSTM' && modeKey === 'tweet_only'; const trained = Boolean(metric) && metric?.status !== 'not_applicable'; const statusLabel = notApplicable || metric?.status === 'not_applicable' ? 'Not applicable' : trained ? 'Trained' : 'Not trained'; return <div className="table-row" key={model+modeKey}><strong>{model === 'BiLSTM' ? 'TD-BiLSTM' : model}</strong><span>{notApplicable ? 'Tweet only · TD model needs target' : modeKey === 'tweet_only' ? 'Tweet only' : 'Target + text'}</span><span>{Number.isFinite(metric?.macro_f1) ? metric.macro_f1.toFixed(3) : '—'}</span><span className={notApplicable ? 'not-applicable-status' : trained ? 'trained-status' : 'pending-status'}>{statusLabel}</span></div>}))}</div></section>}
      </main>
    </div>
  )
}
