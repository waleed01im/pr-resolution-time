import { useEffect, useState } from 'react'
import { GitBranch, GitPullRequest, BrainCircuit, ChevronDown, Activity, AlertCircle,
  Sun, Moon, CheckCircle2, Type } from 'lucide-react'
import './App.css'

const API_URL = import.meta.env.VITE_API_URL || 'http://127.0.0.1:5000'

const RANGES = [
  ['within_1_day', 'Within 1 day'],
  ['1_to_7_days', '1 to 7 days'],
  ['7_to_30_days', '7 to 30 days'],
  ['not_within_30_days', 'Not within 30 days']
]

const percent = value => `${(value * 100).toFixed(2)}%`

function Bar({ value }) {
  return (
    <div className="probability-bar">
      <div className="probability-fill" style={{ width: percent(value) }} />
    </div>
  )
}

function TimeCard({ title, values }) {
  return (
    <div className="probability-card">
      <div className="probability-top">
        <span>{title}</span>
        <Activity size={17} />
      </div>
      {RANGES.map(([key, label]) => (
        <div className="range-row" key={key}>
          <div><span>{label}</span><b>{percent(values[key])}</b></div>
          <Bar value={values[key]} />
        </div>
      ))}
    </div>
  )
}

function Kpi({ label, value, note, Icon }) {
  return (
    <div className="card kpi-card">
      <div className="kpi-top"><span>{label}</span><Icon size={18} /></div>
      <strong className="kpi-text">{value}</strong>
      <small>{note}</small>
    </div>
  )
}

// Loads a list from the backend. The key stops an old list showing for a new selection.
function useList(url) {
  const [data, setData] = useState({ url: '', items: [], failed: false })

  useEffect(() => {
    if (!url) return
    let active = true
    fetch(url)
      .then(response => {
        if (!response.ok) throw new Error()
        return response.json()
      })
      .then(items => active && setData({ url, items, failed: false }))
      .catch(() => active && setData({ url, items: [], failed: true }))
    return () => { active = false }
  }, [url])

  const current = url && data.url === url
  return {
    items: current ? data.items : [],
    failed: Boolean(current && data.failed),
    loading: Boolean(url && !current)
  }
}

function App() {
  const [theme, setTheme] = useState(() => localStorage.getItem('theme') || 'light')
  const [repos, setRepos] = useState([])
  const [repo, setRepo] = useState('')
  const [author, setAuthor] = useState('')
  const [title, setTitle] = useState('')
  const [result, setResult] = useState(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')

  useEffect(() => {
    document.documentElement.setAttribute('data-theme', theme)
    localStorage.setItem('theme', theme)
  }, [theme])

  useEffect(() => {
    fetch(`${API_URL}/repos`)
      .then(response => {
        if (!response.ok) throw new Error()
        return response.json()
      })
      .then(setRepos)
      .catch(() => setError('Could not load repositories. Start the backend, then refresh.'))
  }, [])

  const authors = useList(repo ? `${API_URL}/authors?repo=${encodeURIComponent(repo)}` : '')
  const titles = useList(repo && author && !authors.failed
    ? `${API_URL}/titles?repo=${encodeURIComponent(repo)}&author=${encodeURIComponent(author)}`
    : '')

  const ready = repo && author.trim() && title.trim()

  // an old result must not stay on screen after an input changes
  const change = setter => event => {
    setter(event.target.value)
    setResult(null)
    setError('')
  }

  const changeRepo = event => {
    change(setRepo)(event)
    setAuthor('')
    setTitle('')
  }

  const changeAuthor = event => {
    change(setAuthor)(event)
    setTitle('')
  }

  const handlePredict = async event => {
    event.preventDefault()
    if (!ready) return
    setLoading(true)
    setResult(null)
    setError('')

    try {
      const response = await fetch(`${API_URL}/predict`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ repo, author: author.trim(), title: title.trim() })
      })
      const data = await response.json()
      if (!response.ok) throw new Error(data.error || 'Prediction failed.')
      setResult(data)
    } catch (err) {
      setError(err.message || 'Something went wrong.')
    } finally {
      setLoading(false)
    }
  }

  return (
    <div className="layout">
      <header className="header">
        <div className="header-brand">
          <div className="brand-icon"><GitBranch size={21} /></div>
          <span>PR<span>Predictor</span></span>
        </div>
        <div className="header-right">
          <button
            className="theme-toggle"
            type="button"
            aria-label="Toggle theme"
            onClick={() => setTheme(theme === 'light' ? 'dark' : 'light')}
          >
            {theme === 'light' ? <Moon size={19} /> : <Sun size={19} />}
          </button>
        </div>
      </header>

      <main className="main">
        <div className="content">
          <div className="page-heading">
            <div>
              <div className="page-eyebrow">ANALYSIS</div>
              <h1>PR Resolution Time Predictor</h1>
            </div>
            <div className="heading-icon"><GitPullRequest size={25} /></div>
          </div>

          <div className="kpi-row kpi-four">
            <Kpi label="Repositories" value={repos.length} note="Available for analysis" Icon={GitBranch} />
            <Kpi label="Selected repository" value={repo || '—'} note="Current selection" Icon={GitBranch} />
            <Kpi label="Author" value={author || '—'} note="Contributor" Icon={Activity} />
            <Kpi label="Prediction models" value={repos.length ? 'Ready' : '—'}
              note="Random Forest and PyTorch" Icon={BrainCircuit} />
          </div>

          <div className="row row-full">
            <section className="card predictor-card">
              <div className="section-heading">
                <div>
                  <span className="section-eyebrow">PREDICTION WORKSPACE</span>
                  <h2>Analyze a pull request</h2>
                  <p>Choose a repository, then an author and one of their PRs.</p>
                </div>
                <div className="section-icon"><BrainCircuit size={22} /></div>
              </div>

              <form onSubmit={handlePredict}>
                <div className="form-grid">
                  <div className="form-group">
                    <label htmlFor="repo"><span className="field-number">01</span>Repository</label>
                    <div className="select-wrapper">
                      <GitBranch size={17} className="select-icon" />
                      <select id="repo" value={repo} onChange={changeRepo}>
                        <option value="">Select repository</option>
                        {repos.map(name => <option key={name} value={name}>{name}</option>)}
                      </select>
                      <ChevronDown size={17} className="select-arrow" />
                    </div>
                    <small className="field-hint">{repos.length} repositories available</small>
                  </div>

                  <div className="form-group">
                    <label htmlFor="author"><span className="field-number">02</span>Author</label>
                    <div className="select-wrapper">
                      <span className="author-symbol">@</span>
                      {authors.failed ? (
                        <input id="author" value={author} onChange={changeAuthor}
                          placeholder="GitHub username" />
                      ) : (
                        <>
                          <select id="author" value={author} onChange={changeAuthor}
                            disabled={!repo || authors.loading}>
                            <option value="">
                              {authors.loading ? 'Loading authors...'
                                : repo ? 'Select author' : 'Select a repository first'}
                            </option>
                            {authors.items.map(name => <option key={name} value={name}>{name}</option>)}
                          </select>
                          <ChevronDown size={17} className="select-arrow" />
                        </>
                      )}
                    </div>
                    <small className="field-hint">The person opening the PR</small>
                  </div>

                  <div className="form-group full-field">
                    <label htmlFor="title"><span className="field-number">03</span>PR title</label>
                    <div className="select-wrapper">
                      <Type size={17} className="select-icon" />
                      {authors.failed || titles.failed ? (
                        <input id="title" value={title} onChange={change(setTitle)}
                          placeholder="For example: fix: typo in docs" />
                      ) : (
                        <>
                          <select id="title" value={title} onChange={change(setTitle)}
                            disabled={!author || titles.loading || !titles.items.length}>
                            <option value="">
                              {!author ? 'Select an author first'
                                : titles.loading ? 'Loading PRs...'
                                : titles.items.length ? 'Select PR title' : 'No PRs'}
                            </option>
                            {titles.items.map(name => <option key={name} value={name}>{name}</option>)}
                          </select>
                          <ChevronDown size={17} className="select-arrow" />
                        </>
                      )}
                    </div>
                    <small className="field-hint">The prediction treats the PR as opened now.</small>
                  </div>
                </div>

                {error && (
                  <div className="error-message"><AlertCircle size={17} />{error}</div>
                )}

                <div className="predict-action">
                  <div className="action-info">
                    <BrainCircuit size={18} />
                    <span>
                      {loading ? 'Analyzing pull request...'
                        : ready ? 'Ready to analyze' : 'Fill all three fields to continue'}
                    </span>
                  </div>
                  <button className="predict-button" type="submit" disabled={!ready || loading}>
                    {loading ? 'Predicting...' : 'Predict'}
                    <GitPullRequest size={17} />
                  </button>
                </div>
              </form>

              {result && (
                <div className="prediction-result">
                  <div className="result-heading">
                    <div className="result-heading-left">
                      <div className="result-icon"><CheckCircle2 size={19} /></div>
                      <h3>Prediction Result</h3>
                    </div>
                    <span className="result-tag">MODEL OUTPUT</span>
                  </div>

                  <div className="probability-card">
                    <div className="probability-top">
                      <span>Merge probability (Project 2)</span>
                      <GitPullRequest size={17} />
                    </div>
                    <strong>{percent(result.project2_merge_probability)}</strong>
                    <Bar value={result.project2_merge_probability} />
                  </div>

                  <div className="result-probabilities time-results">
                    <TimeCard title="Time to merge" values={result.merge} />
                    <TimeCard title="Time to close without merge" values={result.close} />
                  </div>
                </div>
              )}
            </section>
          </div>

          <footer className="content-footer">
            <span>PR PREDICTOR BY <span className="grp-name">WAVEMINDS</span></span>
          </footer>
        </div>
      </main>
    </div>
  )
}

export default App