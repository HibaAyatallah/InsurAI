import { Fragment, useCallback, useEffect, useRef, useState, type FormEvent } from 'react'
import { Activity, AlertCircle, AlertTriangle, ArrowRight, BarChart3, CarFront, Check, CheckCircle2, ChevronRight, ClipboardCheck, Clock3, FileText, FileUp, FolderOpen, Gauge, LogOut, Menu, Pencil, Plus, Search, Settings, ShieldCheck, Sparkles, Upload, X, XCircle } from 'lucide-react'

const API = (import.meta.env.VITE_API_URL?.trim() || 'http://127.0.0.1:8000').replace(/\/$/, '') + '/api/v1'
type User = { id: number; full_name: string; email: string }
type Token = { access_token: string; user: User }
type Vehicle = { make?: string; model?: string; registration?: string }
type Document = { id: number; filename: string; content_type: string; document_type: string; extraction_status: string; file_size: number; uploaded_at?: string }
type Claim = { id: number; reference: string; title: string; insured_name: string | null; description: string; status: string; accident_date?: string; location?: string; estimated_amount?: number; vehicles: Vehicle[]; documents: Document[] }
type ReportAnalysis = {
  decision?: string
  description_analysis?: { dates: string[]; accident_dates?: string[]; invoice_dates?: string[]; event_mentions: string[]; amounts: { value: number; currency: string }[]; references: string[]; inconsistencies: { type: string; message: string }[]; limitations?: string }
  findings?: { type: string; label?: string; message?: string }[]
  human_vision_reviews?: { image_analysis_id: number; detection_index: number; decision: string; original_prediction: VisionDetection; corrected_category?: string | null; description?: string | null; observation?: string | null; justification?: string | null; reviewer_id?: number | null; reviewer_name?: string | null; reviewed_at?: string | null }[]
}
type Report = { id: number; claim_id: number; summary: string; recommendations?: string; evidence?: { kind?: string; source?: string; page?: number; excerpt?: string }[]; analysis?: ReportAnalysis | null; created_at: string }
type Summary = { total_claims: number; open_claims: number; documents_total: number; damages_total: number; claims_by_status: Record<string, number> }
type RagDocument = { document_id: string; filename: string; origin: 'local_corpus' | 'user_upload'; status: string; page_count: number; chunk_count: number; created_at: string }
type RagPassage = { citation?: string; source: string; page: number; excerpt: string; score: number; lexical_rank?: number; vector_rank?: number; section?: string; passage_type?: string; exclusion_scope?: 'general' | 'specific' | null }
type RagResult = { status: string; method: string; embedding_model?: string; score_type?: string; source_filter?: string | null; page_filter?: number | null; answer?: string; generation?: string; citation_validation?: string; results: RagPassage[]; citations?: RagPassage[]; message?: string; notice?: string }
type VisionDetection = { class_id: number; class_name: string; damage_type: string; label_fr?: string; confidence: number; bbox_xyxy: [number, number, number, number] }
type VisionReview = { detection_index: number; decision: 'pending' | 'confirmed' | 'corrected' | 'rejected'; corrected_category?: string | null; description?: string | null; observation?: string | null; justification?: string | null; reviewer_id?: number | null; reviewer_name?: string | null; reviewed_at?: string | null; history: { id: number; decision: string; corrected_category?: string | null; description?: string | null; observation?: string | null; justification?: string | null; reviewer_id?: number | null; reviewer_name?: string | null; created_at: string }[] }
type ReviewModal = { documentId: number; analysisId: number; detectionIndex: number; decision: 'corrected' | 'rejected' }
type VisionResult = { id: number; document_id: number; analysis_type: string; model_name: string; created_at: string; reviews: VisionReview[]; review_summary: { status: string; total: number; pending: number; confirmed: number; corrected: number; rejected: number }; results: { model_task: string; image_size: { width: number; height: number } | null; vehicle_detection_available: boolean; damage_model_available: boolean; vehicle_detections: { class_name: string; confidence: number }[]; damage_detections: VisionDetection[]; detection_count: number; warning: string; note: string } }
const VISION_WARNING = "Modèle expérimental : ne pas utiliser pour une décision d'indemnisation ni comme évaluation fiable. Le score affiché est une confiance du modèle, pas une probabilité de dommage réel. L'absence de détection ne signifie pas l'absence de dommage."
type Page = 'Dashboard' | 'Sinistres' | 'Documents' | 'Analyses' | 'Assistant' | 'Paramètres'

function formatExtractionStatus(status: string) {
  const labels: Record<string, string> = { pending: 'En attente', queued: 'En attente', processing: 'En cours', completed: 'Terminé', extracted: 'Extrait', failed: 'Échec', error: 'Erreur', unsupported: 'Non pris en charge', unavailable: 'Indisponible', needs_ocr: 'OCR requis', empty: 'Aucun texte trouvé', skipped: 'Ignoré', partial: 'Partiel' }
  return labels[status.toLowerCase()] || status.replace(/[_-]+/g, ' ')
}

function formatDocumentType(type: string) {
  const labels: Record<string, string> = { other: 'Autre pièce', accident_report: 'Constat', policy: 'Contrat', vehicle_registration: 'Carte grise', invoice: 'Facture', photo: 'Photo' }
  return labels[type] || type.replace(/[_-]+/g, ' ')
}

async function request<T>(path: string, token: string, init: RequestInit = {}): Promise<T> {
  const response = await fetch(`${API}${path}`, { ...init, headers: { ...(init.body instanceof FormData ? {} : { 'Content-Type': 'application/json' }), ...(token ? { Authorization: `Bearer ${token}` } : {}), ...init.headers } })
  if (!response.ok) { const body = await response.json().catch(() => ({})); throw new Error(body.detail || `Erreur API (${response.status})`) }
  if (response.status === 204) return undefined as T
  return response.json()
}

export default function App() {
  const [token, setToken] = useState(() => localStorage.getItem('insurai_token') || '')
  const [user, setUser] = useState<User | null>(null)
  const [page, setPage] = useState<Page>('Dashboard')
  const [claims, setClaims] = useState<Claim[]>([])
  const [documents, setDocuments] = useState<(Document & { claim_reference: string; claim_title: string; claim_id: number })[]>([])
  const [reports, setReports] = useState<Report[]>([])
  const [summary, setSummary] = useState<Summary | null>(null)
  const [health, setHealth] = useState(false)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const [notice, setNotice] = useState('')
  const [query, setQuery] = useState('')
  const [authMode, setAuthMode] = useState<'login' | 'register'>('login')
  const [modal, setModal] = useState(false)
  const [mobileNav, setMobileNav] = useState(false)
  const [ragQuery, setRagQuery] = useState('')
  const [ragResult, setRagResult] = useState<RagResult | null>(null)
  const [ragDocuments, setRagDocuments] = useState<RagDocument[]>([])
  const [ragLoading, setRagLoading] = useState(false)
  const [visionResults, setVisionResults] = useState<Record<number, VisionResult>>({})
  const [reviewModal, setReviewModal] = useState<ReviewModal | null>(null)
  const [imagePreviews, setImagePreviews] = useState<Record<number, string>>({})
  const previewUrls = useRef(new Set<string>())
  const [uploadTypes, setUploadTypes] = useState<Record<number, string>>({})

  const load = useCallback(async () => {
    if (!token) return
    setError('')
    try {
      const [me, c, s, d, r] = await Promise.all([
        request<User>('/auth/me', token), request<Claim[]>('/claims?limit=100', token),
        request<Summary>('/analytics/summary', token), request<(Document & { claim_reference: string; claim_title: string; claim_id: number })[]>('/documents?limit=200', token),
        request<Report[]>('/reports?limit=100', token),
      ])
      setUser(me); setClaims(c); setSummary(s); setDocuments(d); setReports(r)
    } catch (e) { setError(e instanceof Error ? e.message : 'Erreur de chargement'); if (/401|token|authentification/i.test(e instanceof Error ? e.message : '')) signOut() }
  }, [token])
  useEffect(() => { fetch(`${API}/health`).then(r => setHealth(r.ok)).catch(() => setHealth(false)) }, [])
  useEffect(() => { void load() }, [load])
  useEffect(() => () => { previewUrls.current.forEach(URL.revokeObjectURL); previewUrls.current.clear() }, [])

  function signOut() { previewUrls.current.forEach(URL.revokeObjectURL); previewUrls.current.clear(); setImagePreviews({}); setVisionResults({}); localStorage.removeItem('insurai_token'); setToken(''); setUser(null); setClaims([]); setDocuments([]); setReports([]); setSummary(null); setError('') }
  async function authenticate(e: FormEvent<HTMLFormElement>) {
    e.preventDefault(); const fd = new FormData(e.currentTarget); setBusy(true); setError('')
    const data = Object.fromEntries(fd.entries())
    try {
      const result = await request<Token>(authMode === 'login' ? '/auth/login' : '/auth/register', '', { method: 'POST', body: JSON.stringify(data) })
      localStorage.setItem('insurai_token', result.access_token); setUser(result.user); setToken(result.access_token)
    } catch (err) { setError(err instanceof Error ? err.message : 'Authentification impossible') } finally { setBusy(false) }
  }
  async function createClaim(e: FormEvent<HTMLFormElement>) {
    e.preventDefault(); const fd = new FormData(e.currentTarget); const payload = { title: fd.get('title'), insured_name: fd.get('insured_name'), description: fd.get('description'), accident_date: fd.get('accident_date') || null, location: fd.get('location') || null, vehicle: { make: fd.get('make') || null, model: fd.get('model') || null, registration: fd.get('registration') || null } }
    setBusy(true); setError(''); try { await request('/claims', token, { method: 'POST', body: JSON.stringify(payload) }); setModal(false); setNotice('Dossier créé.'); await load() } catch (err) { setError(err instanceof Error ? err.message : 'Création impossible') } finally { setBusy(false) }
  }
  async function upload(claimId: number, file: File, type: string) {
    const form = new FormData(); form.append('file', file); form.append('document_type', type)
    setBusy(true); setError(''); try { await request(`/claims/${claimId}/documents`, token, { method: 'POST', body: form }); setNotice('Fichier ajouté au dossier.'); await load() } catch (err) { setError(err instanceof Error ? err.message : 'Upload impossible') } finally { setBusy(false) }
  }
  async function extract(id: number) {
    setBusy(true); setError(''); try { const result = await request<{ text?: string; extraction_status: string }>(`/documents/${id}/extract`, token, { method: 'POST' }); setExtracted(current => ({ ...current, [id]: result.text || '' })); setNotice(`Extraction : ${formatExtractionStatus(result.extraction_status)}`); await load() } catch (err) { setError(err instanceof Error ? err.message : 'Extraction indisponible') } finally { setBusy(false) }
  }
  const [extracted, setExtracted] = useState<Record<number, string>>({})
  async function viewExtraction(id: number) { try { const result = await request<{ text: string | null }>(`/documents/${id}/extraction`, token); setExtracted(current => ({ ...current, [id]: result.text || '' })) } catch (err) { setError(err instanceof Error ? err.message : 'Résultat indisponible') } }
  async function analyzeImage(id: number) {
    setBusy(true); setError('')
    try { const result = await request<VisionResult>(`/documents/${id}/analyze-image`, token, { method: 'POST' }); const rows = await request<VisionResult[]>(`/documents/${id}/image-analyses`, token); setVisionResults(current => ({ ...current, [id]: rows.find(row => row.id === result.id) || result })); setNotice('Analyse visuelle expérimentale enregistrée sur le dossier. Vérification humaine requise.') }
    catch (err) { setError(err instanceof Error ? err.message : 'Analyse visuelle indisponible') }
    finally { setBusy(false) }
  }
  async function saveVisionDecision(documentId: number, analysisId: number, detectionIndex: number, payload: { decision: 'confirmed' | 'corrected' | 'rejected'; corrected_category?: string; description?: string; observation?: string; justification?: string }) {
    setBusy(true); setError('')
    try {
      await request(`/documents/${documentId}/image-analyses/${analysisId}/detections/${detectionIndex}/review`, token, { method: 'POST', body: JSON.stringify(payload) })
      const rows = await request<VisionResult[]>(`/documents/${documentId}/image-analyses`, token)
      const latest = rows.find(row => row.id === analysisId)
      if (latest) setVisionResults(current => ({ ...current, [documentId]: latest }))
      setReviewModal(null); setNotice(payload.decision === 'confirmed' ? 'Détection confirmée et enregistrée.' : payload.decision === 'corrected' ? 'Correction enregistrée avec sa justification.' : 'Détection rejetée et motif enregistré.')
    } catch (err) { setError(err instanceof Error ? err.message : 'Enregistrement de la validation impossible') }
    finally { setBusy(false) }
  }
  function submitVisionReview(e: FormEvent<HTMLFormElement>) {
    e.preventDefault()
    if (!reviewModal) return
    const data = Object.fromEntries(new FormData(e.currentTarget).entries())
    void saveVisionDecision(reviewModal.documentId, reviewModal.analysisId, reviewModal.detectionIndex, {
      decision: reviewModal.decision,
      ...(reviewModal.decision === 'corrected' ? { corrected_category: String(data.corrected_category || '') } : {}),
      description: String(data.description || ''), observation: String(data.observation || ''), justification: String(data.justification || ''),
    })
  }
  async function analyze(id: number) {
    setBusy(true); setError(''); try { await request(`/claims/${id}/analyze`, token, { method: 'POST' }); setPage('Analyses'); await load(); setNotice('Rapport d’aide à la revue généré. Les recommandations restent à valider par un gestionnaire.') } catch (err) { setError(err instanceof Error ? err.message : 'Analyse impossible') } finally { setBusy(false) }
  }
  async function updateStatus(id: number, status: string) {
    setBusy(true); setError(''); try { await request(`/claims/${id}`, token, { method: 'PATCH', body: JSON.stringify({ status }) }); setNotice('Statut du dossier mis à jour.'); await load() } catch (err) { setError(err instanceof Error ? err.message : 'Mise à jour impossible') } finally { setBusy(false) }
  }
  async function refreshRagDocuments() {
    setRagLoading(true)
    try { setRagDocuments(await request<RagDocument[]>('/rag/documents', token)) }
    catch (err) { setError(err instanceof Error ? err.message : 'Index documentaire indisponible') }
    finally { setRagLoading(false) }
  }
  async function indexLocalPolicies() {
    setBusy(true); setError(''); setNotice('Indexation des contrats locaux…')
    try { const form = new FormData(); const result = await request<{ local: { indexed: number; skipped: number; errors: { file: string; message: string }[] } }>('/rag/ingest?include_local=true', token, { method: 'POST', body: form }); await refreshRagDocuments(); setNotice(`${result.local.indexed} nouveau(x) document(s) indexé(s), ${result.local.skipped} déjà à jour.`); if (result.local.errors.length) setError(result.local.errors.map(x => `${x.file}: ${x.message}`).join(' · ')) }
    catch (err) { setError(err instanceof Error ? err.message : 'Indexation impossible'); setNotice('') }
    finally { setBusy(false) }
  }
  async function uploadRagPolicy(file: File) {
    const form = new FormData(); form.append('file', file)
    setBusy(true); setError(''); setNotice('Indexation du PDF…')
    try { const result = await request<{ uploaded: RagDocument }>('/rag/ingest?include_local=false', token, { method: 'POST', body: form }); await refreshRagDocuments(); setNotice(result.uploaded.status === 'partial' ? 'PDF indexé partiellement; certaines pages sont restées sans texte exploitable.' : 'PDF indexé avec ses pages et ses citations.') }
    catch (err) { setError(err instanceof Error ? err.message : 'Importation impossible'); setNotice('') }
    finally { setBusy(false) }
  }
  async function removeRagDocument(id: string) {
    setBusy(true); setError('')
    try { await request(`/rag/documents/${id}`, token, { method: 'DELETE' }); await refreshRagDocuments(); setNotice('Document et vecteurs supprimés de votre index.') }
    catch (err) { setError(err instanceof Error ? err.message : 'Suppression impossible') }
    finally { setBusy(false) }
  }
  async function searchPolicies(e: FormEvent<HTMLFormElement>) {
    e.preventDefault(); setBusy(true); setError(''); setRagResult(null)
    try { setRagResult(await request<RagResult>('/rag/query', token, { method: 'POST', body: JSON.stringify({ query: ragQuery }) })) }
    catch (err) { setError(err instanceof Error ? err.message : 'Réponse documentaire indisponible') } finally { setBusy(false) }
  }
  useEffect(() => { if (token && page === 'Assistant') void refreshRagDocuments() }, [token, page])
  useEffect(() => {
    if (!token || page !== 'Documents') return
    const images = documents.filter(d => d.content_type.startsWith('image/'))
    void Promise.all(images.map(async d => {
      try {
        const rows = await request<VisionResult[]>(`/documents/${d.id}/image-analyses`, token)
        return rows[0] ? [d.id, rows[0]] as const : null
      } catch { return null }
    })).then(rows => setVisionResults(current => {
      const next = { ...current }
      rows.forEach(row => { if (row) next[row[0]] = row[1] })
      return next
    }))
  }, [token, page, documents])
  useEffect(() => {
    if (!token || page !== 'Documents') return
    let cancelled = false
    const pending = documents.filter(d => d.content_type.startsWith('image/') && visionResults[d.id] && !imagePreviews[d.id])
    if (!pending.length) return
    void Promise.all(pending.map(async d => {
      const response = await fetch(`${API}/documents/${d.id}/download`, { headers: { Authorization: `Bearer ${token}` } })
      if (!response.ok) throw new Error('Aperçu de l’image indisponible')
      const url = URL.createObjectURL(await response.blob())
      if (cancelled) { URL.revokeObjectURL(url); return null }
      previewUrls.current.add(url)
      return [d.id, url] as const
    })).then(rows => {
      if (cancelled || !rows.length) return
      setImagePreviews(current => {
        const next = { ...current }
        rows.forEach(row => { if (row) next[row[0]] = row[1] })
        return next
      })
    }).catch(err => { if (!cancelled) setError(err instanceof Error ? err.message : 'Aperçu de l’image indisponible') })
    return () => { cancelled = true }
  }, [token, page, documents, visionResults, imagePreviews])
  async function download(id: number, filename: string) {
    try { const response = await fetch(`${API}/documents/${id}/download`, { headers: { Authorization: `Bearer ${token}` } }); if (!response.ok) throw new Error('Téléchargement impossible'); const blob = await response.blob(); const url = URL.createObjectURL(blob); const a = Object.assign(document.createElement('a'), { href: url, download: filename }); a.click(); URL.revokeObjectURL(url) } catch (e) { setError(e instanceof Error ? e.message : 'Téléchargement impossible') }
  }
  if (!token || !user) return <Auth mode={authMode} setMode={setAuthMode} submit={authenticate} busy={busy} error={error} />

  const nav: { name: Page; icon: typeof Gauge }[] = [
    { name: 'Dashboard', icon: Gauge }, { name: 'Sinistres', icon: CarFront },
    { name: 'Documents', icon: FileText }, { name: 'Analyses', icon: BarChart3 },
    { name: 'Assistant', icon: Activity }, { name: 'Paramètres', icon: Settings },
  ]
  const filteredClaims = claims.filter(c => `${c.reference} ${c.title} ${c.insured_name || ''}`.toLowerCase().includes(query.toLowerCase()))
  const statusEntries = Object.entries(summary?.claims_by_status || {}).filter(([, count]) => count > 0)
  const statusTotal = statusEntries.reduce((total, [, count]) => total + count, 0)
  let segmentStart = 0
  const statusGradient = statusEntries.map(([status, count]) => {
    const end = segmentStart + (statusTotal ? count / statusTotal * 100 : 0)
    const segment = `${statusColor(status)} ${segmentStart}% ${end}%`
    segmentStart = end
    return segment
  }).join(', ')
  const activities = [
    ...documents.filter(d => d.uploaded_at).map(d => ({ date: d.uploaded_at!, title: 'Document reçu', detail: `${d.filename} · ${d.claim_reference}`, icon: FileText })),
    ...reports.map(r => ({ date: r.created_at, title: 'Rapport d’aide à la revue généré', detail: `Dossier #${r.claim_id}`, icon: Activity })),
  ].filter(item => !Number.isNaN(new Date(item.date).getTime())).sort((a, b) => new Date(b.date).getTime() - new Date(a.date).getTime()).slice(0, 4)
  const title = page === 'Dashboard' ? 'Vue d’ensemble' : page
  const firstName = user.full_name.trim().split(/\s+/)[0]
  return <div className="app-shell">
    {mobileNav && <button className="scrim" onClick={() => setMobileNav(false)} aria-label="Fermer la navigation" />}
    <aside className={`sidebar ${mobileNav ? 'sidebar-open' : ''}`}>
      <div className="brand"><span className="brand-icon"><ShieldCheck size={20} /></span><span>Insur<span className="brand-ai">AI</span></span></div>
      <div className="workspace"><div className="workspace-avatar">IA</div><div><b>Espace de travail</b><small>Gestion des sinistres</small></div></div>
      <div className="nav-caption">ESPACE DE TRAVAIL</div>
      <nav aria-label="Navigation principale">{nav.map(item => <button key={item.name} className={`nav-link ${page === item.name ? 'active' : ''}`} aria-current={page === item.name ? 'page' : undefined} onClick={() => { setPage(item.name); setMobileNav(false) }}><item.icon size={18} strokeWidth={1.8} /><span>{item.name}</span>{item.name === 'Sinistres' && claims.length > 0 && <i>{claims.length}</i>}</button>)}</nav>
      <div className="sidebar-bottom"><div className="sidebar-note"><div className="sidebar-note-icon"><ShieldCheck size={17} /></div><b>Une aide à la décision</b><p>L’IA prépare la revue du dossier. La décision reste entre les mains du gestionnaire.</p></div><div className="profile"><div className="profile-avatar">{firstName.slice(0, 1).toUpperCase()}</div><div className="profile-copy"><b>{user.full_name}</b><small>{user.email}</small></div><button className="icon-button logout-button" onClick={signOut} title="Déconnexion" aria-label="Se déconnecter"><LogOut size={17} /></button></div></div>
    </aside>
    <main className="main-area">
      <header className="topbar"><button className="icon-button mobile-menu" onClick={() => setMobileNav(true)} aria-label="Ouvrir la navigation"><Menu size={19} /></button><div className="crumb"><span>InsurAI</span><span className="crumb-separator">/</span><b>{title}</b></div><div className="top-actions"><div className={`api-indicator ${health ? 'online' : 'offline'}`} role="status"><span />API {health ? 'connectée' : 'indisponible'}</div><div className="top-avatar" title={user.full_name}>{firstName.slice(0, 1).toUpperCase()}</div></div></header>
      <section className="content">
        <div className={`welcome-row ${page === 'Dashboard' ? 'welcome-dashboard' : ''}`}><div className="welcome-copy"><div className="eyebrow"><span className="eyebrow-dot" />ESPACE DE GESTION</div><h1>{page === 'Dashboard' ? `Bonjour ${firstName}` : title}</h1><p>{page === 'Dashboard' ? 'Suivez, analysez et gérez vos dossiers avec l’aide de l’intelligence artificielle.' : page === 'Analyses' ? 'Retrouvez les rapports générés et les éléments qui restent à valider.' : page === 'Assistant' ? 'Interrogez les contrats indexés et consultez les passages qui fondent chaque réponse.' : 'Consultez et gérez les informations enregistrées dans votre espace.'}</p></div>{page === 'Dashboard' && <div className="hero-art" aria-hidden="true"><div className="hero-orbit hero-orbit-one" /><div className="hero-orbit hero-orbit-two" /><div className="hero-shield"><ShieldCheck size={49} strokeWidth={1.5} /></div></div>}<button className="primary-button welcome-action" onClick={() => setModal(true)}><Plus size={17} /> Nouveau sinistre</button></div>
        {error && <Notice text={error} dismiss={() => setError('')} danger />}{notice && <Notice text={notice} dismiss={() => setNotice('')} />}
        {page === 'Dashboard' && <div className="dashboard-content">
          <div className="stats-grid"><Stat icon={CarFront} label="Sinistres enregistrés" value={summary?.total_claims ?? '—'} /><Stat icon={FolderOpen} label="Dossiers à suivre" value={summary?.open_claims ?? '—'} /><Stat icon={FileText} label="Documents reçus" value={summary?.documents_total ?? '—'} /><Stat icon={AlertCircle} label="Dommages détectés" value={summary?.damages_total ?? '—'} /></div>
          <div className="dashboard-grid dashboard-middle">
            <section className="panel status-panel"><div className="panel-heading"><div className="heading-with-icon"><span className="heading-icon"><BarChart3 size={19} /></span><div><h2>État des dossiers</h2><p>Répartition selon le statut enregistré</p></div></div></div>
              {statusTotal ? <div className="status-overview"><div className="status-donut" style={{ background: `conic-gradient(${statusGradient})` }} role="img" aria-label={`Répartition de ${statusTotal} dossiers selon leur statut`}><div className="donut-center"><b>{statusTotal}</b><span>{statusTotal > 1 ? 'dossiers' : 'dossier'}<br />au total</span></div></div><div className="status-breakdown">{statusEntries.map(([status, count]) => { const percent = Math.round(count / statusTotal * 100); return <div className="status-row" key={status}><span className={`status-dot status-dot-${status}`} /><div className="status-label"><b>{statusLabel(status)}</b><small>{count} {count > 1 ? 'dossiers' : 'dossier'}</small></div><div className="bar"><i className={`bar-${status}`} style={{ width: `${percent}%` }} /></div><span className="status-percent">{percent} %</span></div> })}</div></div> : <Empty text="Aucun dossier enregistré pour le moment." />}
            </section>
            <section className="panel ai-panel"><div className="panel-heading"><div className="heading-with-icon"><span className="heading-icon ai-heading-icon"><Sparkles size={20} /></span><div><h2>Analyse assistée par IA</h2><p>Des éléments utiles à la revue humaine.</p></div></div><span className="tag">INSURAI</span></div><div className="ai-insight-list"><button className="ai-insight" onClick={() => setPage('Sinistres')}><span className="insight-icon"><FolderOpen size={18} /></span><span><b>{summary?.open_claims ?? 0} dossier(s) ouvert(s)</b><small>Consulter les dossiers à suivre.</small></span><ChevronRight size={17} /></button><button className="ai-insight" onClick={() => setPage('Analyses')}><span className="insight-icon"><FileText size={18} /></span><span><b>{reports.length} rapport(s) d’aide à la revue</b><small>Recommandations soumises à validation humaine.</small></span><ChevronRight size={17} /></button><button className="ai-insight" onClick={() => setPage('Documents')}><span className="insight-icon"><ShieldCheck size={18} /></span><span><b>{summary?.damages_total ?? 0} dommage(s) détecté(s)</b><small>Les résultats visuels restent expérimentaux.</small></span><ChevronRight size={17} /></button></div></section>
          </div>
          <div className="dashboard-grid dashboard-lower">
            <section className="panel activity-panel"><div className="panel-heading"><div className="heading-with-icon"><span className="heading-icon"><Clock3 size={19} /></span><div><h2>Activité récente</h2><p>Événements datés issus de vos dossiers.</p></div></div><button className="text-button" onClick={() => setPage('Analyses')}>Voir les rapports <ArrowRight size={15} /></button></div>{activities.length ? <div className="activity-list">{activities.map((item, index) => <div className="activity-item" key={`${item.title}-${item.date}-${index}`}><span className="activity-icon"><item.icon size={17} /></span><div className="activity-copy"><b>{item.title}</b><small>{item.detail}</small></div><time dateTime={item.date}>{new Date(item.date).toLocaleDateString('fr-FR', { day: 'numeric', month: 'short' })}</time></div>)}</div> : <Empty text="Les documents reçus et rapports générés apparaîtront ici." />}</section>
            <section className="panel quick-panel"><div className="panel-heading"><div className="heading-with-icon"><span className="heading-icon"><Activity size={19} /></span><div><h2>Actions rapides</h2><p>Accédez aux principaux parcours.</p></div></div></div><div className="quick-actions"><button className="quick-action" onClick={() => setModal(true)}><span><Plus size={21} /></span><b>Nouveau sinistre</b><small>Créer un dossier</small></button><button className="quick-action" onClick={() => setPage('Sinistres')}><span><FileUp size={21} /></span><b>Importer des documents</b><small>Choisir un dossier</small></button><button className="quick-action" onClick={() => setPage('Sinistres')}><span><BarChart3 size={21} /></span><b>Lancer une analyse</b><small>Depuis un dossier</small></button><button className="quick-action" onClick={() => setPage('Assistant')}><span><Sparkles size={21} /></span><b>Questionner l’IA</b><small>Interroger les contrats</small></button></div></section>
          </div>
          <p className="human-review-note"><ShieldCheck size={15} /> Les analyses assistent le gestionnaire et ne prennent aucune décision d’indemnisation.</p>
        </div>}
        {page === 'Sinistres' && <section className="panel claims-panel"><div className="claims-heading"><div><h2>Dossiers de sinistre <span className="count">{claims.length}</span></h2><p>Liste des dossiers associés à votre compte</p></div><label className="search-box"><Search size={15} /><input value={query} onChange={e => setQuery(e.target.value)} placeholder="Rechercher un dossier…" /></label></div><div className="table-wrap"><table><thead><tr><th>RÉFÉRENCE</th><th>ASSURÉ</th><th>DOSSIER</th><th>VÉHICULE</th><th>STATUT</th><th>PIÈCES</th><th>ACTIONS</th></tr></thead><tbody>{filteredClaims.map(c => <tr key={c.id}><td className="ref">{c.reference}</td><td>{c.insured_name || '—'}</td><td><b>{c.title}</b><small className="sub-cell">{c.accident_date ? new Date(c.accident_date).toLocaleDateString('fr-FR') : c.location || 'Date non renseignée'}</small></td><td>{c.vehicles[0] ? `${c.vehicles[0].make || ''} ${c.vehicles[0].model || ''}` : '—'}</td><td><select aria-label={`Statut ${c.reference}`} className="status-select" value={c.status} disabled={busy} onChange={e => void updateStatus(c.id, e.target.value)}><option value="open">Ouvert</option><option value="under_review">En revue</option><option value="approved">Approuvé</option><option value="rejected">Refusé</option><option value="closed">Clôturé</option></select></td><td>{c.documents.length}</td><td><div className="action-stack"><select aria-label={`Type de document ${c.reference}`} className="upload-type" value={uploadTypes[c.id] || 'other'} onChange={e => setUploadTypes(current => ({ ...current, [c.id]: e.target.value }))}><option value="other">Autre pièce</option><option value="accident_report">Constat</option><option value="policy">Contrat</option><option value="vehicle_registration">Carte grise</option><option value="invoice">Facture</option><option value="photo">Photo</option></select><div className="action-row"><label className="small-action" title="Ajouter PDF ou image" aria-label={`Ajouter une pièce à ${c.reference}`}><Upload size={14} /><input type="file" accept="application/pdf,image/jpeg,image/png,image/webp" onChange={e => e.target.files?.[0] && void upload(c.id, e.target.files[0], e.target.files[0].type.startsWith('image/') ? 'photo' : (uploadTypes[c.id] || 'other'))} /></label><button className="small-action" disabled={busy} title="Générer une synthèse de revue" aria-label={`Analyser ${c.reference}`} onClick={() => void analyze(c.id)}><Activity size={14} /></button></div></div></td></tr>)}</tbody></table>{!filteredClaims.length && <Empty text={query ? 'Aucun résultat pour cette recherche.' : 'Créez un premier dossier pour commencer.'} />}</div></section>}
        {page === 'Documents' && <section className="panel claims-panel documents-panel"><div className="claims-heading"><div><h2>Documents et images</h2><p>Fichiers rattachés aux dossiers accessibles</p></div></div><div className="vision-warning" role="note"><b>Vision expérimentale</b><span>{VISION_WARNING}</span></div><div className="table-wrap"><table className="documents-table"><colgroup><col className="document-file-col" /><col className="document-claim-col" /><col className="document-type-col" /><col className="document-size-col" /><col className="document-status-col" /><col className="document-actions-col" /></colgroup><thead><tr><th>FICHIER</th><th>DOSSIER</th><th>TYPE</th><th>TAILLE</th><th>EXTRACTION</th><th>ACTIONS</th></tr></thead><tbody>{documents.map(d => <Fragment key={d.id}><tr className="document-row"><td className="document-name"><b title={d.filename}>{d.filename}</b>{extracted[d.id] !== undefined && <details className="extracted-text"><summary>Texte extrait</summary><pre>{extracted[d.id] || 'Aucun texte extrait.'}</pre></details>}</td><td className="document-claim">{d.claim_reference} · {d.claim_title}</td><td>{formatDocumentType(d.document_type)}</td><td>{(d.file_size / 1024).toFixed(0)} Ko</td><td><span className="status status-gray"><i />{formatExtractionStatus(d.extraction_status)}</span></td><td><div className="document-actions"><button className="small-action" onClick={() => void download(d.id, d.filename)} title="Télécharger le document" aria-label={`Télécharger ${d.filename}`}><FileText size={15} /></button><button className="small-action" disabled={busy} onClick={() => void extract(d.id)} title="Extraire le texte du document" aria-label={`Extraire le texte de ${d.filename}`}><Search size={15} /></button><button className="small-action" onClick={() => void viewExtraction(d.id)} title="Afficher le texte extrait" aria-label={`Lire l’extraction de ${d.filename}`}><Activity size={15} /></button>{d.content_type.startsWith('image/') && <button className="small-action" disabled={busy} onClick={() => void analyzeImage(d.id)} title="Lancer l’analyse visuelle expérimentale" aria-label={`Analyser l’image ${d.filename}`}><CarFront size={15} /></button>}</div></td></tr>{visionResults[d.id] && <tr className="document-analysis-row"><td colSpan={6}><VisionAnalysisPanel result={visionResults[d.id]} imageUrl={imagePreviews[d.id]} busy={busy} onConfirm={(analysisId, index) => void saveVisionDecision(d.id, analysisId, index, { decision: 'confirmed' })} onCorrect={(analysisId, index) => setReviewModal({ documentId: d.id, analysisId, detectionIndex: index, decision: 'corrected' })} onReject={(analysisId, index) => setReviewModal({ documentId: d.id, analysisId, detectionIndex: index, decision: 'rejected' })} /></td></tr>}</Fragment>)}</tbody></table>{!documents.length && <Empty text="Aucun document. Ajoutez des pièces depuis un dossier." />}</div></section>}
        {page === 'Analyses' && <div className="report-grid">{reports.map(r => <article className="panel report-card" key={r.id}><div className="panel-heading"><div><h2>Rapport · dossier #{r.claim_id}</h2><p>{new Date(r.created_at).toLocaleString('fr-FR')}</p></div><span className="tag">AIDE À LA REVUE</span></div><p className="report-summary">{r.summary}</p>{r.analysis && <ReportAnalysisPanel analysis={r.analysis} />}{r.recommendations && <div className="recommendations"><b>Prochaines étapes proposées</b><p>{r.recommendations}</p></div>}{r.evidence?.length ? <details><summary>Sources et éléments de preuve ({r.evidence.length})</summary>{r.evidence.map((e, i) => <blockquote key={i}><b>{e.kind === 'vision_model' ? 'Observation expérimentale' : e.kind === 'ocr_or_pdf_extraction' ? 'Extraction de document' : e.kind === 'contract_retrieval' ? 'Contrat cité' : 'Extrait documentaire'} · {e.source}{e.page ? ` · p. ${e.page}` : ''}</b><br />{e.excerpt}</blockquote>)}</details> : <p className="muted">Aucune source documentaire retrouvée dans ce rapport.</p>}<p className="muted">Synthèse automatisée d’aide à la revue — validation humaine requise.</p></article>)}{!reports.length && <section className="panel"><Empty text="Aucun rapport. Lancez une analyse depuis un dossier." /></section>}</div>}
        {page === 'Assistant' && <div className="rag-workspace">
          <section className="panel rag-documents"><div className="panel-heading"><div><h2>Documents indexés</h2><p>PDF locaux et documents ajoutés à votre compte</p></div><button className="secondary-button" disabled={busy || ragLoading} onClick={() => void indexLocalPolicies()}><FileText size={14} />Indexer les contrats locaux</button></div><label className="rag-upload">Importer un contrat PDF<input type="file" accept="application/pdf,.pdf" disabled={busy} onChange={e => { const file = e.target.files?.[0]; if (file) void uploadRagPolicy(file); e.currentTarget.value = '' }} /></label>{ragLoading && <p className="muted">Chargement de l’index…</p>}{!ragLoading && !ragDocuments.length && <Empty text="Aucun document indexé. Lancez l’indexation des contrats locaux ou importez un PDF." />}{!!ragDocuments.length && <div className="rag-document-list">{ragDocuments.map(doc => <div className="rag-document" key={doc.document_id}><FileText size={16} /><div><b>{doc.filename}</b><small>{doc.page_count} pages · {doc.chunk_count} passages · {doc.origin === 'local_corpus' ? 'Corpus local partagé' : 'Ajouté à votre compte'}</small></div>{doc.origin === 'user_upload' && <button className="small-action" disabled={busy} title="Supprimer ce document et ses vecteurs" onClick={() => void removeRagDocument(doc.document_id)}><X size={14} /></button>}</div>)}</div>}</section>
          <div className="assistant-layout"><section className="panel assistant-query-panel"><div className="ai-panel-top"><span className="ai-icon"><Activity size={18} /></span><span className="tag">RAG DOCUMENTAIRE</span></div><h2>Interroger les contrats</h2><p className="ai-description">Recherche hybride lexicale et vectorielle, suivie d’une réponse issue des passages récupérés. Chaque source conserve son fichier et sa page.</p><form className="assistant-form" onSubmit={searchPolicies}><label htmlFor="policy-query">Votre question</label><textarea id="policy-query" minLength={3} maxLength={1000} required value={ragQuery} onChange={e => setRagQuery(e.target.value)} placeholder="Ex. Quelle franchise s’applique au bris de glace ?" rows={3} /><button className="primary-button" disabled={busy || !ragDocuments.length}><Search size={15} />{busy ? 'Analyse documentaire…' : 'Répondre avec les sources'}</button></form></section>
            {ragResult && <section className="panel rag-response"><div className="panel-heading"><div><h2>Réponse documentaire</h2><p>Méthode : {ragResult.method}{ragResult.embedding_model ? ` · embeddings : ${ragResult.embedding_model}` : ''}{ragResult.page_filter ? ` · page demandée : ${ragResult.page_filter}` : ''}</p></div><span className="tag">{ragResult.status}</span></div><p className="rag-answer">{ragResult.answer || ragResult.message}</p><p className="muted">{ragResult.generation === 'extractive_fallback' ? 'Réponse extractive · extraits exacts des sources' : ragResult.generation === 'rejected_uncited_or_unsupported_response' ? 'Réponse générée rejetée · consultez les passages cités' : ragResult.generation === 'skipped_no_relevant_context' ? 'Génération ignorée · contexte pertinent insuffisant' : ragResult.citation_validation === 'safe_abstention' ? 'Le modèle s’est abstenu' : 'Réponse générée · affirmations validées'}</p>{ragResult.citation_validation && <p className="muted">Validation : {ragResult.citation_validation === 'safe_abstention' ? 'le modèle s’est abstenu sans avancer de fait.' : ragResult.citation_validation === 'partial_support_with_uncertain_claims' ? 'les affirmations justifiées sont citées; les autres sont isolées comme non confirmées.' : ragResult.citation_validation === 'no_supported_claims' ? 'aucune affirmation n’a été confirmée par les passages récupérés.' : ragResult.citation_validation === 'lexical_overlap_repaired' ? 'citations attribuées par recoupement lexical.' : 'citations vérifiées par recoupement lexical, nombres et négations; ce contrôle ne prouve pas à lui seul l’équivalence de sens.'}</p>}{(ragResult.citations?.length ? ragResult.citations : ragResult.results).map((r, i) => <blockquote className="retrieval-result" key={`${r.source}-${r.page}-${i}`}><b>{r.citation ? `[${r.citation}] ` : ''}{r.source} · page {r.page}{r.section ? ` · section ${r.section}` : ''}{r.exclusion_scope ? ` · exclusions ${r.exclusion_scope === 'general' ? 'générales' : 'propres à une garantie'}` : ''}{r.lexical_rank && r.vector_rank ? ` · rang BM25 ${r.lexical_rank}, rang vectoriel ${r.vector_rank}` : ''}</b><p>{r.excerpt}</p></blockquote>)}<p className="muted">{ragResult.notice || 'Aucune garantie n’est confirmée. Vérification humaine requise.'}</p></section>}
          </div>
        </div>}
        {page === 'Paramètres' && <section className="panel settings-panel"><span className="settings-icon"><Settings size={22} /></span><h2>Compte et service</h2><p>Connecté en tant que <b>{user.email}</b></p><p>État API : <b>{health ? 'connectée' : 'indisponible'}</b></p><p>Les documents sont stockés sur le serveur configuré. Les traitements OCR, recherche contractuelle et vision dépendent des ressources disponibles et n’inventent pas de résultats si un modèle manque.</p><button className="secondary-button" onClick={signOut}><LogOut size={15} /> Se déconnecter</button></section>}
        <footer><span>InsurAI</span><span className="footer-separator">·</span>Assistant de gestion des sinistres <span className="footer-right"><Check size={13} /> Données chargées depuis l’API</span></footer>
      </section>
    </main>
    {modal && <div className="modal-backdrop" onMouseDown={e => e.target === e.currentTarget && setModal(false)}><div className="modal" role="dialog" aria-modal="true" aria-labelledby="new-claim-title"><div className="modal-head"><div><h2 id="new-claim-title">Nouveau dossier</h2><p>Les champs marqués sont nécessaires à l’ouverture.</p></div><button className="icon-button" onClick={() => setModal(false)} aria-label="Fermer"><X size={17} /></button></div><form onSubmit={createClaim}><label>Titre du sinistre<input name="title" minLength={3} maxLength={180} required placeholder="Collision sur voie publique" /></label><label>Nom de l’assuré<input name="insured_name" minLength={2} required /></label><label>Description<textarea name="description" minLength={5} required rows={3} /></label><div className="form-grid"><label>Date de l’accident<input name="accident_date" type="datetime-local" /></label><label>Lieu<input name="location" /></label></div><div className="form-grid"><label>Marque<input name="make" /></label><label>Modèle<input name="model" /></label></div><label>Immatriculation<input name="registration" /></label><button className="primary-button modal-submit" disabled={busy}>{busy ? 'Enregistrement…' : 'Créer le dossier'}</button></form></div></div>}
    {reviewModal && <div className="modal-backdrop" onMouseDown={e => e.target === e.currentTarget && !busy && setReviewModal(null)}><div className="modal vision-review-modal" role="dialog" aria-modal="true" aria-labelledby="vision-review-title"><div className="modal-head"><div><h2 id="vision-review-title">{reviewModal.decision === 'corrected' ? 'Corriger la détection' : 'Rejeter la détection'}</h2><p>La prédiction initiale et son score YOLO restent conservés dans le dossier.</p></div><button className="icon-button" disabled={busy} onClick={() => setReviewModal(null)} aria-label="Fermer"><X size={17} /></button></div><form onSubmit={submitVisionReview}>{reviewModal.decision === 'corrected' && <label>Catégorie corrigée<input name="corrected_category" maxLength={120} required placeholder="Saisir la catégorie observée" /></label>}<label>Description du dommage<input name="description" maxLength={2000} placeholder="Description constatée" /></label><label>Observation<textarea name="observation" maxLength={4000} rows={3} placeholder="Observation du gestionnaire" /></label><label>{reviewModal.decision === 'corrected' ? 'Justification de la correction' : 'Motif du rejet'}<textarea name="justification" maxLength={4000} minLength={3} required rows={3} placeholder="Expliquez la décision" /></label><button className={`primary-button modal-submit ${reviewModal.decision === 'rejected' ? 'review-submit-reject' : ''}`} disabled={busy}>{busy ? 'Enregistrement…' : reviewModal.decision === 'corrected' ? 'Enregistrer la correction' : 'Enregistrer le rejet'}</button></form></div></div>}
  </div>
}

function Auth({ mode, setMode, submit, busy, error }: { mode: 'login' | 'register'; setMode: (m: 'login' | 'register') => void; submit: (e: FormEvent<HTMLFormElement>) => void; busy: boolean; error: string }) { return <main className="auth-page"><form className="auth-card" onSubmit={submit}><div className="brand auth-brand"><span className="brand-icon"><ShieldCheck size={20} /></span>Insur<span className="brand-ai">AI</span></div><p className="eyebrow">PLATEFORME DE GESTION</p><h1>{mode === 'login' ? 'Bienvenue' : 'Créer votre compte'}</h1><p className="auth-copy">Accédez à votre espace de gestion des sinistres.</p>{error && <Notice text={error} dismiss={() => {}} danger />}{mode === 'register' && <label>Nom complet<input name="full_name" minLength={2} maxLength={160} autoComplete="name" required /></label>}<label>Adresse e-mail<input type="email" name="email" autoComplete="email" required /></label><label>Mot de passe<input type="password" name="password" minLength={mode === 'register' ? 12 : 1} autoComplete={mode === 'login' ? 'current-password' : 'new-password'} required />{mode === 'register' && <small>12 caractères minimum</small>}</label><button className="primary-button" disabled={busy}>{busy ? 'Veuillez patienter…' : mode === 'login' ? 'Se connecter' : 'Créer le compte'}</button><p className="auth-switch">{mode === 'login' ? 'Pas encore de compte ?' : 'Déjà inscrit ?'} <button type="button" onClick={() => setMode(mode === 'login' ? 'register' : 'login')}>{mode === 'login' ? 'Créer un compte' : 'Se connecter'}</button></p></form></main> }
function VisionAnalysisPanel({ result, imageUrl, busy, onConfirm, onCorrect, onReject }: { result: VisionResult; imageUrl?: string; busy: boolean; onConfirm: (analysisId: number, index: number) => void; onCorrect: (analysisId: number, index: number) => void; onReject: (analysisId: number, index: number) => void }) {
  const { damage_detections: detections, image_size: size } = result.results
  const reviews = result.reviews || detections.map((_, detection_index) => ({ detection_index, decision: 'pending' as const, history: [] }))
  const reviewSummary = result.review_summary || { status: 'pending', total: detections.length, pending: detections.length, confirmed: 0, corrected: 0, rejected: 0 }
  const resultWarning = result.results.warning || ''
  const normalizedWarning = (value: string) => value.toLocaleLowerCase().normalize('NFD').replace(/[\u0300-\u036f]/g, '').replace(/[^\p{L}\p{N}]/gu, '')
  const savedWarning = normalizedWarning(resultWarning)
  const repeatsSharedWarning = ["ne pas utiliser pour une décision d'indemnisation", "absence de détection ne signifie pas l'absence de dommage"].every(phrase => savedWarning.includes(normalizedWarning(phrase)))
  const uniqueWarning = resultWarning && !repeatsSharedWarning ? resultWarning : ''
  const image = imageUrl && size ? <div className="vision-image-frame"><img src={imageUrl} alt="Image du véhicule analysée" /><svg className="vision-overlay" viewBox={`0 0 ${size.width} ${size.height}`} preserveAspectRatio="none" role="img" aria-label="Boîtes de détection du modèle"><title>Détections expérimentales</title>{detections.map((d, i) => { const [x1, y1, x2, y2] = d.bbox_xyxy; const fontSize = Math.max(size.width / 80, 10); return <g key={`${d.class_id}-${i}`}><rect x={x1} y={y1} width={Math.max(0, x2 - x1)} height={Math.max(0, y2 - y1)} fill="none" stroke="#f04438" strokeWidth={Math.max(size.width / 300, 2)} /><text x={x1} y={Math.max(fontSize, y1 - 4)} fill="#fff" stroke="#b42318" strokeWidth={fontSize / 4} paintOrder="stroke" fontSize={fontSize} fontWeight="700">{d.label_fr || d.damage_type} · {(d.confidence * 100).toFixed(0)}%</text></g> })}</svg></div> : <p className="vision-image-missing">Image d’origine indisponible pour cet aperçu.</p>
  const detectionCount = result.results.detection_count
  const confidencePercent = (confidence: number) => Math.max(0, Math.min(100, confidence * 100))
  const reviewLabel: Record<string, string> = { pending: 'En attente de validation humaine', confirmed: 'Détection confirmée', corrected: 'Détection corrigée', rejected: 'Détection rejetée' }
  const formatReviewDate = (value?: string | null) => value ? new Date(value).toLocaleString('fr-FR') : ''
  return <section className="vision-analysis" aria-label="Diagnostic intelligent du véhicule">
    <div className="vision-analysis-heading"><div><span className="vision-kicker">Résultats d’inspection</span><h3>Diagnostic intelligent du véhicule</h3></div><span className={`vision-review-status is-${reviewSummary.status}`}><ClipboardCheck size={15} aria-hidden="true" /> {reviewLabel[reviewSummary.status] || reviewLabel.pending}</span></div>
    {uniqueWarning && <p className="vision-warning vision-warning-inline" role="note">{uniqueWarning}</p>}
    <div className="vision-analysis-grid"><div className="vision-photo-column"><div className="vision-photo-heading"><b>Photo annotée</b>{imageUrl && size && <a className="text-button" href={imageUrl} target="_blank" rel="noreferrer" title="Ouvrir la photo source dans un nouvel onglet">Agrandir la photo</a>}</div>{image}</div><div className="vision-business-column"><div className="vision-business-summary"><div className="vision-summary-icon"><AlertTriangle size={18} aria-hidden="true" /></div><div><span className="vision-summary-label">Dommages potentiels détectés</span><strong>{detectionCount}</strong></div><span className="vision-detection-total">{detectionCount === 1 ? '1 détection' : `${detectionCount} détection(s)`}</span></div>
      {detections.length ? <section className="vision-business-section"><h4>Nature et confiance des détections</h4><p className="vision-confidence-explainer">La confiance indique dans quelle mesure le modèle soutient sa prédiction; elle ne représente pas la gravité du dommage.</p><div className="vision-damage-list">{detections.map((d, i) => { const percent = confidencePercent(d.confidence); return <article className="vision-damage-card" key={`${d.class_id}-${i}`}><div className="vision-damage-title"><span className="vision-damage-icon"><AlertTriangle size={16} aria-hidden="true" /></span><div><b>{d.label_fr || d.damage_type}</b><small>Dommage potentiel · détection {i + 1}</small></div></div><div className="vision-confidence-row"><span>Confiance du modèle</span><b>{percent.toFixed(1)} %</b></div><div className="vision-confidence-bar" role="progressbar" aria-label={`Confiance pour ${d.label_fr || d.damage_type}`} aria-valuemin={0} aria-valuemax={100} aria-valuenow={percent}><span style={{ width: `${percent}%` }} /></div></article> })}</div></section> : <section className="vision-business-section vision-no-detections" role="status"><h4>Aucun dommage détecté par le modèle</h4><p>Cette absence de détection ne permet pas de conclure que le véhicule est intact.</p></section>}
      <section className="vision-manual-review"><h4><ClipboardCheck size={16} aria-hidden="true" /> Vérifications recommandées</h4><p>Examiner la photo annotée, vérifier visuellement chaque dommage potentiel et confirmer ou corriger les résultats avant toute décision.</p></section>
      <section className="vision-human-validation" aria-busy={busy}><div className="vision-validation-heading"><h4><ShieldCheck size={16} aria-hidden="true" /> Validation du diagnostic</h4><span>{reviewSummary.confirmed} confirmé(s) · {reviewSummary.corrected} corrigé(s) · {reviewSummary.rejected} rejeté(s) · {reviewSummary.pending} à vérifier</span></div>{busy && <p className="vision-validation-loading" role="status">Enregistrement de la décision…</p>}
        {!detections.length ? <p className="vision-validation-empty">Aucune détection individuelle à valider. L’absence de détection ne permet pas de conclure à l’absence de dommage.</p> : <div className="vision-review-list">{detections.map((d, index) => { const review = reviews.find(item => item.detection_index === index); const decision = review?.decision || 'pending'; return <article className="vision-review-card" key={`review-${result.id}-${index}`}><div className="vision-review-card-head"><div><span className="vision-review-index">Détection {index + 1}</span><b>Prédiction IA : {d.label_fr || d.damage_type}</b><small>Confiance originale : {confidencePercent(d.confidence).toFixed(1)} % · classe {d.class_id}</small></div><span className={`vision-decision-badge is-${decision}`}>{reviewLabel[decision]}</span></div>
          {review?.corrected_category && <p className="vision-human-fact"><b>Catégorie retenue par le gestionnaire :</b> {review.corrected_category}</p>}
          {review?.description && <p className="vision-human-fact"><b>Description :</b> {review.description}</p>}
          {review?.observation && <p className="vision-human-fact"><b>Observation :</b> {review.observation}</p>}
          {review?.justification && <p className="vision-human-fact"><b>Justification :</b> {review.justification}</p>}
          {review?.reviewer_name && <p className="vision-review-meta">Décision enregistrée par {review.reviewer_name}{review.reviewed_at ? ` · ${formatReviewDate(review.reviewed_at)}` : ''}</p>}
          <div className="vision-review-actions"><button className="vision-review-button confirm" disabled={busy} onClick={() => onConfirm(result.id, index)}><CheckCircle2 size={15} /> Confirmer</button><button className="vision-review-button correct" disabled={busy} onClick={() => onCorrect(result.id, index)}><Pencil size={15} /> Corriger</button><button className="vision-review-button reject" disabled={busy} onClick={() => onReject(result.id, index)}><XCircle size={15} /> Rejeter</button></div>
          {!!review?.history.length && <details className="vision-review-history"><summary>Historique des décisions ({review.history.length})</summary><ol>{review.history.map(event => <li key={event.id}><b>{reviewLabel[event.decision] || event.decision}</b> · {event.reviewer_name || 'Gestionnaire'} · {formatReviewDate(event.created_at)}{event.corrected_category ? ` · ${event.corrected_category}` : ''}{event.justification ? ` — ${event.justification}` : ''}{event.observation ? ` · ${event.observation}` : ''}</li>)}</ol></details>}
        </article> })}</div>}
      </section>
      <details className="vision-tech-details"><summary><Gauge size={16} aria-hidden="true" /> Détails techniques</summary><dl className="vision-facts"><div><dt>Modèle</dt><dd>{result.model_name}</dd></div><div><dt>Tâche YOLO</dt><dd>{result.results.model_task || 'Non précisée'}</dd></div><div><dt>Détection du véhicule</dt><dd>{result.results.vehicle_detection_available ? 'Disponible' : 'Indisponible'}</dd></div><div><dt>Modèle de dommages</dt><dd>{result.results.damage_model_available ? 'Disponible' : 'Indisponible'}</dd></div>{size && <div><dt>Dimensions de l’image</dt><dd>{size.width} × {size.height} px</dd></div>}<div className="vision-tech-classes"><dt>Identifiants de classe</dt><dd>{detections.length ? <ul>{detections.map((d, i) => <li key={`${d.class_id}-${i}`}>{d.label_fr || d.damage_type} · {d.class_name} · ID {d.class_id}</li>)}</ul> : 'Aucun identifiant de classe disponible'}</dd></div>{result.results.vehicle_detections.length > 0 && <div className="vision-tech-classes"><dt>Détections véhicule disponibles</dt><dd><ul>{result.results.vehicle_detections.map((d, i) => <li key={`${d.class_name}-${i}`}>{d.class_name} · confiance du modèle {(confidencePercent(d.confidence)).toFixed(1)} %</li>)}</ul></dd></div>}</dl></details>
      <p className="vision-limit-note"><AlertTriangle size={15} aria-hidden="true" /> Résultat expérimental : validation humaine obligatoire avant toute décision.</p>
    </div></div>
  </section>
}
function ReportAnalysisPanel({ analysis }: { analysis: ReportAnalysis }) {
  const nlp = analysis.description_analysis
  return <details className="report-ai-details"><summary>Résultats NLP et anomalies · validation requise</summary>
    {nlp && <div className="report-ai-facts"><p><b>Dates d’accident</b> : {(nlp.accident_dates || nlp.dates).length ? (nlp.accident_dates || nlp.dates).join(', ') : 'aucune détectée'}</p><p><b>Dates de facture</b> : {nlp.invoice_dates?.length ? nlp.invoice_dates.join(', ') : 'aucune détectée'}</p><p><b>Événements mentionnés</b> : {nlp.event_mentions.length ? nlp.event_mentions.join(', ') : 'aucun détecté'}</p><p><b>Montants avec devise</b> : {nlp.amounts.length ? nlp.amounts.map(item => `${item.value} ${item.currency}`).join(', ') : 'aucun détecté'}</p><p><b>Références</b> : {nlp.references.length ? nlp.references.join(', ') : 'aucune détectée'}</p>{nlp.inconsistencies.map((item, i) => <p className="report-ai-anomaly" key={`${item.type}-${i}`}><b>Anomalie à vérifier</b> : {item.message}</p>)}<p className="muted">{nlp.limitations}</p></div>}
    {!!analysis.human_vision_reviews?.length && <section className="report-human-reviews"><h4>Décisions humaines sur les détections IA</h4>{analysis.human_vision_reviews.map(item => <article key={`${item.image_analysis_id}-${item.detection_index}`}><b>Proposition IA : {item.original_prediction.label_fr || item.original_prediction.damage_type}</b><span className={`vision-decision-badge is-${item.decision}`}>{({ pending: 'À vérifier', confirmed: 'Confirmée', corrected: 'Corrigée', rejected: 'Rejetée' } as Record<string, string>)[item.decision] || item.decision}</span>{item.corrected_category && <p>Catégorie gestionnaire : {item.corrected_category}</p>}{item.observation && <p>Observation : {item.observation}</p>}{item.justification && <p>Justification : {item.justification}</p>}<small>{item.reviewer_name ? `Par ${item.reviewer_name}` : 'Aucun gestionnaire identifié'}{item.reviewed_at ? ` · ${new Date(item.reviewed_at).toLocaleString('fr-FR')}` : ''}</small></article>)}</section>}
    {!!analysis.findings?.length && <ul className="report-ai-findings">{analysis.findings.map((item, i) => <li key={`${item.type}-${i}`}><b>{item.label || item.type}</b>{item.message ? ` — ${item.message}` : ''}</li>)}</ul>}
  </details>
}
function Notice({ text, dismiss, danger = false }: { text: string; dismiss: () => void; danger?: boolean }) { return <div className={`notice ${danger ? 'notice-error' : ''}`} role={danger ? 'alert' : 'status'}>{text}<button onClick={dismiss} aria-label="Fermer">×</button></div> }
function Stat({ icon: Icon, label, value }: { icon: typeof CarFront; label: string; value: number | string }) { return <div className="stat-card"><div className="stat-top">{label}<span className="stat-icon navy"><Icon size={16} /></span></div><div className="stat-value">{value}</div><div className="stat-bottom">Données opérationnelles</div></div> }
function Empty({ text }: { text: string }) { return <div className="empty-state">{text}</div> }
function statusLabel(value: string) { return ({ open: 'Ouvert', under_review: 'En revue', approved: 'Approuvé', rejected: 'Refusé', closed: 'Clôturé' } as Record<string, string>)[value] || value }
function statusColor(value: string) { return ({ open: '#123d91', under_review: '#8b78f6', approved: '#3b82f6', rejected: '#f87171', closed: '#10b981' } as Record<string, string>)[value] || '#94a3b8' }
