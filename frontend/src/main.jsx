import React, { useEffect, useState } from 'react'
import { createRoot } from 'react-dom/client'
import { Canvas, useLoader } from '@react-three/fiber'
import { OrbitControls } from '@react-three/drei'
import { STLLoader } from 'three/examples/jsm/loaders/STLLoader.js'
import './styles.css'

const api = import.meta.env.VITE_API_URL || ''

function MeshView({ url, color }) {
  const geometry = useLoader(STLLoader, `${api}${url}`)
  return <Canvas camera={{ position: [0, 0, 180] }}><ambientLight intensity={1.5} /><directionalLight position={[30, 50, 100]} intensity={2} /><mesh geometry={geometry}><meshStandardMaterial color={color} /></mesh><OrbitControls /></Canvas>
}

function CombinedMeshView({ femurUrl, tibiaUrl }) {
  const femur = useLoader(STLLoader, `${api}${femurUrl}`)
  const tibia = useLoader(STLLoader, `${api}${tibiaUrl}`)
  return <Canvas camera={{ position: [0, 0, 180] }}><ambientLight intensity={1.5} /><directionalLight position={[30, 50, 100]} intensity={2} /><group><mesh geometry={femur}><meshStandardMaterial color="#d47b6a" /></mesh><mesh geometry={tibia}><meshStandardMaterial color="#6c9bd2" /></mesh></group><OrbitControls /></Canvas>
}

function App() {
  const [file, setFile] = useState(null)
  const [mode, setMode] = useState('experimental')
  const [status, setStatus] = useState(null)
  const [error, setError] = useState('')

  async function submit(event) {
    event.preventDefault(); setError(''); setStatus(null)
    if (!file) return setError('Choose an X-ray image first.')
    const form = new FormData(); form.append('file', file); form.append('mode', mode)
    try {
      const response = await fetch(`${api}/api/reconstructions`, { method: 'POST', body: form })
      const body = await response.json(); if (!response.ok) throw new Error(body.detail || 'Upload failed')
      const id = body.reconstruction_id
      let result = body
      while (result.status === 'processing') {
        await new Promise(resolve => setTimeout(resolve, 700))
        const poll = await fetch(`${api}/api/reconstructions/${id}`); result = await poll.json()
      }
      setStatus(result); if (result.status === 'failed') setError(result.error || 'Reconstruction failed.')
    } catch (err) { setError(err.message) }
  }

  return <main>
    <h1>Knee reconstruction</h1>
    <p className="notice">Experimental mode is not physically calibrated and does not claim clinical accuracy.</p>
    <form onSubmit={submit}>
      <label>X-ray image <input type="file" accept="image/*" onChange={e => setFile(e.target.files[0])} /></label>
      <label>Workflow <select value={mode} onChange={e => setMode(e.target.value)}><option value="experimental">Experimental SSM mesh</option><option value="physical">Calibrated reconstruction</option></select></label>
      <button type="submit">Upload and reconstruct</button>
    </form>
    {file && <img className="preview" src={URL.createObjectURL(file)} alt="Uploaded X-ray preview" />}
    {error && <p className="error">{error}</p>}
    {status && <section><h2>{status.status}</h2><p>{status.workflow}</p><p>{status.experimental ? 'EXPERIMENTAL / arbitrary-unit output' : 'PHYSICALLY CALIBRATED geometry supplied'}</p>
      {status.fitting && <dl className="metrics"><dt>Initial objective</dt><dd>{status.fitting.initial_objective.toFixed(5)}</dd><dt>Final objective</dt><dd>{status.fitting.final_objective.toFixed(5)}</dd><dt>Optimizer evaluations</dt><dd>{status.fitting.evaluations}</dd></dl>}
      {status.files?.preprocessed_image && <figure><img className="preview" src={`${api}${status.files.preprocessed_image}`} alt="Preprocessed X-ray" /><figcaption>Preprocessed X-ray</figcaption></figure>}
      {status.files?.fit_overlay && <figure><img className="preview" src={`${api}${status.files.fit_overlay}`} alt="Fitted femur and tibia image-space overlay" /><figcaption>Image-space correspondence: yellow observed edges, red femur, blue tibia</figcaption></figure>}
      {status.files && <div className="downloads">{['femur_mesh', 'tibia_mesh', 'preprocessed_image'].map(key => status.files[key] && <a key={key} href={`${api}${status.files[key]}`} download>{key.replaceAll('_', ' ')}</a>)}</div>}
      {status.files?.femur_mesh && <div className="viewer"><h3>Femur</h3><MeshView url={status.files.femur_mesh} color="#d47b6a" /></div>}
      {status.files?.tibia_mesh && <div className="viewer"><h3>Tibia</h3><MeshView url={status.files.tibia_mesh} color="#6c9bd2" /></div>}
      {status.files?.femur_mesh && status.files?.tibia_mesh && <div className="viewer combined"><h3>Combined view</h3><p className="muted">Relative femur–tibia positioning is estimated; the shared physical frame is unverified.</p><CombinedMeshView femurUrl={status.files.femur_mesh} tibiaUrl={status.files.tibia_mesh} /></div>}
      {status.warnings?.map(w => <p key={w} className="warning">{w}</p>)}
    </section>}
  </main>
}

createRoot(document.getElementById('root')).render(<App />)
