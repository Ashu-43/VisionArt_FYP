import React, { useState, useEffect, useRef } from 'react';
import axios from 'axios';
import './App.css';

const API_BASE_URL = process.env.REACT_APP_API_URL || 'http://127.0.0.1:8000';

const formatPercent = (val) => {
  const num = Number(val);
  if (!Number.isFinite(num)) return '0.0';
  const normalized = num > 0 && num <= 1 ? num * 100 : num;
  return Math.max(0, Math.min(100, normalized)).toFixed(1);
};

function App() {
  const [selectedFile, setSelectedFile] = useState(null);
  const [previewUrl, setPreviewUrl] = useState(null);
  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState(null);
  const [error, setError] = useState('');
  const [backendOnline, setBackendOnline] = useState(null);
  const fileInputRef = useRef(null);

  useEffect(() => {
    axios
      .get(`${API_BASE_URL}/health/`, { timeout: 3000 })
      .then(() => setBackendOnline(true))
      .catch(() => setBackendOnline(false));
  }, []);

  const handleFileChange = (e) => {
    const file = e.target.files[0];
    if (!file) return;
    setSelectedFile(file);
    setPreviewUrl(URL.createObjectURL(file));
    setResult(null);
    setError('');
  };

  const handleAnalyze = async () => {
    if (!selectedFile) {
      setError('Please select an artwork image first.');
      return;
    }

    const formData = new FormData();
    formData.append('image', selectedFile);

    setLoading(true);
    setError('');

    try {
      const response = await axios.post(`${API_BASE_URL}/analyze/`, formData, {
        headers: { 'Content-Type': 'multipart/form-data' },
      });
      setResult(response.data);
      setBackendOnline(true);
    } catch (err) {
      console.error(err);
      setError(
        err.response?.data?.error ||
          'Backend server se connect nahi ho saka. Check karein ke Django server (http://127.0.0.1:8000) chal raha hai.'
      );
    } finally {
      setLoading(false);
    }
  };

  const confidenceVal =
    result?.style_confidence ?? result?.confidence ?? result?.confidence_score ?? 0;
  const probabilities = result?.style_probabilities || result?.scores || null;
  const breakdown = result?.aesthetic_breakdown || result?.aesthetic_metrics || null;
  const palette = result?.dominant_colors || result?.color_palette || null;
  const colorMood = result?.color_mood || result?.color_harmony || 'Balanced';
  const critiqueText =
    result?.feedback_text || result?.ai_critique || result?.critique || '';

  return (
    <div className="app-container">
      <header className="navbar">
        <div className="brand">
          <span className="brand-badge">VA</span>
          <h1>VisionArt</h1>
        </div>
        <div className={`status-pill ${backendOnline === false ? 'offline' : ''}`}>
          {backendOnline === true
            ? '● Backend Connected (Port 8000)'
            : backendOnline === false
            ? '● Backend Offline (Start Django)'
            : '● Checking Backend...'}
        </div>
      </header>

      <main className="main-content">
        <section className="hero">
          <h2>Artistic Style Recognition & Aesthetic Feedback</h2>
          <p>
            Upload any painting or digital artwork to detect its artistic movement, evaluate
            aesthetic quality, and extract dominant color harmony.
          </p>
        </section>

        <div className="workspace-grid">
          {/* Left Panel: Upload */}
          <div className="card">
            <h3 className="card-title">1. Upload Artwork</h3>
            <div
              className="upload-box"
              onClick={() => fileInputRef.current && fileInputRef.current.click()}
            >
              {previewUrl ? (
                <img src={previewUrl} alt="Artwork Preview" className="preview-img" />
              ) : (
                <div style={{ padding: '1.5rem 0' }}>
                  <p style={{ fontSize: '1.1rem', fontWeight: 600, marginBottom: '0.4rem' }}>
                    Click to Choose Artwork Image
                  </p>
                  <p style={{ fontSize: '0.85rem', color: '#94a3b8' }}>
                    Supports JPG, PNG, WEBP
                  </p>
                </div>
              )}
              <input
                ref={fileInputRef}
                type="file"
                accept="image/*"
                onChange={handleFileChange}
                style={{ display: 'none' }}
              />
            </div>

            {selectedFile && (
              <p style={{ marginTop: '0.75rem', fontSize: '0.85rem', color: '#94a3b8' }}>
                Selected: <strong>{selectedFile.name}</strong>
              </p>
            )}

            <button
              className="btn-primary"
              onClick={handleAnalyze}
              disabled={!selectedFile || loading}
            >
              {loading ? 'Analyzing Artwork...' : 'Analyze Artwork'}
            </button>

            {error && <div className="error-box">{error}</div>}
          </div>

          {/* Right Panel: Analysis Results */}
          <div className="card">
            <h3 className="card-title">2. AI Analysis & Aesthetic Report</h3>

            {!result ? (
              <div style={{ textAlign: 'center', padding: '3.5rem 1rem', color: '#64748b' }}>
                <p>No analysis yet. Upload an image and click "Analyze Artwork" to begin.</p>
              </div>
            ) : (
              <div>
                <div className="result-header">
                  <div>
                    <span style={{ fontSize: '0.8rem', color: '#94a3b8', display: 'block' }}>
                      PREDICTED STYLE
                    </span>
                    <span className="style-tag">{result.predicted_style || result.style}</span>
                    <span style={{ display: 'block', fontSize: '0.85rem', color: '#cbd5e1' }}>
                      Confidence: {formatPercent(confidenceVal)}%
                    </span>
                  </div>
                  <div className="score-badge">
                    <span style={{ fontSize: '0.8rem', color: '#94a3b8', display: 'block' }}>
                      AESTHETIC SCORE
                    </span>
                    <span className="score-value">{result.aesthetic_score} / 10</span>
                    {result.aesthetic_label && (
                      <span style={{ display: 'block', fontSize: '0.85rem', color: '#34d399' }}>
                        {result.aesthetic_label}
                      </span>
                    )}
                  </div>
                </div>

                {result.style_description && (
                  <div className="section-block">
                    <h4>Style Description</h4>
                    <p style={{ fontSize: '0.95rem', color: '#cbd5e1' }}>
                      {result.style_description}
                    </p>
                  </div>
                )}

                {probabilities && (
                  <div className="section-block">
                    <h4>Style Probabilities</h4>
                    {Object.entries(probabilities).map(([style, prob]) => {
                      const pctNum = Number(formatPercent(prob));
                      return (
                        <div className="bar-row" key={style}>
                          <div className="bar-label">
                            <span>{style}</span>
                            <span>{pctNum.toFixed(1)}%</span>
                          </div>
                          <div className="bar-track">
                            <div
                              className="bar-fill"
                              style={{ width: `${Math.min(pctNum, 100)}%` }}
                            />
                          </div>
                        </div>
                      );
                    })}
                  </div>
                )}

                {breakdown && (
                  <div className="section-block">
                    <h4>Aesthetic Breakdown</h4>
                    {Object.entries(breakdown).map(([metric, score]) => {
                      const numScore = Number(score) || 0;
                      const isTenScale = numScore <= 10;
                      const barWidth = isTenScale
                        ? Math.min(numScore * 10, 100)
                        : Math.min(numScore, 100);
                      const displayVal = isTenScale
                        ? `${numScore.toFixed(1)} / 10`
                        : `${numScore.toFixed(1)}%`;

                      return (
                        <div className="bar-row" key={metric}>
                          <div className="bar-label">
                            <span>{metric}</span>
                            <span>{displayVal}</span>
                          </div>
                          <div className="bar-track">
                            <div
                              className="bar-fill green"
                              style={{ width: `${barWidth}%` }}
                            />
                          </div>
                        </div>
                      );
                    })}
                  </div>
                )}

                {palette && (
                  <div className="section-block">
                    <h4>Dominant Color Palette ({colorMood})</h4>
                    <div className="palette-grid">
                      {palette.map((c, idx) => (
                        <div className="color-swatch" key={idx}>
                          <div
                            className="swatch-box"
                            style={{ backgroundColor: c.hex }}
                          />
                          <div style={{ fontSize: '0.82rem', fontWeight: 600 }}>{c.hex}</div>
                          <div style={{ fontSize: '0.75rem', color: '#94a3b8' }}>
                            {formatPercent(c.percentage)}%
                          </div>
                        </div>
                      ))}
                    </div>
                  </div>
                )}

                {critiqueText && (
                  <div className="feedback-card">
                    <strong>AI Critique: </strong>
                    {critiqueText}
                    {result.processing_time && (
                      <span
                        style={{
                          display: 'block',
                          marginTop: '0.4rem',
                          fontSize: '0.8rem',
                          color: '#94a3b8',
                        }}
                      >
                        Processed in {result.processing_time}s
                      </span>
                    )}
                  </div>
                )}
              </div>
            )}
          </div>
        </div>
      </main>

      <footer className="footer">
        VisionArt FYP — React + Django REST Integration
      </footer>
    </div>
  );
}

export default App;