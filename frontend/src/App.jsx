
import { useEffect, useRef, useState } from "react";
import {
  Camera, Upload, Recycle, LayoutDashboard, History,
  Info, Leaf, Image as ImageIcon, Scan, Square,
  Trash2, CheckCircle, AlertCircle, RefreshCw
} from "lucide-react";
import "./App.css";

const API_URL = import.meta.env.VITE_API_URL || "http://127.0.0.1:8000";

function App() {
  const [page, setPage] = useState("dashboard");
  const [file, setFile] = useState(null);
  const [preview, setPreview] = useState("");
  const [cameraOn, setCameraOn] = useState(false);
  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState(null);
  const [error, setError] = useState("");

  // HISTORY STATE
  const [history, setHistory] = useState([]);
  const [historyLoading, setHistoryLoading] = useState(false);
  const [historyError, setHistoryError] = useState("");

  // DASHBOARD STATISTICS STATE
  const [statistics, setStatistics] = useState(null);
  const [statsLoading, setStatsLoading] = useState(true);

  // WASTE CATEGORIES STATE
  const [categories, setCategories] = useState([]);
  const [categoriesLoading, setCategoriesLoading] = useState(true);
  const [categoriesError, setCategoriesError] = useState("");

  // REFS
  const videoRef = useRef(null);
  const canvasRef = useRef(null);
  const streamRef = useRef(null);
  const fileInputRef = useRef(null);

  // FETCH HISTORY FROM MYSQL
  const fetchHistory = async () => {
    setHistoryLoading(true);
    setHistoryError("");

    try {
      const response = await fetch(`${API_URL}/api/history`);
      const data = await response.json();

      if (!response.ok) {
        throw new Error(data.detail || "Unable to load history.");
      }

      const formattedHistory = (data.history || []).map(item => ({
        id: item.id,
        name: item.image_name || "Unknown image",
        detection: item.detection,
        prediction: item.prediction,
        confidence: item.confidence,
        date: item.created_at
          ? new Date(
              item.created_at.replace(" ", "T")
            ).toLocaleString()
          : "N/A"
      }));

      setHistory(formattedHistory);

    } catch (err) {
      setHistoryError(
        err.message || "Could not connect to database."
      );
    } finally {
      setHistoryLoading(false);
    }
  };

  // FETCH STATISTICS FROM MYSQL
  const fetchStatistics = async () => {
    setStatsLoading(true);

    try {
      const response = await fetch(`${API_URL}/api/statistics`);
      const data = await response.json();

      if (!response.ok) {
        throw new Error(
          data.detail || "Unable to load statistics."
        );
      }

      setStatistics(data);

    } catch (err) {
      console.error("Statistics error:", err);
    } finally {
      setStatsLoading(false);
    }
  };

  // FETCH CATEGORIES FROM MYSQL
  const fetchCategories = async () => {
    setCategoriesLoading(true);
    setCategoriesError("");

    try {
      const response = await fetch(`${API_URL}/api/categories`);
      const data = await response.json();

      if (!response.ok) {
        throw new Error(
          data.detail || "Unable to load categories."
        );
      }

      setCategories(data.categories || []);

    } catch (err) {
      setCategoriesError(
        err.message || "Could not load waste categories."
      );
    } finally {
      setCategoriesLoading(false);
    }
  };

  // LOAD DATABASE DATA WHEN APP STARTS
  useEffect(() => {
    fetchHistory();
    fetchStatistics();
    fetchCategories();
  }, []);

  // REFRESH HISTORY WHEN HISTORY PAGE OPENS
  useEffect(() => {
    if (page === "history") {
      fetchHistory();
    }
  }, [page]);

  // CAMERA CONNECTION
  useEffect(() => {
    if (cameraOn && videoRef.current && streamRef.current) {
      videoRef.current.srcObject = streamRef.current;
      videoRef.current.play().catch(() => {});
    }
  }, [cameraOn]);

  // CLEANUP CAMERA
  useEffect(() => {
    return () => {
      if (streamRef.current) {
        streamRef.current.getTracks().forEach(track => track.stop());
        streamRef.current = null;
      }
    };
  }, []);

  // RELEASE PREVIEW URL
  useEffect(() => {
    return () => {
      if (preview) {
        URL.revokeObjectURL(preview);
      }
    };
  }, [preview]);

  // STOP CAMERA
  const stopCamera = () => {
    if (streamRef.current) {
      streamRef.current.getTracks().forEach(track => track.stop());
      streamRef.current = null;
    }

    setCameraOn(false);
  };

  // START CAMERA
  const startCamera = async () => {
    try {
      setError("");
      setResult(null);

      if (!navigator.mediaDevices?.getUserMedia) {
        throw new Error(
          "Camera is not supported in this browser."
        );
      }

      const stream = await navigator.mediaDevices.getUserMedia({
        video: {
          facingMode: { ideal: "environment" }
        },
        audio: false
      });

      streamRef.current = stream;
      setCameraOn(true);

    } catch (err) {
      setError(
        err.name === "NotAllowedError"
          ? "Camera permission denied. Please allow camera access."
          : err.message || "Unable to access camera."
      );
    }
  };

  // SELECT IMAGE
  const chooseFile = (selectedFile) => {
    if (!selectedFile) return;

    if (!selectedFile.type.startsWith("image/")) {
      setError("Please select a valid image.");
      return;
    }

    stopCamera();
    setError("");
    setResult(null);
    setFile(selectedFile);
    setPreview(URL.createObjectURL(selectedFile));
  };

  // CAPTURE PHOTO
  const capturePhoto = () => {
    const video = videoRef.current;
    const canvas = canvasRef.current;

    if (!video || !canvas || !video.videoWidth) {
      setError("Camera is not ready yet.");
      return;
    }

    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;

    const context = canvas.getContext("2d");

    context.drawImage(
      video,
      0,
      0,
      canvas.width,
      canvas.height
    );

    canvas.toBlob((blob) => {
      if (!blob) {
        setError("Unable to capture photo.");
        return;
      }

      const capturedFile = new File(
        [blob],
        `camera-${Date.now()}.jpg`,
        { type: "image/jpeg" }
      );

      chooseFile(capturedFile);

    }, "image/jpeg");

    stopCamera();
  };

  // ANALYZE IMAGE THROUGH FASTAPI
  const analyzeImage = async () => {
    if (!file) {
      setError("Please upload or capture an image first.");
      return;
    }

    setLoading(true);
    setError("");
    setResult(null);

    try {
      const formData = new FormData();
      formData.append("file", file);

      const response = await fetch(
        `${API_URL}/api/predict`,
        {
          method: "POST",
          body: formData
        }
      );

      const data = await response.json();

      if (!response.ok) {
        throw new Error(
          data.detail || "Prediction failed."
        );
      }

      setResult(data);

      await Promise.all([
        fetchHistory(),
        fetchStatistics()
      ]);

    } catch (err) {
      setError(
        err.message || "Cannot connect to backend."
      );
    } finally {
      setLoading(false);
    }
  };

  // RESET ANALYSIS
  const resetAnalysis = () => {
    stopCamera();

    setFile(null);
    setPreview("");
    setResult(null);
    setError("");

    if (fileInputRef.current) {
      fileInputRef.current.value = "";
    }
  };

  // MAIN UI
  return (
    <div className="app-shell">

      {/* SIDEBAR */}
      <aside className="sidebar">

        <div className="brand">
          <div className="brand-icon">
            <Recycle size={25} />
          </div>

          <div>
            <h2>EcoSort</h2>
            <span>Smart Waste AI</span>
          </div>
        </div>

        <p className="nav-label">MAIN MENU</p>

        <button
          className={`nav-item ${
            page === "dashboard" ? "active" : ""
          }`}
          onClick={() => setPage("dashboard")}
        >
          <LayoutDashboard size={19} />
          Dashboard
        </button>

        <button
          className={`nav-item ${
            page === "history" ? "active" : ""
          }`}
          onClick={() => setPage("history")}
        >
          <History size={19} />
          Prediction History
        </button>

        <button
          className={`nav-item ${
            page === "about" ? "active" : ""
          }`}
          onClick={() => setPage("about")}
        >
          <Info size={19} />
          About Project
        </button>

        <div className="sidebar-bottom">
          <div className="eco-card">
            <Leaf size={23} />
            <strong>Keep our planet clean</strong>
            <p>Small actions make a big difference.</p>
          </div>

          <span className="version">
            Smart Waste Management - v1.0
          </span>
        </div>

      </aside>

      {/* MAIN CONTENT */}
      <main className="main-content">

        <header className="topbar">
          <div>
            <p className="eyebrow">
              SMART WASTE MANAGEMENT SYSTEM
            </p>

            <h1>
              {page === "dashboard" && "Waste Detection Dashboard"}
              {page === "history" && "Prediction History"}
              {page === "about" && "About This Project"}
            </h1>
          </div>

          <div className="status-pill">
            <span className="status-dot"></span>
            AI System
          </div>
        </header>

        {/* DASHBOARD PAGE */}
        {page === "dashboard" && (
          <>
            <section className="welcome-banner">
              <div>
                <span className="banner-tag">
                  AI POWERED CLASSIFICATION
                </span>

                <h2>Make waste sorting smarter.</h2>

                <p>
                  Upload a waste image or use your camera
                  to identify and classify waste.
                </p>
              </div>

              <div className="banner-icon">
                <Recycle size={75} />
              </div>
            </section>

            {/* DATABASE STATISTICS */}
            <section className="stats-grid">

              <div className="stat-card">
                <span>Total Predictions</span>
                <h2>
                  {statsLoading
                    ? "..."
                    : statistics?.total_predictions ?? 0}
                </h2>
              </div>

              <div className="stat-card">
                <span>Waste Detected</span>
                <h2>
                  {statsLoading
                    ? "..."
                    : statistics?.waste_detected ?? 0}
                </h2>
              </div>

              <div className="stat-card">
                <span>Non-Waste Images</span>
                <h2>
                  {statsLoading
                    ? "..."
                    : statistics?.not_waste ?? 0}
                </h2>
              </div>

              <div className="stat-card">
                <span>Categories Found</span>
                <h2>
                  {statsLoading
                    ? "..."
                    : Object.keys(
                        statistics?.category_counts || {}
                      ).length}
                </h2>
              </div>

            </section>

            {/* CATEGORY-WISE STATISTICS */}
            <section className="panel category-stats">
              <h3>Category-wise Predictions</h3>

              {statsLoading ? (
                <p>Loading statistics...</p>
              ) : (
                <div className="category-stat-list">
                  {[
                    "cardboard",
                    "glass",
                    "metal",
                    "paper",
                    "plastic",
                    "trash"
                  ].map(category => (
                    <div
                      className="category-stat-item"
                      key={category}
                    >
                      <span>{category}</span>

                      <strong>
                        {statistics?.category_counts?.[category] || 0}
                      </strong>
                    </div>
                  ))}
                </div>
              )}
            </section>

            {/* WORKSPACE */}
            <section className="workspace">

              {/* UPLOAD PANEL */}
              <div className="panel upload-panel">

                <div className="panel-heading">
                  <div>
                    <h3>Analyze an Image</h3>
                    <p>
                      Choose an image or capture one with your camera.
                    </p>
                  </div>

                  <Scan size={23} />
                </div>

                <div className="preview-area">
                  {cameraOn ? (
                    <video
                      ref={videoRef}
                      autoPlay
                      playsInline
                      muted
                      className="preview-image"
                    />
                  ) : preview ? (
                    <img
                      src={preview}
                      alt="Selected waste"
                      className="preview-image"
                    />
                  ) : (
                    <div className="empty-preview">
                      <div className="empty-icon">
                        <ImageIcon size={34} />
                      </div>

                      <strong>No image selected</strong>

                      <span>
                        Upload an image or open your camera
                      </span>
                    </div>
                  )}
                </div>

                <canvas
                  ref={canvasRef}
                  style={{ display: "none" }}
                />

                <div className="action-grid">
                  <button
                    className="action-button secondary"
                    onClick={() =>
                      fileInputRef.current?.click()
                    }
                  >
                    <Upload size={18} />
                    Upload Image
                  </button>

                  <input
                    ref={fileInputRef}
                    type="file"
                    accept="image/jpeg,image/png,image/webp"
                    hidden
                    onChange={(e) =>
                      chooseFile(e.target.files?.[0])
                    }
                  />

                  {!cameraOn ? (
                    <button
                      className="action-button secondary"
                      onClick={startCamera}
                    >
                      <Camera size={18} />
                      Open Camera
                    </button>
                  ) : (
                    <button
                      className="action-button secondary"
                      onClick={capturePhoto}
                    >
                      <Camera size={18} />
                      Capture Photo
                    </button>
                  )}
                </div>

                {cameraOn && (
                  <button
                    className="stop-camera"
                    onClick={stopCamera}
                  >
                    <Square size={15} />
                    Stop Camera
                  </button>
                )}

                {file && (
                  <div className="selected-file">
                    <CheckCircle size={17} />
                    <span>{file.name}</span>

                    <button
                      onClick={resetAnalysis}
                      title="Remove image"
                    >
                      <Trash2 size={17} />
                    </button>
                  </div>
                )}

                <button
                  className="analyze-button"
                  onClick={analyzeImage}
                  disabled={!file || loading}
                >
                  {loading
                    ? "Analyzing image..."
                    : <><Scan size={19} /> Analyze Waste</>
                  }
                </button>

                {error && (
                  <div className="error-message">
                    <AlertCircle size={17} />
                    {error}
                  </div>
                )}

              </div>

              {/* RESULT PANEL */}
              <div className="panel result-panel">

                <div className="panel-heading">
                  <div>
                    <h3>Analysis Result</h3>
                    <p>AI classification output</p>
                  </div>

                  <div className="result-icon">
                    <Scan size={21} />
                  </div>
                </div>

                {!result ? (
                  <div className="empty-result">
                    <div className="result-placeholder">
                      <Recycle size={42} />
                    </div>

                    <strong>Waiting for analysis</strong>

                    <p>
                      Your prediction will appear here
                      after image analysis.
                    </p>
                  </div>
                ) : (
                  <div className="result-content">

                    <div className="result-success">
                      <CheckCircle size={20} />
                      {result.detection}
                    </div>

                    <span className="result-label">
                      PREDICTED CATEGORY
                    </span>

                    <h2 className="prediction-name">
                      {result.prediction}
                    </h2>

                    {result.confidence !== null && (
                      <div className="confidence-box">
                        <div className="confidence-heading">
                          <span>
                            Classifier confidence score
                          </span>

                          <strong>
                            {result.confidence}%
                          </strong>
                        </div>

                        <div className="progress-track">
                          <div
                            className="progress-fill"
                            style={{
                              width: `${result.confidence}%`
                            }}
                          />
                        </div>
                      </div>
                    )}

                    <p className="result-message">
                      {result.message}
                    </p>

                    <button
                      className="new-analysis"
                      onClick={resetAnalysis}
                    >
                      Analyze Another Image
                    </button>

                  </div>
                )}
              </div>

            </section>

            {/* PROCESS INFORMATION */}
            <section className="info-strip">

              <div>
                <span className="info-number">01</span>
                <div>
                  <strong>Waste Detection</strong>
                  <p>SVM identifies waste images.</p>
                </div>
              </div>

              <div>
                <span className="info-number">02</span>
                <div>
                  <strong>Classification</strong>
                  <p>Random Forest predicts the category.</p>
                </div>
              </div>

              <div>
                <span className="info-number">03</span>
                <div>
                  <strong>Smart Results</strong>
                  <p>View category and confidence score.</p>
                </div>
              </div>

            </section>
          </>
        )}

        {/* HISTORY PAGE */}
        {page === "history" && (
          <section className="panel history-panel">

            <div className="panel-heading">
              <div>
                <h3>Recent Predictions</h3>
                <p>
                  Your prediction records saved in MySQL database.
                </p>
              </div>

              <button
                className="action-button secondary"
                onClick={fetchHistory}
                disabled={historyLoading}
              >
                <RefreshCw size={17} />
                Refresh
              </button>
            </div>

            {historyLoading ? (
              <div className="empty-result">
                <RefreshCw size={35} />
                <strong>Loading history...</strong>
              </div>
            ) : historyError ? (
              <div className="error-message">
                <AlertCircle size={17} />
                {historyError}
              </div>
            ) : history.length === 0 ? (
              <div className="empty-result">
                <History size={42} />
                <strong>No predictions yet</strong>
                <p>
                  Your completed image analyses will appear here.
                </p>
              </div>
            ) : (
              <div className="table-wrap">
                <table>
                  <thead>
                    <tr>
                      <th>Image</th>
                      <th>Detection</th>
                      <th>Prediction</th>
                      <th>Confidence</th>
                      <th>Date</th>
                    </tr>
                  </thead>

                  <tbody>
                    {history.map(item => (
                      <tr key={item.id}>
                        <td>{item.name}</td>
                        <td>{item.detection}</td>
                        <td>
                          <strong>{item.prediction}</strong>
                        </td>
                        <td>
                          {item.confidence === null
                            ? "N/A"
                            : `${Number(
                                item.confidence
                              ).toFixed(2)}%`
                          }
                        </td>
                        <td>{item.date}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}

            {!historyLoading &&
              !historyError &&
              history.length > 0 && (
                <p className="history-count">
                  Total saved predictions: {history.length}
                </p>
              )}

          </section>
        )}

        {/* ABOUT PAGE */}
        {page === "about" && (
          <section className="panel about-panel">

            <div className="about-symbol">
              <Recycle size={45} />
            </div>

            <h2>Smart Waste Management System</h2>

            <p>
              This project uses traditional Machine Learning
              to detect waste and classify it into six categories
              using image features.
            </p>

            <div className="about-grid">
              <div>
                <strong>Stage 1</strong>
                <h3>SVM</h3>
                <p>Detects waste versus non-waste.</p>
              </div>

              <div>
                <strong>Stage 2</strong>
                <h3>Random Forest</h3>
                <p>Classifies six waste categories.</p>
              </div>

              <div>
                <strong>Feature Extraction</strong>
                <h3>HOG, LBP, HSV</h3>
                <p>Extracts image features for ML models.</p>
              </div>
            </div>

            {/* CATEGORIES FROM MYSQL DATABASE */}
            <h3>Supported Categories</h3>

            {categoriesLoading ? (
              <p>Loading categories from database...</p>
            ) : categoriesError ? (
              <div className="error-message">
                <AlertCircle size={17} />
                {categoriesError}
              </div>
            ) : categories.length === 0 ? (
              <p>No categories found in database.</p>
            ) : (
              <div className="category-list">
                {categories.map(category => (
                  <span
                    className="category-tag"
                    key={category.id}
                  >
                    {category.category_name}
                  </span>
                ))}
              </div>
            )}

          </section>
        )}

        {/* FOOTER */}
        <footer className="footer">
          Smart Waste Management System
          <span>•</span>
          React + FastAPI + MySQL + Machine Learning
        </footer>

      </main>
    </div>
  );
}

export default App;
