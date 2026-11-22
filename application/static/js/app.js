let activeSample = "";
let uploadedBase64 = null;
let currentResult = null;
let activeVisTab = "annotated";
let activeOcrEngine = "paddle";

document.addEventListener("DOMContentLoaded", async () => {
  setupEventListeners();
  await loadModels();
  await loadSamples();
});

function setupEventListeners() {
  // OCR engine selector
  document.querySelectorAll(".radio-card").forEach(card => {
    card.addEventListener("click", () => {
      document.querySelectorAll(".radio-card").forEach(c => c.classList.remove("active"));
      card.classList.add("active");
      activeOcrEngine = card.dataset.engine;
    });
  });

  // Confidence slider
  const confSlider = document.getElementById("conf-slider");
  const confVal = document.getElementById("conf-val");
  confSlider.addEventListener("input", (e) => {
    confVal.textContent = parseFloat(e.target.value).toFixed(2);
  });

  // Padding slider
  const padSlider = document.getElementById("padding-slider");
  const padVal = document.getElementById("padding-val");
  padSlider.addEventListener("input", (e) => {
    padVal.textContent = e.target.value + " px";
  });

  // File Upload & Drag-Drop
  const dropzone = document.getElementById("dropzone");
  const fileInput = document.getElementById("file-input");

  dropzone.addEventListener("click", () => fileInput.click());
  fileInput.addEventListener("change", (e) => {
    if (e.target.files && e.target.files[0]) {
      handleFileUpload(e.target.files[0]);
    }
  });

  dropzone.addEventListener("dragover", (e) => {
    e.preventDefault();
    dropzone.classList.add("dragover");
  });

  dropzone.addEventListener("dragleave", () => {
    dropzone.classList.remove("dragover");
  });

  dropzone.addEventListener("drop", (e) => {
    e.preventDefault();
    dropzone.classList.remove("dragover");
    if (e.dataTransfer.files && e.dataTransfer.files[0]) {
      handleFileUpload(e.dataTransfer.files[0]);
    }
  });

  // Visualization Tabs
  document.getElementById("tab-annotated").addEventListener("click", () => switchVisTab("annotated"));
  document.getElementById("tab-original").addEventListener("click", () => switchVisTab("original"));

  // Copy button
  document.getElementById("copy-btn").addEventListener("click", copyAddressText);

  // Submit Run Button
  document.getElementById("run-btn").addEventListener("click", runExtraction);
}

async function loadModels() {
  try {
    const res = await fetch("/api/models");
    const data = await res.json();
    const select = document.getElementById("model-select");
    select.innerHTML = "";

    data.models.forEach((m, idx) => {
      const opt = document.createElement("option");
      opt.value = m.path;
      opt.textContent = `${m.name} [${m.type}]`;
      if (m.default || idx === 0) {
        opt.selected = true;
      }
      select.appendChild(opt);
    });

    select.addEventListener("change", updateModelBadge);
    updateModelBadge();
  } catch (err) {
    console.error("Failed to load models:", err);
  }
}

function updateModelBadge() {
  const select = document.getElementById("model-select");
  const selectedText = select.options[select.selectedIndex]?.text || "";
  const badge = document.getElementById("model-badge");
  if (selectedText.includes("Faster R-CNN")) {
    badge.textContent = "Two-Stage RoIAlign";
    badge.className = "badge badge-purple";
  } else {
    badge.textContent = "Single-Stage NMS-Free";
    badge.className = "badge badge-blue";
  }
}

async function loadSamples() {
  try {
    const res = await fetch("/api/samples");
    const data = await res.json();
    const container = document.getElementById("samples-scroll");
    container.innerHTML = "";

    // Featured samples first
    const featured = ["img96.png", "img92.jpg", "img100.png", "img101.png", "img105.png"];
    const sorted = [
      ...featured.filter(s => data.samples.includes(s)),
      ...data.samples.filter(s => !featured.includes(s))
    ];

    sorted.forEach((sample, idx) => {
      const pill = document.createElement("div");
      pill.className = "sample-pill";
      pill.textContent = sample;
      pill.addEventListener("click", () => selectSample(sample, pill));
      container.appendChild(pill);

      // Default select the first sample (e.g. img96.png)
      if (idx === 0) {
        selectSample(sample, pill);
      }
    });
  } catch (err) {
    console.error("Failed to load samples:", err);
  }
}

function selectSample(filename, pillElem) {
  document.querySelectorAll(".sample-pill").forEach(p => p.classList.remove("active"));
  if (pillElem) pillElem.classList.add("active");

  activeSample = filename;
  uploadedBase64 = null;

  const previewImg = document.getElementById("display-img");
  const sampleUrl = `/sample_image?name=${encodeURIComponent(filename)}`;
  previewImg.src = sampleUrl;
  previewImg.dataset.originalSrc = sampleUrl;
  previewImg.style.display = "block";
  document.getElementById("empty-preview").style.display = "none";

  document.getElementById("input-status").textContent = `Ảnh mẫu: ${filename}`;
}

function handleFileUpload(file) {
  if (!file.type.startsWith("image/")) {
    alert("Vui lòng chọn file hình ảnh (.jpg, .png, .webp)");
    return;
  }

  const reader = new FileReader();
  reader.onload = (e) => {
    uploadedBase64 = e.target.result;
    activeSample = "";
    document.querySelectorAll(".sample-pill").forEach(p => p.classList.remove("active"));

    const previewImg = document.getElementById("display-img");
    previewImg.src = uploadedBase64;
    previewImg.dataset.originalSrc = uploadedBase64;
    previewImg.style.display = "block";
    document.getElementById("empty-preview").style.display = "none";

    document.getElementById("input-status").textContent = `Tải lên: ${file.name} (${Math.round(file.size/1024)} KB)`;
  };
  reader.readAsDataURL(file);
}

function switchVisTab(tab) {
  activeVisTab = tab;
  const tabAnnotated = document.getElementById("tab-annotated");
  const tabOriginal = document.getElementById("tab-original");
  const imgElem = document.getElementById("display-img");

  if (tab === "annotated") {
    tabAnnotated.classList.add("active");
    tabOriginal.classList.remove("active");
    if (currentResult && currentResult.visualized_image) {
      imgElem.src = currentResult.visualized_image;
    }
  } else {
    tabOriginal.classList.add("active");
    tabAnnotated.classList.remove("active");
    imgElem.src = imgElem.dataset.originalSrc || "";
  }
}

async function runExtraction() {
  if (!activeSample && !uploadedBase64) {
    alert("Vui lòng chọn một ảnh mẫu hoặc tải ảnh biển hiệu lên!");
    return;
  }

  const runBtn = document.getElementById("run-btn");
  const overlay = document.getElementById("loading-overlay");
  const modelSelect = document.getElementById("model-select");
  const confSlider = document.getElementById("conf-slider");
  const padSlider = document.getElementById("padding-slider");

  runBtn.disabled = true;
  overlay.classList.add("active");

  const payload = {
    weights_path: modelSelect.value,
    ocr_engine: activeOcrEngine,
    conf: parseFloat(confSlider.value),
    padding: parseInt(padSlider.value),
  };

  if (activeSample) {
    payload.sample_name = activeSample;
  } else {
    payload.image_base64 = uploadedBase64;
  }

  try {
    const res = await fetch("/api/extract", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload)
    });

    const data = await res.json();
    if (!res.ok || data.error) {
      throw new Error(data.error || "Lỗi khi trích xuất địa chỉ");
    }

    currentResult = data;
    renderResults(data);

  } catch (err) {
    alert("Có lỗi xảy ra: " + err.message);
  } finally {
    runBtn.disabled = false;
    overlay.classList.remove("active");
  }
}

function renderResults(data) {
  // Stats
  document.getElementById("stat-latency").textContent = `⚡ ${data.latency_ms} ms`;
  document.getElementById("stat-engine").textContent = `OCR: ${data.engine.toUpperCase()}`;
  document.getElementById("stat-model").textContent = `Model: ${data.model_type}`;

  const statusPill = document.getElementById("stat-status");
  if (data.status === "success" && data.address) {
    statusPill.textContent = "✅ Tìm thấy địa chỉ";
    statusPill.style.color = "#16a34a";
  } else {
    statusPill.textContent = "⚠️ Không tìm thấy địa chỉ";
    statusPill.style.color = "#dc2626";
  }

  // Address text box
  const addressCard = document.getElementById("extracted-card");
  const addressText = document.getElementById("extracted-address");
  const copyBtn = document.getElementById("copy-btn");

  if (data.address) {
    addressCard.className = "extracted-box";
    addressText.textContent = data.address;
    copyBtn.style.display = "block";
  } else {
    addressCard.className = "extracted-box empty";
    addressText.textContent = "Không tìm thấy banner/hộp địa chỉ hợp lệ theo ngưỡng tự tin hiện tại.";
    copyBtn.style.display = "none";
  }

  // Render annotated image
  if (data.visualized_image) {
    switchVisTab("annotated");
  }

  // Render detections table
  const tbody = document.getElementById("detections-body");
  tbody.innerHTML = "";

  if (data.detections && data.detections.length > 0) {
    document.getElementById("detections-section").style.display = "block";
    data.detections.forEach((det, idx) => {
      const tr = document.createElement("tr");
      const confPct = Math.round(det.confidence * 100);

      tr.innerHTML = `
        <td><strong>#${idx + 1}</strong></td>
        <td>
          <div>${det.cleaned_text || "<em>(Không nhận diện được ký tự)</em>"}</div>
          <small style="color:#64748b; font-size: 0.75rem;">Box: [${det.box.join(", ")}]</small>
        </td>
        <td>
          <div style="font-weight:600; color:${confPct > 50 ? '#16a34a' : '#d97706'}">${confPct}%</div>
          <div class="confidence-bar-bg">
            <div class="confidence-bar-fill" style="width: ${confPct}%"></div>
          </div>
        </td>
      `;
      tbody.appendChild(tr);
    });
  } else {
    document.getElementById("detections-section").style.display = "none";
  }
}

function copyAddressText() {
  const text = document.getElementById("extracted-address").textContent;
  if (!text) return;
  navigator.clipboard.writeText(text).then(() => {
    const btn = document.getElementById("copy-btn");
    const orig = btn.textContent;
    btn.textContent = "✓ Đã chép!";
    setTimeout(() => { btn.textContent = orig; }, 1800);
  });
}
