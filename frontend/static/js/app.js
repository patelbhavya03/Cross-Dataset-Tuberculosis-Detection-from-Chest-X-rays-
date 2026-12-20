/* Screening page interaction module: upload, preview, POST /predict, Grad-CAM slider. */
(function () {
  "use strict";

  document.addEventListener("DOMContentLoaded", function () {
    const dropzone = document.getElementById("dropzone");
    if (!dropzone) return;

    const fileInput = document.getElementById("file-input");
    const previewWrap = document.getElementById("preview-wrap");
    const previewImg = document.getElementById("preview-img");
    const analyzeBtn = document.getElementById("analyze-btn");
    const clearBtn = document.getElementById("clear-btn");
    const errorBox = document.getElementById("error-box");
    const errorText = document.getElementById("error-text");
    const skeleton = document.getElementById("result-skeleton");
    const emptyState = document.getElementById("result-empty");
    const resultCard = document.getElementById("result-card");
    const probValue = document.getElementById("prob-value");
    const probLabel = document.getElementById("prob-label");
    const probBar = document.getElementById("prob-bar");
    const camOriginal = document.getElementById("cam-original");
    const camOverlay = document.getElementById("cam-overlay");
    const camSlider = document.getElementById("cam-slider");
    const camOpacityVal = document.getElementById("cam-opacity-val");
    const oodAlert = document.getElementById("ood-alert");
    const oodText = document.getElementById("ood-text");
    const confNote = document.getElementById("confidence-note");
    const metaVersion = document.getElementById("meta-version");
    const metaLatency = document.getElementById("meta-latency");
    const metaOod = document.getElementById("meta-ood");

    let selectedFile = null;

    function showError(msg) {
      errorText.textContent = msg;
      errorBox.classList.remove("hidden");
    }

    function hideError() {
      errorBox.classList.add("hidden");
    }

    function resetResult() {
      skeleton.classList.add("hidden");
      resultCard.classList.add("hidden");
      emptyState.classList.remove("hidden");
    }

    function setFile(file) {
      hideError();
      if (!file) return;
      selectedFile = file;
      const reader = new FileReader();
      reader.onload = function (ev) {
        previewImg.src = ev.target.result;
        previewWrap.classList.remove("hidden");
      };
      reader.readAsDataURL(file);
      analyzeBtn.disabled = false;
      clearBtn.classList.remove("hidden");
    }

    dropzone.addEventListener("click", () => fileInput.click());
    dropzone.addEventListener("keydown", (e) => {
      if (e.key === "Enter" || e.key === " ") {
        e.preventDefault();
        fileInput.click();
      }
    });

    fileInput.addEventListener("change", () => {
      if (fileInput.files && fileInput.files[0]) {
        setFile(fileInput.files[0]);
      }
    });

    ["dragenter", "dragover"].forEach((evt) => {
      dropzone.addEventListener(evt, (e) => {
        e.preventDefault();
        dropzone.classList.add("dragover");
      });
    });

    ["dragleave", "drop"].forEach((evt) => {
      dropzone.addEventListener(evt, (e) => {
        e.preventDefault();
        dropzone.classList.remove("dragover");
      });
    });

    dropzone.addEventListener("drop", (e) => {
      const files = e.dataTransfer && e.dataTransfer.files;
      if (files && files[0]) {
        setFile(files[0]);
      }
    });

    clearBtn.addEventListener("click", () => {
      selectedFile = null;
      fileInput.value = "";
      previewWrap.classList.add("hidden");
      previewImg.src = "";
      analyzeBtn.disabled = true;
      clearBtn.classList.add("hidden");
      hideError();
      resetResult();
    });

    camSlider.addEventListener("input", () => {
      const pct = Number(camSlider.value);
      camOverlay.style.opacity = String(pct / 100);
      camOpacityVal.textContent = `${pct}%`;
    });

    analyzeBtn.addEventListener("click", async () => {
      if (!selectedFile) return;
      hideError();
      emptyState.classList.add("hidden");
      resultCard.classList.add("hidden");
      skeleton.classList.remove("hidden");
      analyzeBtn.disabled = true;

      const formData = new FormData();
      formData.append("file", selectedFile);

      try {
        const resp = await fetch("/predict", { method: "POST", body: formData });
        const data = await resp.json();
        if (!resp.ok) {
          throw new Error(data.detail || `Request failed (${resp.status})`);
        }

        const pct = Math.round(data.tb_probability * 1000) / 10;
        probValue.textContent = `${pct.toFixed(1)}%`;
        probLabel.textContent = data.label;
        probBar.style.width = `${Math.min(Math.max(pct, 2), 100)}%`;

        camOriginal.src = `data:image/png;base64,${data.original_image_base64}`;
        camOverlay.src = `data:image/png;base64,${data.gradcam_overlay_base64}`;
        camOverlay.style.opacity = String(Number(camSlider.value) / 100);

        if (data.is_ood) {
          oodText.textContent =
            `This image looks different from the training hospital distribution ` +
            `(OOD score ${data.ood_score.toFixed(2)} > ${data.ood_threshold.toFixed(2)}). ` +
            `Interpret the model output with extra caution.`;
          oodAlert.classList.remove("hidden");
        } else {
          oodAlert.classList.add("hidden");
        }

        confNote.textContent = data.confidence_note;
        metaVersion.textContent = `Model: ${data.model_version}`;
        metaLatency.textContent = `Latency: ${data.latency_ms} ms`;
        metaOod.textContent = `OOD score: ${data.ood_score.toFixed(2)}`;

        skeleton.classList.add("hidden");
        resultCard.classList.remove("hidden");
        if (window.lucide) {
          window.lucide.createIcons();
        }
      } catch (err) {
        skeleton.classList.add("hidden");
        emptyState.classList.remove("hidden");
        showError(err.message || "Could not analyze this image. Please try a PNG or JPEG X-ray.");
      } finally {
        analyzeBtn.disabled = !selectedFile;
      }
    });
  });
})();
