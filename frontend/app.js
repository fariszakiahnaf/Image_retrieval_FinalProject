/* ==========================================================================
   CBIR Motif Batik Nitik — Interactive Frontend, 3D Flip UI & Guided Auto Demo
   ========================================================================== */

const TAB_ORDER = ["search", "gallery", "experiments", "architecture"];
const TAB_LABELS = {
  search: "Pencarian Citra",
  gallery: "Galeri Motif",
  experiments: "Hasil Eksperimen",
  architecture: "Arsitektur & Setup",
};

const state = {
  activeTab: "search",
  isFlipping: false,
  models: {},
  scenarios: {},
  selectedFile: null,
  selectedGalleryId: null,
  transform: "asli",
  galleryItems: [],
  galleryOffset: 0,
  galleryTotal: 0,
  galleryLimit: 48,
  experimentsData: null,
  table4ModelFilter: "ALL",
  lastSearchResults: null,
};

const $ = (sel) => document.querySelector(sel);
const $$ = (sel) => Array.from(document.querySelectorAll(sel));

function showLoading(show) {
  const toast = $("#loadingToast");
  if (toast) toast.classList.toggle("hidden", !show);
}

function fmtNum(v, digits = 2) {
  if (v === null || v === undefined) return "-";
  return Number(v).toFixed(digits).replace(".", ",");
}

function fmtTime(sec) {
  const s = Math.max(0, Math.round(sec));
  const m = Math.floor(s / 60);
  const rem = s % 60;
  return `${String(m).padStart(2, "0")}:${String(rem).padStart(2, "0")}`;
}

function wait(ms) {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

/* --------------------------------------------------------------------------
   Subtle 3D Hero Spatial Parallax (Visual Depth Only)
   -------------------------------------------------------------------------- */
(function initHero3DParallax() {
  const hero = $("#heroSection");
  if (!hero) return;
  let rafId = null;
  let targetX = 0;
  let targetY = 0;

  hero.addEventListener("pointermove", (e) => {
    const rect = hero.getBoundingClientRect();
    if (!rect.width || !rect.height) return;
    targetX = ((e.clientX - rect.left) / rect.width - 0.5) * 2;
    targetY = ((e.clientY - rect.top) / rect.height - 0.5) * 2;
    if (rafId) return;
    rafId = requestAnimationFrame(() => {
      hero.style.setProperty("--hero-rx", targetX.toFixed(3));
      hero.style.setProperty("--hero-ry", targetY.toFixed(3));
      hero.style.setProperty("--hero-px", targetX.toFixed(3));
      rafId = null;
    });
  });

  hero.addEventListener("pointerleave", () => {
    hero.style.setProperty("--hero-rx", "0");
    hero.style.setProperty("--hero-ry", "0");
    hero.style.setProperty("--hero-px", "0");
  });
})();

/* --------------------------------------------------------------------------
   3D Flip Interface Transitions Between Tabs
   -------------------------------------------------------------------------- */
function syncTabButtons(tabName) {
  $$(".nav-tab").forEach((btn) => {
    const active = btn.dataset.tab === tabName;
    btn.classList.toggle("active", active);
    btn.setAttribute("aria-selected", active ? "true" : "false");
  });
  $$(".chrome-tab").forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.tab === tabName);
  });
  const crumb = $("#activeTabBreadcrumb");
  if (crumb) crumb.textContent = TAB_LABELS[tabName] || tabName;
}

function scrollToWorkspace() {
  requestAnimationFrame(() => {
    const ws = $("#workspaceWindow");
    if (!ws) return;
    const topbar = $("#mainTopbar");
    const hero = $(".hero-section");
    const navBottom = topbar ? Math.max(topbar.getBoundingClientRect().bottom, 58) : 58;
    const currentScroll =
      window.scrollY || document.documentElement.scrollTop || document.body.scrollTop || 0;
    const wsTopDoc = ws.getBoundingClientRect().top + currentScroll;
    const heroBottomDoc = hero ? hero.getBoundingClientRect().bottom + currentScroll : wsTopDoc;
    // Scroll cleanly past the hero batik divider so nothing peeks beneath the sticky navbar
    const targetY = Math.max(0, Math.max(wsTopDoc - navBottom + 4, heroBottomDoc - navBottom + 10));
    window.scrollTo({ top: targetY, behavior: "smooth" });
  });
}

async function switchTab(tabName, { skipFlip = false, scrollWorkspace = false } = {}) {
  if (!TAB_ORDER.includes(tabName)) return;
  if (tabName === state.activeTab) {
    if (scrollWorkspace) {
      scrollToWorkspace();
    }
    return;
  }

  const oldIdx = TAB_ORDER.indexOf(state.activeTab);
  const newIdx = TAB_ORDER.indexOf(tabName);
  const dir = newIdx >= oldIdx ? "next" : "prev";
  const stage = $("#interfaceFlipStage");

  state.activeTab = tabName;
  syncTabButtons(tabName);

  if (skipFlip || !stage) {
    $$(".tab-panel").forEach((panel) => {
      panel.classList.toggle("active", panel.id === `tab-${tabName}`);
    });
    return;
  }

  // Clean any in-flight flip classes
  stage.classList.remove("flip-out-next", "flip-in-next", "flip-out-prev", "flip-in-prev");
  void stage.offsetWidth;

  stage.classList.add(`flip-out-${dir}`);
  await wait(215);

  $$(".tab-panel").forEach((panel) => {
    panel.classList.toggle("active", panel.id === `tab-${tabName}`);
  });

  stage.classList.remove(`flip-out-${dir}`);
  void stage.offsetWidth;
  stage.classList.add(`flip-in-${dir}`);

  if (scrollWorkspace && !autoDemo.running) {
    scrollToWorkspace();
  }

  await wait(365);
  stage.classList.remove(`flip-in-${dir}`);
}

$$(".nav-tab, .chrome-tab").forEach((btn) => {
  btn.addEventListener("click", () => {
    if (autoDemo.running) stopAutoDemo();
    switchTab(btn.dataset.tab, { scrollWorkspace: true });
  });
});

// Hero & Floating Card Interactive Shortcuts
$("#heroStartSearchBtn")?.addEventListener("click", () => {
  if (autoDemo.running) stopAutoDemo();
  switchTab("search", { scrollWorkspace: true });
});

$$("[data-jump-tab]").forEach((cardBtn) => {
  cardBtn.addEventListener("click", async () => {
    if (autoDemo.running) stopAutoDemo();
    await switchTab(cardBtn.dataset.jumpTab, { scrollWorkspace: true });
  });
});

$("#floatScaleTestCard")?.addEventListener("click", async () => {
  if (autoDemo.running) stopAutoDemo();
  await switchTab("search", { scrollWorkspace: true });
  if (!state.selectedFile && state.selectedGalleryId === null) {
    const firstSample = $(".sample-thumb");
    if (firstSample) {
      selectGalleryQuery(
        Number(firstSample.dataset.id),
        firstSample.dataset.name,
        firstSample.dataset.url
      );
    }
  }
  $("#modelSelect").value = "M3";
  $("#scenarioSelect").value = "S2";
  updateModelDescription();
  setTransformPill("skala1.25");
  await runSearch();
});

// Mini 3D Flip on Architecture Cards
$$("[data-flip-btn]").forEach((btn) => {
  btn.addEventListener("click", (e) => {
    e.stopPropagation();
    const card = btn.closest(".mini-flip-card");
    if (card) card.classList.toggle("is-flipped");
  });
});

$$("[data-select-model]").forEach((btn) => {
  btn.addEventListener("click", async () => {
    if (autoDemo.running) stopAutoDemo();
    const m = btn.dataset.selectModel;
    const s = btn.dataset.selectScenario || "S2";
    $("#modelSelect").value = m;
    $("#scenarioSelect").value = s;
    updateModelDescription();
    await switchTab("search", { scrollWorkspace: true });
    if (!state.selectedFile && state.selectedGalleryId === null) {
      const firstSample = $(".sample-thumb");
      if (firstSample) {
        selectGalleryQuery(
          Number(firstSample.dataset.id),
          firstSample.dataset.name,
          firstSample.dataset.url
        );
      }
    }
    await runSearch();
  });
});

/* --------------------------------------------------------------------------
   System Status & Initial Load
   -------------------------------------------------------------------------- */
async function loadStatus() {
  const res = await fetch("/api/status");
  const data = await res.json();

  data.models.forEach((m) => (state.models[m.key] = m));
  data.scenarios.forEach((s) => (state.scenarios[s.key] = s));
  updateModelDescription();

  const sys = data.system;
  const pill = $("#engineStatusPill");
  const text = $("#engineStatusText");

  if (sys.engine_mode === "tensorflow") {
    pill.classList.add("production");
    text.textContent = `TensorFlow CBAM (${sys.gallery_count} citra)`;
  } else {
    pill.classList.remove("production");
    text.textContent = `Mode Demo (${sys.gallery_count} citra)`;
  }

  $("#systemStatusDetails").innerHTML = `
    <div class="status-box">
      <span>Engine Inferensi</span>
      <strong>${sys.engine_mode === "tensorflow" ? "TensorFlow + Bobot Colab (skor pra-hitung)" : "Demo (OpenCV Fallback)"}</strong>
    </div>
    <div class="status-box">
      <span>Sumber Dataset</span>
      <strong>${sys.dataset_mode === "real" ? `Batik Nitik 960 (${sys.gallery_count} citra asli)` : "Galeri Demo Prosedural"}</strong>
    </div>
    <div class="status-box">
      <span>Total Galeri &amp; Kelas</span>
      <strong>${sys.gallery_count} citra &middot; ${sys.class_count} kelas</strong>
    </div>
    <div class="status-box">
      <span>Bobot .h5 Terdeteksi</span>
      <strong>${sys.weights_found.length > 0 ? sys.weights_found.length + " file" : "Belum ada (0)"}</strong>
    </div>
  `;
}

function updateModelDescription() {
  const mkey = $("#modelSelect").value;
  const m = state.models[mkey];
  if (m) {
    $("#modelDesc").textContent = `${m.description} (${m.params} parameter)`;
  }
}

$("#modelSelect").addEventListener("change", () => {
  updateModelDescription();
  if (!autoDemo.running && (state.selectedFile || state.selectedGalleryId !== null)) {
    runSearch();
  }
});

$("#scenarioSelect").addEventListener("change", () => {
  if (!autoDemo.running && (state.selectedFile || state.selectedGalleryId !== null)) {
    runSearch();
  }
});

/* --------------------------------------------------------------------------
   Sample Queries, Hero Decorative Thumbs & Dropzone
   -------------------------------------------------------------------------- */
async function loadSampleStrip() {
  const res = await fetch("/api/gallery?limit=120&offset=0");
  const data = await res.json();
  const items = data.items || [];
  if (!items.length) return;

  const shuffled = [...items].sort(() => Math.random() - 0.5);
  const picked = [];
  const seenClasses = new Set();
  for (const it of shuffled) {
    if (!seenClasses.has(it.class_name)) {
      picked.push(it);
      seenClasses.add(it.class_name);
    }
    if (picked.length >= 8) break;
  }

  const strip = $("#sampleStrip");
  strip.innerHTML = picked
    .map(
      (it) => `
      <button type="button" class="sample-thumb" data-id="${it.id}" data-name="${it.filename}" data-url="${it.image_url}" title="${it.class_name}">
        <img src="${it.image_url}" alt="${it.class_name}" loading="lazy" />
      </button>
    `
    )
    .join("");

  strip.querySelectorAll(".sample-thumb").forEach((btn) => {
    btn.addEventListener("click", () => {
      if (autoDemo.running) stopAutoDemo();
      selectGalleryQuery(Number(btn.dataset.id), btn.dataset.name, btn.dataset.url);
      runSearch();
    });
  });

  // Populate decorative hero floating thumbnails
  const floatThumbs = $("#heroFloatThumbs");
  if (floatThumbs && picked.length >= 3) {
    floatThumbs.innerHTML = picked
      .slice(0, 3)
      .map((it) => `<img src="${it.image_url}" alt="${it.class_name}" loading="lazy" />`)
      .join("");
  }

  const trailerBackdrop = $("#trailerBackdropThumbs");
  if (trailerBackdrop && picked.length >= 3) {
    trailerBackdrop.innerHTML = picked
      .slice(0, 6)
      .map((it) => `<img src="${it.image_url}" alt="" loading="lazy" />`)
      .join("");
  }
}

function selectGalleryQuery(id, filename, imageUrl) {
  state.selectedFile = null;
  state.selectedGalleryId = id;
  $("#queryThumb").src = imageUrl;
  $("#queryName").textContent = filename;
  $("#dropzoneEmpty").classList.add("hidden");
  $("#dropzonePreview").classList.remove("hidden");
  $$(".sample-thumb").forEach((b) => b.classList.toggle("active", Number(b.dataset.id) === id));
}

function selectFileQuery(file) {
  state.selectedFile = file;
  state.selectedGalleryId = null;
  const url = URL.createObjectURL(file);
  $("#queryThumb").src = url;
  $("#queryName").textContent = file.name;
  $("#dropzoneEmpty").classList.add("hidden");
  $("#dropzonePreview").classList.remove("hidden");
  $$(".sample-thumb").forEach((b) => b.classList.remove("active"));
}

function setTransformPill(transformKey) {
  state.transform = transformKey;
  $$("#transformPills .pill").forEach((p) => {
    p.classList.toggle("active", p.dataset.transform === transformKey);
  });
}

const dropzone = $("#dropzone");
const fileInput = $("#fileInput");

dropzone.addEventListener("click", (e) => {
  if (e.target.id === "clearQueryBtn") return;
  if (autoDemo.running) stopAutoDemo();
  fileInput.click();
});

dropzone.addEventListener("dragover", (e) => {
  e.preventDefault();
  dropzone.classList.add("dragover");
});

dropzone.addEventListener("dragleave", () => dropzone.classList.remove("dragover"));

dropzone.addEventListener("drop", (e) => {
  e.preventDefault();
  dropzone.classList.remove("dragover");
  if (autoDemo.running) stopAutoDemo();
  const f = e.dataTransfer.files[0];
  if (f && f.type.startsWith("image/")) {
    selectFileQuery(f);
    runSearch();
  }
});

fileInput.addEventListener("change", () => {
  const f = fileInput.files[0];
  if (f) {
    selectFileQuery(f);
    runSearch();
  }
});

$("#clearQueryBtn").addEventListener("click", (e) => {
  e.stopPropagation();
  if (autoDemo.running) stopAutoDemo();
  state.selectedFile = null;
  state.selectedGalleryId = null;
  fileInput.value = "";
  $("#dropzoneEmpty").classList.remove("hidden");
  $("#dropzonePreview").classList.add("hidden");
  $$(".sample-thumb").forEach((b) => b.classList.remove("active"));
});

$("#shuffleSamplesBtn").addEventListener("click", () => {
  if (autoDemo.running) stopAutoDemo();
  loadSampleStrip();
});

$("#topKRange").addEventListener("input", (e) => {
  $("#topKValue").textContent = e.target.value;
});

$("#topKRange").addEventListener("change", () => {
  if (!autoDemo.running && (state.selectedFile || state.selectedGalleryId !== null)) {
    runSearch();
  }
});

$$("#transformPills .pill").forEach((btn) => {
  btn.addEventListener("click", () => {
    if (autoDemo.running) stopAutoDemo();
    setTransformPill(btn.dataset.transform);
    if (state.selectedFile || state.selectedGalleryId !== null) {
      runSearch();
    }
  });
});

$("#searchBtn").addEventListener("click", () => {
  if (autoDemo.running) stopAutoDemo();
  runSearch();
});

$("#quickDemoBtn").addEventListener("click", () => {
  if (autoDemo.running) stopAutoDemo();
  const firstSample = $(".sample-thumb");
  if (firstSample) {
    selectGalleryQuery(
      Number(firstSample.dataset.id),
      firstSample.dataset.name,
      firstSample.dataset.url
    );
    runSearch();
  }
});

/* --------------------------------------------------------------------------
   Execute CBIR Search
   -------------------------------------------------------------------------- */
async function runSearch() {
  if (!state.selectedFile && state.selectedGalleryId === null) {
    alert("Silakan unggah citra motif batik atau pilih contoh kueri terlebih dahulu.");
    return null;
  }

  const formData = new FormData();
  formData.append("model", $("#modelSelect").value);
  formData.append("scenario", $("#scenarioSelect").value);
  formData.append("top_k", $("#topKRange").value);
  formData.append("transform", state.transform);

  let endpoint = "/api/search";
  if (state.selectedFile) {
    formData.append("file", state.selectedFile);
  } else {
    endpoint = `/api/search/gallery/${state.selectedGalleryId}`;
  }

  const previewFrame = $("#queryPreviewFrame");
  const stepper = $("#workspacePipelineStepper");
  const setStep = (activeStep) => {
    if (!stepper) return;
    stepper.querySelectorAll(".wp-step").forEach((el) => {
      const n = Number(el.dataset.pstep);
      el.classList.toggle("is-active", n === activeStep);
      el.classList.toggle("is-done", n < activeStep);
    });
  };

  const scanStartedAt = performance.now();
  previewFrame?.classList.add("is-scanning");
  stepper?.classList.add("is-processing");
  setStep(1);
  showLoading(true);
  const stepTimer = setTimeout(() => setStep(2), 90);
  const simTimer = setTimeout(() => setStep(3), 200);

  try {
    const res = await fetch(endpoint, { method: "POST", body: formData });
    if (!res.ok) {
      const err = await res.json().catch(() => ({}));
      throw new Error(err.detail || "Terjadi kesalahan saat pencarian.");
    }
    const data = await res.json();
    // Ensure smooth laser scan visibility (~280ms) on instant demo queries
    const elapsed = performance.now() - scanStartedAt;
    if (elapsed < 280 && !window.matchMedia("(prefers-reduced-motion: reduce)").matches) {
      await wait(280 - elapsed);
    }
    setStep(4);
    state.lastSearchResults = data;
    renderSearchResults(data);
    return data;
  } catch (err) {
    if (!autoDemo.running) alert(err.message);
    return null;
  } finally {
    clearTimeout(stepTimer);
    clearTimeout(simTimer);
    previewFrame?.classList.remove("is-scanning");
    stepper?.classList.remove("is-processing");
    showLoading(false);
  }
}

function renderSearchResults(data) {
  $("#emptyResultsState").classList.add("hidden");
  $("#activeResults").classList.remove("hidden");

  $("#resPredictedClass").textContent = data.predicted_class || "-";
  $("#resTimeMs").textContent = `${fmtNum(data.query_time_ms, 2)} ms`;
  $("#resDim").textContent = `${data.model.embedding_dim}-D`;

  if (data.precision_at_k !== null && data.precision_at_k !== undefined) {
    $("#resPrecisionBox").classList.remove("hidden");
    $("#resPrecision").textContent = `${fmtNum(data.precision_at_k, 1)}%`;
  } else {
    $("#resPrecisionBox").classList.remove("hidden");
    $("#resPrecision").textContent = "Kueri Eksternal";
  }

  $("#resConfigBadge").textContent =
    data.engine_mode === "descriptor"
      ? "Unggahan · deskriptor warna-tekstur (bukan CNN)"
      : `${data.model.key} · ${data.scenario.key} · ${data.transform}`;
  $("#prevOriginal").src = data.previews.original;
  $("#prevClahe").src = data.previews.clahe;
  $("#prevProcessed").src = data.previews.processed;
  $("#prevProcessedLabel").textContent = `Input Model (${data.scenario.use_clahe ? "CLAHE" : "Original"} · ${data.transform})`;

  $("#resultsHeading").textContent = `Hasil Peringkat Top-${data.top_k} Motif Paling Mirip`;

  // Trigger staggered fade-in on summary metric cards
  $$("#summaryMetricsFocus .summary-item").forEach((card, idx) => {
    card.classList.remove("stagger-enter");
    card.style.setProperty("--stagger-idx", String(idx));
    void card.offsetWidth;
    card.classList.add("stagger-enter");
  });

  const grid = $("#resultsGrid");
  grid.innerHTML = data.results
    .map((item, idx) => {
      const matchClass = item.is_match === true ? "match-ok" : item.is_match === false ? "match-no" : "";
      const matchTag =
        item.is_match === true
          ? `<span class="match-badge ok">&#10003; Relevan</span>`
          : item.is_match === false
          ? `<span class="match-badge no">&#10007; Beda</span>`
          : "";

      return `
        <article class="result-card ${matchClass} stagger-enter" style="--stagger-idx: ${Math.min(idx, 11)}">
          <div class="result-img-wrap" data-modal-item='${JSON.stringify({
            id: item.id,
            filename: item.filename,
            class_name: item.class_name,
            image_url: item.image_url,
            rank: item.rank,
            similarity: item.similarity,
            similarity_pct: item.similarity_pct,
          }).replace(/'/g, "&#39;")}'>
            <img src="${item.image_url}" alt="${item.class_name}" loading="lazy" />
            <span class="rank-badge">#${item.rank}</span>
            ${matchTag}
          </div>
          <div class="result-body">
            <div class="result-class">${item.class_name}</div>
            <div class="result-file" title="${item.filename}">${item.filename}</div>
            <div class="sim-row">
              <span>Cosine Sim</span>
              <span>${item.similarity.toFixed(4)}</span>
            </div>
            <div class="sim-bar">
              <div class="sim-bar-fill" style="width: ${Math.max(4, item.similarity_pct)}%"></div>
            </div>
            <div class="result-actions-row">
              <button type="button" class="btn-secondary result-action" data-gid="${item.id}" data-name="${item.filename}" data-url="${item.image_url}">
                Jadikan Kueri
              </button>
            </div>
          </div>
        </article>
      `;
    })
    .join("");

  grid.querySelectorAll(".result-action").forEach((btn) => {
    btn.addEventListener("click", () => {
      if (autoDemo.running) stopAutoDemo();
      selectGalleryQuery(Number(btn.dataset.gid), btn.dataset.name, btn.dataset.url);
      runSearch();
      scrollToWorkspace();
    });
  });

  grid.querySelectorAll("[data-modal-item]").forEach((wrap) => {
    wrap.addEventListener("click", () => {
      if (autoDemo.running) return;
      try {
        const info = JSON.parse(wrap.dataset.modalItem);
        openImageModal({
          badge: `Peringkat #${info.rank}`,
          title: info.class_name,
          meta: `File: ${info.filename}`,
          imageUrl: info.image_url,
          similarity: info.similarity,
          similarityPct: info.similarity_pct,
          galleryId: info.id,
          filename: info.filename,
        });
      } catch (_) {}
    });
  });
}

/* --------------------------------------------------------------------------
   Interactive Image Lightbox Modal
   -------------------------------------------------------------------------- */
let modalQueryCandidate = null;

function openImageModal({ badge, title, meta, imageUrl, similarity, similarityPct, galleryId, filename }) {
  $("#modalBadge").textContent = badge || "Inspeksi Citra";
  $("#modalTitle").textContent = title || "Motif Batik Nitik";
  $("#modalMeta").textContent = meta || "";
  $("#modalImg").src = imageUrl;

  if (typeof similarity === "number") {
    $("#modalSimWrap").classList.remove("hidden");
    $("#modalSimScore").textContent = similarity.toFixed(4);
    $("#modalSimBar").style.width = `${Math.max(5, similarityPct || similarity * 100)}%`;
  } else {
    $("#modalSimWrap").classList.add("hidden");
  }

  if (galleryId !== undefined && galleryId !== null) {
    modalQueryCandidate = { id: galleryId, filename, imageUrl };
    $("#modalUseAsQueryBtn").classList.remove("hidden");
  } else {
    modalQueryCandidate = null;
    $("#modalUseAsQueryBtn").classList.add("hidden");
  }

  $("#imageModal").classList.remove("hidden");
}

function closeImageModal() {
  $("#imageModal").classList.add("hidden");
}

$("#closeModalBtn")?.addEventListener("click", closeImageModal);
$("#modalDoneBtn")?.addEventListener("click", closeImageModal);
$("#imageModal")?.addEventListener("click", (e) => {
  if (e.target.id === "imageModal") closeImageModal();
});

$("#modalUseAsQueryBtn")?.addEventListener("click", async () => {
  if (!modalQueryCandidate) return;
  const { id, filename, imageUrl } = modalQueryCandidate;
  closeImageModal();
  selectGalleryQuery(id, filename, imageUrl);
  await switchTab("search");
  runSearch();
});

$$(".preprocess-item").forEach((fig) => {
  fig.addEventListener("click", () => {
    if (autoDemo.running) return;
    const imgEl = $(`#${fig.dataset.inspect}`);
    if (!imgEl || !imgEl.src) return;
    openImageModal({
      badge: "Inspeksi Praproses",
      title: fig.querySelector("figcaption")?.textContent || "Praproses Citra",
      meta: fig.dataset.caption || "",
      imageUrl: imgEl.src,
    });
  });
});

/* --------------------------------------------------------------------------
   Gallery Browser Tab
   -------------------------------------------------------------------------- */
async function loadGallery(reset = true) {
  if (reset) {
    state.galleryOffset = 0;
    $("#galleryGrid").innerHTML = "";
  }
  const cls = $("#galleryClassFilter").value;
  const q = $("#gallerySearch").value.trim();
  const params = new URLSearchParams({
    limit: String(state.galleryLimit),
    offset: String(state.galleryOffset),
  });
  if (cls && cls !== "ALL") params.set("class_name", cls);
  if (q) params.set("q", q);

  const res = await fetch(`/api/gallery?${params.toString()}`);
  const data = await res.json();
  state.galleryTotal = data.total;

  const select = $("#galleryClassFilter");
  if (select.options.length <= 1 && data.classes.length) {
    data.classes.forEach((c) => {
      const opt = document.createElement("option");
      opt.value = c;
      opt.textContent = c;
      select.appendChild(opt);
    });
  }

  $("#gallerySubtitle").textContent = `Menampilkan ${Math.min(
    state.galleryOffset + data.items.length,
    data.total
  )} dari ${data.total} citra (${data.classes.length} kelas motif · mode ${data.dataset_mode})`;

  const grid = $("#galleryGrid");
  const html = data.items
    .map(
      (item) => `
      <article class="result-card">
        <div class="result-img-wrap" data-gal-modal='${JSON.stringify(item).replace(/'/g, "&#39;")}'>
          <img src="${item.image_url}" alt="${item.class_name}" loading="lazy" />
        </div>
        <div class="result-body">
          <div class="result-class">${item.class_name}</div>
          <div class="result-file" title="${item.filename}">${item.filename}</div>
          <div class="result-actions-row">
            <button type="button" class="btn-secondary result-action" data-gid="${item.id}" data-name="${item.filename}" data-url="${item.image_url}">
              Cari Mirip
            </button>
          </div>
        </div>
      </article>
    `
    )
    .join("");

  grid.insertAdjacentHTML("beforeend", html);
  state.galleryOffset += data.items.length;

  grid.querySelectorAll(".result-action").forEach((btn) => {
    if (btn.dataset.bound) return;
    btn.dataset.bound = "1";
    btn.addEventListener("click", async () => {
      if (autoDemo.running) stopAutoDemo();
      selectGalleryQuery(Number(btn.dataset.gid), btn.dataset.name, btn.dataset.url);
      await switchTab("search");
      runSearch();
    });
  });

  grid.querySelectorAll("[data-gal-modal]").forEach((wrap) => {
    if (wrap.dataset.bound) return;
    wrap.dataset.bound = "1";
    wrap.addEventListener("click", () => {
      if (autoDemo.running) return;
      try {
        const it = JSON.parse(wrap.dataset.galModal);
        openImageModal({
          badge: "Koleksi Galeri",
          title: it.class_name,
          meta: `File: ${it.filename}`,
          imageUrl: it.image_url,
          galleryId: it.id,
          filename: it.filename,
        });
      } catch (_) {}
    });
  });

  $("#loadMoreGalleryBtn").classList.toggle("hidden", state.galleryOffset >= state.galleryTotal);
}

$("#galleryClassFilter").addEventListener("change", () => {
  if (!autoDemo.running) loadGallery(true);
});
$("#gallerySearch").addEventListener("input", () => {
  if (!autoDemo.running) loadGallery(true);
});
$("#loadMoreGalleryBtn").addEventListener("click", () => loadGallery(false));

/* --------------------------------------------------------------------------
   Experiments & Evaluation Dashboard Tab
   -------------------------------------------------------------------------- */
function renderTable4AndChart() {
  if (!state.experimentsData) return;
  const rows = state.experimentsData.table4.filter(
    (r) => state.table4ModelFilter === "ALL" || r.mkey === state.table4ModelFilter
  );

  $("#mapBarChart").innerHTML = rows
    .map((r) => {
      const label = `${r.skey} · ${r.mkey}`;
      const cls = r.mkey === "M3" ? "" : "slate";
      return `
        <div class="bar-row" title="${r.scenario} — ${r.model}">
          <span class="bar-label">${label} (${r.dim})</span>
          <div class="bar-track"><div class="bar-fill ${cls}" style="width: ${r.map}%"></div></div>
          <span class="bar-val">${fmtNum(r.map)}%</span>
        </div>
      `;
    })
    .join("");

  $("#table4 tbody").innerHTML = rows
    .map((r) => {
      const isBest = (r.skey === "S1" && r.mkey === "M1") || (r.skey === "S2" && r.mkey === "M3");
      return `
        <tr class="${isBest ? "row-best" : ""}">
          <td>${r.scenario}</td>
          <td>${r.model}</td>
          <td>${r.dim}</td>
          <td>${fmtNum(r.p1)}</td>
          <td>${fmtNum(r.p5)}</td>
          <td>${fmtNum(r.p10)}</td>
          <td>${fmtNum(r.r10)}</td>
          <td>${fmtNum(r.f1_10)}</td>
          <td><strong>${fmtNum(r.map)}</strong></td>
          <td>${fmtNum(r.query_ms)}</td>
        </tr>
      `;
    })
    .join("");
}

$$("#table4FilterPills .pill").forEach((btn) => {
  btn.addEventListener("click", () => {
    $$("#table4FilterPills .pill").forEach((p) => p.classList.remove("active"));
    btn.classList.add("active");
    state.table4ModelFilter = btn.dataset.mfilter;
    renderTable4AndChart();
  });
});

async function loadExperiments() {
  const res = await fetch("/api/experiments");
  const data = await res.json();
  state.experimentsData = data;

  renderTable4AndChart();

  $("#robustnessChart").innerHTML = data.table5
    .map(
      (r) => `
      <div class="bar-row">
        <span class="bar-label">${r.condition} (M1)</span>
        <div class="bar-track"><div class="bar-fill slate" style="width: ${r.m1_map}%"></div></div>
        <span class="bar-val">${fmtNum(r.m1_map)}%</span>
      </div>
      <div class="bar-row" style="margin-bottom: 6px;">
        <span class="bar-label">${r.condition} (M3)</span>
        <div class="bar-track"><div class="bar-fill" style="width: ${r.m3_map}%"></div></div>
        <span class="bar-val">${fmtNum(r.m3_map)}%</span>
      </div>
    `
    )
    .join("");

  $("#table5 tbody").innerHTML = data.table5
    .map(
      (r) => `
      <tr>
        <td><strong>${r.condition}</strong></td>
        <td>${fmtNum(r.m1_p1)}</td>
        <td>${fmtNum(r.m1_p10)}</td>
        <td>${fmtNum(r.m1_map)}</td>
        <td>${fmtNum(r.m1_delta)}</td>
        <td>${fmtNum(r.m3_p1)}</td>
        <td>${fmtNum(r.m3_p10)}</td>
        <td><strong>${fmtNum(r.m3_map)}</strong></td>
        <td>${fmtNum(r.m3_delta)}</td>
      </tr>
    `
    )
    .join("");

  $("#table6 tbody").innerHTML = data.table6
    .map((r, idx) => {
      const isProposed = idx === data.table6.length - 1;
      return `
        <tr class="${isProposed ? "row-best" : ""}">
          <td>${r.method}</td>
          <td>${r.metric}</td>
          <td>${r.reported}</td>
        </tr>
      `;
    })
    .join("");

  $("#table7 tbody").innerHTML = data.table7
    .map(
      (r) => `
      <tr>
        <td>${r.config}</td>
        <td>${r.protocol}</td>
        <td>${r.split}</td>
        <td>${fmtNum(r.r10)}</td>
        <td><strong>${fmtNum(r.map)}</strong></td>
      </tr>
    `
    )
    .join("");
}

/* --------------------------------------------------------------------------
   Reload System Button
   -------------------------------------------------------------------------- */
$("#reloadSystemBtn").addEventListener("click", async () => {
  showLoading(true);
  try {
    await fetch("/api/reload", { method: "POST" });
    await loadStatus();
    await loadSampleStrip();
    await loadGallery(true);
    alert("Folder dataset dan model berhasil dimuat ulang.");
  } finally {
    showLoading(false);
  }
});

/* ==========================================================================
   CAMERA ZOOM-IN ENGINE & GUIDED AUTO DEMO (96 DETIK <= 1 MENIT 45 DETIK)
   ========================================================================== */

function getLayoutOffsetRelativeTo(el, ancestor) {
  let left = 0;
  let top = 0;
  let cur = el;
  while (cur && cur !== ancestor && cur !== document.body) {
    left += cur.offsetLeft || 0;
    top += cur.offsetTop || 0;
    cur = cur.offsetParent;
  }
  if (cur === document.body && ancestor && ancestor !== document.body) {
    const anc = getLayoutOffsetRelativeTo(ancestor, document.body);
    left -= anc.left;
    top -= anc.top;
  }
  return { left, top };
}

function clearDemoHighlight() {
  $$(".demo-focused-target").forEach((el) => el.classList.remove("demo-focused-target"));
}

function resetCameraZoom() {
  clearDemoHighlight();
  const stage = $("#zoomStage");
  if (stage) {
    stage.style.transform = "none";
    stage.classList.remove("is-zoomed");
  }
}

function focusZoomOnElement(selector, desiredScale = 1.18) {
  clearDemoHighlight();
  const stage = $("#zoomStage");
  const target = typeof selector === "string" ? $(selector) : selector;
  if (!stage || !target) return;

  target.classList.add("demo-focused-target");

  const vw = window.innerWidth;
  const vh = window.innerHeight;
  const isMobile = vw <= 768;
  const isTablet = vw <= 1080;

  // Adapt scale cleanly so zoomed focus never overflows narrow screens
  let scale = desiredScale;
  if (isMobile) {
    scale = Math.min(desiredScale, 1.05);
  } else if (isTablet) {
    scale = Math.min(desiredScale, 1.11);
  }

  // Ensure scaled element width fits comfortably inside 90% of viewport width
  const maxWidthScale = (vw * 0.88) / Math.max(240, target.offsetWidth);
  scale = Math.max(1.03, Math.min(scale, maxWidthScale));

  const rel = getLayoutOffsetRelativeTo(target, stage);
  const stageDoc = getLayoutOffsetRelativeTo(stage, document.body);

  const cx = rel.left + target.offsetWidth / 2;
  // Focus near upper-middle of tall cards so headers & core content stay visible above HUD
  const effectiveHeight = Math.min(target.offsetHeight, vh * 0.52);
  const cy = rel.top + effectiveHeight / 2;

  const topbarHeight = 76;
  const hudHeight = 196;
  const usableCenterY = topbarHeight + Math.max(140, (vh - topbarHeight - hudHeight) / 2);

  // Scroll document smoothly so unzoomed focal Y sits at usableCenterY
  const targetScrollY = Math.max(0, stageDoc.top + cy - usableCenterY);
  window.scrollTo({ top: targetScrollY, behavior: "smooth" });

  // Pan horizontally gently toward stage center while zooming around (cx, cy)
  const stageCenterX = stage.offsetWidth / 2;
  const panFactor = isMobile ? 0.15 : 0.52;
  const desiredVisualX = cx + (stageCenterX - cx) * panFactor;

  const tx = desiredVisualX - scale * cx;
  const ty = cy * (1 - scale);

  stage.classList.add("is-zoomed");
  stage.style.transform = `translate3d(${tx.toFixed(1)}px, ${ty.toFixed(1)}px, 0) scale(${scale.toFixed(3)})`;
}

/* --------------------------------------------------------------------------
   Auto Demo Step Definitions (Total = 96s = 01:36, strictly under 01:45 max)
   -------------------------------------------------------------------------- */
const AUTO_DEMO_STEPS = [
  {
    durationSec: 10,
    tab: "search",
    focusSelector: "#heroIntroFocus",
    zoomScale: 1.13,
    focusLabel: "Ikhtisar Sistem CBIR",
    title: "1. Pengenalan Sistem CBIR Motif Batik Nitik",
    desc: "Sistem Temu Kembali Citra ini dirancang untuk mengenali kemiripan visual 60 kelas Motif Batik Nitik Yogyakarta (960 citra) menggunakan ekstraksi fitur CNN & CBAM Attention.",
    onEnter: async () => {
      $$(".mini-flip-card").forEach((c) => c.classList.remove("is-flipped"));
      setTransformPill("asli");
    },
  },
  {
    durationSec: 11,
    tab: "search",
    focusSelector: "#queryInputFocus",
    zoomScale: 1.22,
    focusLabel: "Input Citra Kueri 224×224",
    title: "2. Pemilihan & Standarisasi Citra Kueri",
    desc: "Alur dimulai dengan memasukkan citra kueri melalui drag-and-drop atau memilih sampel motif cepat. Citra otomatis distandarisasi ke ukuran 224×224 piksel RGB.",
    onEnter: async () => {
      const sample = $(".sample-thumb");
      if (sample) {
        selectGalleryQuery(
          Number(sample.dataset.id),
          sample.dataset.name,
          sample.dataset.url
        );
      }
    },
  },
  {
    durationSec: 11,
    tab: "search",
    focusSelector: "#modelConfigFocus",
    zoomScale: 1.24,
    focusLabel: "Arsitektur M3 & Skenario S2",
    title: "3. Konfigurasi Model ResNet50-CBAM & Skenario Pelatihan",
    desc: "Kita memilih Model 3 (Hybrid Multi-Scale ResNet50-CBAM 1024-D) dengan Skenario 2 (Augmentasi Dataset) yang memadukan fitur titik cecek mikro dan pola makro motif.",
    onEnter: async () => {
      $("#modelSelect").value = "M3";
      $("#scenarioSelect").value = "S2";
      $("#topKRange").value = "10";
      $("#topKValue").textContent = "10";
      setTransformPill("asli");
      updateModelDescription();
    },
  },
  {
    durationSec: 12,
    tab: "search",
    focusSelector: "#summaryMetricsFocus",
    zoomScale: 1.18,
    focusLabel: "Metrik Evaluasi Live",
    title: "4. Ekstraksi Fitur L2 & Evaluasi Retrieval Langsung",
    desc: "Sistem mengekstraksi vektor embedding 1024-D ternormalisasi L2 dan menghitung Cosine Similarity terhadap galeri, menampilkan prediksi kelas Top-1, waktu komputasi, serta Precision@K.",
    onEnter: async () => {
      if (!state.selectedFile && state.selectedGalleryId === null) {
        const sample = $(".sample-thumb");
        if (sample) {
          selectGalleryQuery(Number(sample.dataset.id), sample.dataset.name, sample.dataset.url);
        }
      }
      await runSearch();
    },
  },
  {
    durationSec: 11,
    tab: "search",
    focusSelector: "#preprocessFocusCard",
    zoomScale: 1.18,
    focusLabel: "Praproses & CLAHE LAB",
    title: "5. Inspeksi Praproses & Peningkatan Kontras CLAHE",
    desc: "Panel ini memperlihatkan perbandingan citra asli 224×224, hasil peningkatan kontras lokal CLAHE pada kanal luminansi L (ruang warna LAB), serta input aktual ke model.",
    onEnter: async () => {},
  },
  {
    durationSec: 12,
    tab: "search",
    focusSelector: "#resultsGridFocusCard",
    zoomScale: 1.11,
    focusLabel: "Top-K & Uji Skala 1,25×",
    title: "6. Peringkat Kemiripan Top-K & Uji Ketahanan Skala 1,25×",
    desc: "Kueri kini diuji pada perbesaran skala 1,25× secara langsung. Berkat fusi fitur multi-skala CBAM, motif Batik Nitik yang relevan tetap mendominasi peringkat teratas.",
    onEnter: async () => {
      setTransformPill("skala1.25");
      await runSearch();
    },
  },
  {
    durationSec: 10,
    tab: "gallery",
    focusSelector: "#galleryToolbarFocus",
    zoomScale: 1.14,
    focusLabel: "Koleksi 60 Kelas Motif",
    title: "7. Transisi 3D Flip ke Basis Data Galeri Motif",
    desc: "Berpindah antarmuka dengan efek 3D Flip menuju Galeri Motif. Seluruh kelas motif Batik Nitik dapat difilter dengan cepat dan dijadikan citra kueri baru dalam satu klik.",
    onEnter: async () => {
      const sel = $("#galleryClassFilter");
      if (sel && sel.options.length > 1) {
        sel.selectedIndex = 1;
        await loadGallery(true);
      }
    },
  },
  {
    durationSec: 10,
    tab: "experiments",
    focusSelector: "#chartsExperimentsFocus",
    zoomScale: 1.12,
    focusLabel: "Tabel 4 & Tabel 5 Laporan",
    title: "8. Dashboard Hasil Eksperimen & Ketahanan Geometris",
    desc: "Merangkum evaluasi 9 konfigurasi eksperimen (mAP terbaik 100,00%). Pada uji skala 1,25×, M3-S2 mempertahankan mAP 98,39% sementara CNN standar turun ke 58,46%.",
    onEnter: async () => {},
  },
  {
    durationSec: 9,
    tab: "architecture",
    focusSelector: "#featuredModel3Card",
    zoomScale: 1.21,
    focusLabel: "Fusi Multi-Scale CBAM",
    title: "9. Arsitektur Model & Integrasi Bobot Google Colab",
    desc: "Kartu arsitektur dapat dibalik (3D Flip) untuk meninjau fusi Stage 3 + Stage 4 ResNet50-CBAM beserta panduan integrasi bobot .weights.h5 ke mode produksi.",
    onEnter: async (token) => {
      const m3Card = $("#featuredModel3Card");
      if (m3Card) m3Card.classList.remove("is-flipped");
      setTimeout(() => {
        if (autoDemo.running && autoDemo.runToken === token && m3Card) {
          m3Card.classList.add("is-flipped");
        }
      }, 3600);
    },
  },
];

const TOTAL_DEMO_SECONDS = AUTO_DEMO_STEPS.reduce((acc, s) => acc + s.durationSec, 0); // 96s (01:36)

const autoDemo = {
  running: false,
  paused: false,
  voiceEnabled: false,
  stepIndex: 0,
  stepElapsedSec: 0,
  tickInterval: null,
  runToken: 0,
};

function speakIndonesian(text) {
  if (!autoDemo.voiceEnabled || !("speechSynthesis" in window)) return;
  try {
    window.speechSynthesis.cancel();
    const utter = new SpeechSynthesisUtterance(text);
    utter.lang = "id-ID";
    utter.rate = 1.06;
    const voices = window.speechSynthesis.getVoices();
    const idVoice = voices.find((v) => v.lang && v.lang.toLowerCase().startsWith("id"));
    if (idVoice) utter.voice = idVoice;
    window.speechSynthesis.speak(utter);
  } catch (_) {}
}

function stopSpeech() {
  if ("speechSynthesis" in window) {
    try {
      window.speechSynthesis.cancel();
    } catch (_) {}
  }
}

function renderDemoDots() {
  const wrap = $("#demoStepDots");
  if (!wrap) return;
  wrap.innerHTML = AUTO_DEMO_STEPS.map((_, idx) => {
    const cls =
      idx === autoDemo.stepIndex ? "active" : idx < autoDemo.stepIndex ? "done" : "";
    return `<button type="button" class="demo-dot ${cls}" data-demo-step="${idx}" title="Lompat ke Langkah ${idx + 1}"></button>`;
  }).join("");

  wrap.querySelectorAll(".demo-dot").forEach((dot) => {
    dot.addEventListener("click", () => {
      goToDemoStep(Number(dot.dataset.demoStep));
    });
  });
}

function updateDemoProgressUI() {
  const prevSec = AUTO_DEMO_STEPS.slice(0, autoDemo.stepIndex).reduce(
    (acc, s) => acc + s.durationSec,
    0
  );
  const currentTotalElapsed = Math.min(
    TOTAL_DEMO_SECONDS,
    prevSec + autoDemo.stepElapsedSec
  );
  const pct = (currentTotalElapsed / TOTAL_DEMO_SECONDS) * 100;

  $("#demoOverallProgress").style.width = `${pct.toFixed(1)}%`;
  $("#demoTimerText").textContent = `${fmtTime(currentTotalElapsed)} / ${fmtTime(TOTAL_DEMO_SECONDS)}`;
}

async function goToDemoStep(idx) {
  if (idx < 0) idx = 0;
  if (idx >= AUTO_DEMO_STEPS.length) {
    finishAutoDemo();
    return;
  }

  autoDemo.runToken += 1;
  const token = autoDemo.runToken;
  autoDemo.stepIndex = idx;
  autoDemo.stepElapsedSec = 0;

  const step = AUTO_DEMO_STEPS[idx];

  // Update HUD text immediately
  $("#demoStepCounter").textContent = `Langkah ${idx + 1} / ${AUTO_DEMO_STEPS.length}`;
  $("#demoFocusLabel").innerHTML = `&#128269; Fokus: ${step.focusLabel}`;
  $("#demoStepTitle").textContent = step.title;
  $("#demoStepDesc").textContent = step.desc;
  renderDemoDots();
  updateDemoProgressUI();

  if (!autoDemo.paused) {
    speakIndonesian(`${step.title}. ${step.desc}`);
  }

  // Temporarily reset zoom before 3D flipping to a different interface so flip looks crisp & centered
  if (state.activeTab !== step.tab) {
    resetCameraZoom();
    await switchTab(step.tab);
    if (!autoDemo.running || autoDemo.runToken !== token) return;
  }

  if (step.onEnter) {
    await step.onEnter(token);
    if (!autoDemo.running || autoDemo.runToken !== token) return;
  }

  // Wait one frame for DOM layout after data render, then smooth Zoom-In to focused element
  requestAnimationFrame(() => {
    if (!autoDemo.running || autoDemo.runToken !== token) return;
    focusZoomOnElement(step.focusSelector, step.zoomScale);
  });
}

function startDemoTicker() {
  clearInterval(autoDemo.tickInterval);
  autoDemo.tickInterval = setInterval(() => {
    if (!autoDemo.running || autoDemo.paused) return;
    autoDemo.stepElapsedSec += 0.25;
    updateDemoProgressUI();

    const currentStep = AUTO_DEMO_STEPS[autoDemo.stepIndex];
    if (currentStep && autoDemo.stepElapsedSec >= currentStep.durationSec) {
      if (autoDemo.stepIndex + 1 < AUTO_DEMO_STEPS.length) {
        goToDemoStep(autoDemo.stepIndex + 1);
      } else {
        finishAutoDemo();
      }
    }
  }, 250);
}

async function startAutoDemo() {
  closeImageModal();
  autoDemo.running = true;
  autoDemo.paused = false;
  document.body.classList.add("autodemo-running");
  $("#autoDemoHud").classList.remove("hidden");
  $("#demoPauseResumeBtn").innerHTML = "&#10074;&#10074; Jeda";

  startDemoTicker();
  await goToDemoStep(0);
}

async function finishAutoDemo() {
  stopAutoDemo({ restoreSearch: true });
}

async function stopAutoDemo({ restoreSearch = false } = {}) {
  autoDemo.running = false;
  autoDemo.paused = false;
  autoDemo.runToken += 1;
  clearInterval(autoDemo.tickInterval);
  stopSpeech();

  resetCameraZoom();
  document.body.classList.remove("autodemo-running");
  $("#autoDemoHud").classList.add("hidden");

  // Restore clean interactive defaults
  $$(".mini-flip-card").forEach((c) => c.classList.remove("is-flipped"));
  const galSelect = $("#galleryClassFilter");
  if (galSelect && galSelect.selectedIndex !== 0) {
    galSelect.selectedIndex = 0;
    loadGallery(true);
  }

  if (restoreSearch) {
    setTransformPill("asli");
    await switchTab("search");
    if (state.selectedFile || state.selectedGalleryId !== null) {
      runSearch();
    }
  }
}

// Bind Auto Demo Triggers & Controls
["#topAutoDemoBtn", "#heroAutoDemoBtn", "#trailerDemoBtn", "#emptyAutoDemoBtn"].forEach((sel) => {
  $(sel)?.addEventListener("click", () => {
    if (autoDemo.running) {
      stopAutoDemo();
    } else {
      startAutoDemo();
    }
  });
});

$("#demoPauseResumeBtn")?.addEventListener("click", () => {
  if (!autoDemo.running) return;
  autoDemo.paused = !autoDemo.paused;
  $("#demoPauseResumeBtn").innerHTML = autoDemo.paused ? "&#9654; Lanjut" : "&#10074;&#10074; Jeda";
  if (autoDemo.paused) {
    stopSpeech();
  } else {
    const step = AUTO_DEMO_STEPS[autoDemo.stepIndex];
    if (step) speakIndonesian(step.desc);
  }
});

$("#demoPrevBtn")?.addEventListener("click", () => {
  if (!autoDemo.running) return;
  goToDemoStep(Math.max(0, autoDemo.stepIndex - 1));
});

$("#demoNextBtn")?.addEventListener("click", () => {
  if (!autoDemo.running) return;
  if (autoDemo.stepIndex + 1 < AUTO_DEMO_STEPS.length) {
    goToDemoStep(autoDemo.stepIndex + 1);
  } else {
    finishAutoDemo();
  }
});

$("#demoStopBtn")?.addEventListener("click", () => stopAutoDemo());

$("#demoVoiceBtn")?.addEventListener("click", () => {
  autoDemo.voiceEnabled = !autoDemo.voiceEnabled;
  const btn = $("#demoVoiceBtn");
  btn.setAttribute("aria-pressed", autoDemo.voiceEnabled ? "true" : "false");
  btn.innerHTML = autoDemo.voiceEnabled ? "&#128266;" : "&#128264;";
  if (autoDemo.voiceEnabled && autoDemo.running && !autoDemo.paused) {
    const step = AUTO_DEMO_STEPS[autoDemo.stepIndex];
    if (step) speakIndonesian(step.desc);
  } else {
    stopSpeech();
  }
});

// Recalculate zoom smoothly if window resizes during Auto Demo
window.addEventListener("resize", () => {
  if (!autoDemo.running) return;
  const step = AUTO_DEMO_STEPS[autoDemo.stepIndex];
  if (step) focusZoomOnElement(step.focusSelector, step.zoomScale);
});

// Escape key exits modal or Auto Demo cleanly
document.addEventListener("keydown", (e) => {
  if (e.key === "Escape") {
    if (!$("#imageModal").classList.contains("hidden")) {
      closeImageModal();
    } else if (autoDemo.running) {
      stopAutoDemo();
    }
  }
});

/* --------------------------------------------------------------------------
   Lightweight Vanilla JS Count-Up Animation for Hero Metrics
   -------------------------------------------------------------------------- */
function initHeroCountUp() {
  const els = $$("[data-count-target]");
  if (!els.length) return;
  const reduced = window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;

  const animateEl = (el) => {
    if (el.dataset.counted) return;
    el.dataset.counted = "1";
    const target = Number(el.dataset.countTarget);
    const decimals = Number(el.dataset.countDecimals || 0);
    const suffix = el.dataset.countSuffix || "";
    if (!Number.isFinite(target)) return;

    if (reduced) {
      el.textContent = `${decimals > 0 ? target.toFixed(decimals).replace(".", ",") : Math.round(target)}${suffix}`;
      return;
    }

    const duration = 900;
    const start = performance.now();
    const tick = (now) => {
      const t = Math.min(1, (now - start) / duration);
      const eased = 1 - Math.pow(1 - t, 3);
      const val = target * eased;
      el.textContent = `${decimals > 0 ? val.toFixed(decimals).replace(".", ",") : Math.round(val)}${suffix}`;
      if (t < 1) requestAnimationFrame(tick);
    };
    requestAnimationFrame(tick);
  };

  if ("IntersectionObserver" in window) {
    const io = new IntersectionObserver(
      (entries) => {
        entries.forEach((entry) => {
          if (entry.isIntersecting) {
            animateEl(entry.target);
            io.unobserve(entry.target);
          }
        });
      },
      { threshold: 0.25 }
    );
    els.forEach((el) => io.observe(el));
  } else {
    els.forEach(animateEl);
  }
}

/* --------------------------------------------------------------------------
   Boot Application
   -------------------------------------------------------------------------- */
(async function init() {
  initHeroCountUp();
  await Promise.all([
    loadStatus(),
    loadSampleStrip(),
    loadGallery(true),
    loadExperiments(),
  ]);
})();
