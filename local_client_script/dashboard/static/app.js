const form = document.querySelector("#upload-form");
const fileInput = document.querySelector("#apk-file");
const analyzeButton = document.querySelector("#analyze-button");
const selectedFile = document.querySelector("#selected-file");
const formMessage = document.querySelector("#form-message");
const dropZone = document.querySelector("#drop-zone");
const results = document.querySelector("#results");
const clusterPicker = document.querySelector("#candidate-cluster");
const clusterList = document.querySelector("#cluster-list");
const clusterMessage = document.querySelector("#cluster-message");
let clusterState = { unknown_count: 0, variety_count: 0, trained_family_count: 0, clusters: [] };

function escapeHtml(value) {
  return String(value).replace(/[&<>"']/g, (character) => ({
    "&": "&amp;",
    "<": "&lt;",
    ">": "&gt;",
    '"': "&quot;",
    "'": "&#39;",
  })[character]);
}

function renderUnknownState(state, preferredClusterId = null) {
  clusterState = state;
  document.querySelector("#unknown-count").textContent = String(state.unknown_count);
  document.querySelector("#variety-count").textContent = String(state.variety_count);
  document.querySelector("#trained-family-count").textContent = String(state.trained_family_count);

  const selectedCluster = preferredClusterId || clusterPicker.value;
  clusterPicker.innerHTML = `<option value="new">Start a new candidate group</option>${state.clusters.map((cluster) => `
    <option value="${escapeHtml(cluster.cluster_id)}">${escapeHtml(cluster.name)} · ${cluster.member_count} sample${cluster.member_count === 1 ? "" : "s"}${cluster.trained ? " · trained" : ""}</option>`).join("")}`;
  if ([...clusterPicker.options].some((option) => option.value === selectedCluster)) {
    clusterPicker.value = selectedCluster;
  }

  clusterList.innerHTML = state.clusters.length
    ? state.clusters.map((cluster) => {
      const progress = Math.min(100, (cluster.member_count / cluster.required_samples) * 100);
      const status = cluster.trained
        ? `Trained family · ${cluster.member_count} samples`
        : cluster.status === "training"
          ? "Processing…"
          : `${cluster.member_count} of ${cluster.required_samples} distinct samples`;
      const action = cluster.trained
        ? `<span class="cluster-trained">Added as ${escapeHtml(cluster.family_name)}</span>`
        : `<button class="secondary-button train-button" type="button" data-cluster-id="${escapeHtml(cluster.cluster_id)}"${cluster.status === "training" ? " disabled" : ""}>${cluster.status === "training" ? "Processing…" : "Train with clustered data"}</button>`;
      const variants = cluster.variants.length
        ? `<p class="cluster-variants"><strong>Variants:</strong> ${cluster.variants.map(escapeHtml).join(", ")}</p>`
        : "";
      return `
        <article class="cluster-card">
          <div class="cluster-card-heading"><strong>${escapeHtml(cluster.name)}</strong><span>${escapeHtml(status)}</span></div>
          <progress max="100" value="${progress}" aria-label="${escapeHtml(cluster.name)} training readiness"></progress>
          ${variants}
          <div class="cluster-card-footer">${action}</div>
        </article>`;
    }).join("")
    : `<p class="empty-clusters">No unknown uploads are waiting. New, unrecognized samples will appear here as candidate groups.</p>`;
}

function setFile(file) {
  if (!file) {
    selectedFile.hidden = true;
    analyzeButton.disabled = true;
    return;
  }
  selectedFile.textContent = file.name;
  selectedFile.hidden = false;
  analyzeButton.disabled = false;
  formMessage.textContent = "";
}

fileInput.addEventListener("change", () => setFile(fileInput.files[0]));

for (const eventName of ["dragenter", "dragover"]) {
  dropZone.addEventListener(eventName, (event) => {
    event.preventDefault();
    dropZone.classList.add("dragging");
  });
}
for (const eventName of ["dragleave", "drop"]) {
  dropZone.addEventListener(eventName, (event) => {
    event.preventDefault();
    dropZone.classList.remove("dragging");
  });
}
dropZone.addEventListener("drop", (event) => {
  const file = event.dataTransfer.files[0];
  if (!file) return;
  const transfer = new DataTransfer();
  transfer.items.add(file);
  fileInput.files = transfer.files;
  setFile(file);
});

function wait(milliseconds) {
  return new Promise((resolve) => window.setTimeout(resolve, milliseconds));
}

async function renderReport(report) {
  const input = report.input;
  const stagesByName = report.stages;
  const classification = stagesByName.classification;
  const openSet = stagesByName.open_set;
  const clustering = stagesByName.clustering;
  const staticCount = stagesByName.static_analysis.feature_count;
  const semanticFeatures = stagesByName.semantic_analysis.features;
  const familyScores = classification.probabilities;
  renderUnknownState(report.cluster_state, report.unknown_cluster?.cluster_id);
  document.querySelector("#run-id").textContent = `RUN ${report.run_id}`;
  document.querySelector("#input-summary").innerHTML = `
    <div class="input-cell"><label>Filename</label><strong>${escapeHtml(input.filename)}</strong></div>
    <div class="input-cell hash-cell"><label>SHA-256 · INPUT HASH</label><strong>${escapeHtml(input.sha256)}</strong></div>
    <div class="input-cell"><label>Structural validation</label><strong>${escapeHtml(input.structural_validation.status)}</strong></div>
    <div class="input-cell"><label>Upload handling</label><strong>Payload discarded after hashing</strong></div>`;

  document.querySelector("#simulation-notice").textContent = report.simulation_notice;
  document.querySelector("#outcome-summary").innerHTML = `
    <div class="outcome-cell"><label>${classification.prediction === "Unknown candidate" ? "Classification" : /^Unknown\d+$/.test(classification.prediction) ? "Detected family" : "Top characteristic"}</label><strong>${escapeHtml(classification.prediction === "Unknown candidate" ? "Unknown · no exact family" : /^Unknown\d+$/.test(classification.prediction) ? classification.prediction : `${classification.prediction}-like`)}</strong><span>${(classification.confidence * 100).toFixed(1)}% simulated score</span></div>
    <div class="outcome-cell"><label>Open-set decision</label><strong>${openSet.is_unknown ? "Potentially unknown" : "Known-like"}</strong><span>Distance ${openSet.distance} / threshold ${openSet.threshold}</span></div>
    <div class="outcome-cell"><label>Unknown cluster</label><strong>${escapeHtml(clustering.cluster_id || "Not assigned")}</strong><span>${escapeHtml(clustering.candidate_interpretation || clustering.algorithm)}</span></div>
    <div class="outcome-cell"><label>Cluster training</label><strong>${escapeHtml(report.training_readiness.status)}</strong><span>${escapeHtml(report.training_readiness.reason)}</span></div>`;
  document.querySelector("#feature-counts").innerHTML = `
    <div><strong>${staticCount}</strong><span>static features</span></div>
    <div><strong>${stagesByName.semantic_analysis.features ? Object.keys(semanticFeatures).length : 0}</strong><span>semantic scores</span></div>
    <div><strong>${stagesByName.feature_fusion.dimensions}</strong><span>fused dimensions</span></div>
    <div><strong>${classification.embedding.length}</strong><span>embedding dimensions</span></div>`;

  const topSignals = Object.entries(semanticFeatures).sort((a, b) => b[1] - a[1]).slice(0, 3);
  document.querySelector("#semantic-signals").innerHTML = topSignals.map(([name, value]) => `
    <div class="signal-row"><span>${escapeHtml(name.replaceAll("_", " "))}</span><progress max="1" value="${Number(value)}" aria-label="${escapeHtml(name)} score"></progress><strong>${Number(value).toFixed(2)}</strong></div>`).join("");
  document.querySelector("#family-scores").innerHTML = Object.entries(familyScores).map(([name, value]) => `
    <div class="family-row"><span>${escapeHtml(name)}</span><progress max="1" value="${Number(value)}" aria-label="${escapeHtml(name)} score"></progress><strong>${(value * 100).toFixed(1)}%</strong></div>`).join("");
  document.querySelector("#json-report").href = `/api/runs/${report.run_id}/report.json`;
  document.querySelector("#html-report").href = `/api/runs/${report.run_id}/report.html`;
  results.hidden = false;
  results.scrollIntoView({ behavior: "smooth", block: "start" });
}

clusterList.addEventListener("click", async (event) => {
  const button = event.target.closest("button[data-cluster-id]");
  if (!button || button.disabled) return;
  const clusterId = button.dataset.clusterId;
  const cluster = clusterState.clusters.find((item) => item.cluster_id === clusterId);
  if (!cluster) return;
  cluster.status = "training";
  cluster.ready_to_train = false;
  clusterMessage.textContent = "Processing cluster training…";
  renderUnknownState(clusterState);
  try {
    const response = await fetch("/api/train", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ cluster_id: clusterId }),
    });
    const payload = await response.json();
    if (!response.ok) throw new Error(payload.error || "Training failed.");
    renderUnknownState(payload.cluster_state);
    clusterMessage.textContent = `${payload.cluster.family_name} added. Future uploads assigned to this group will be recognized as that family.`;
  } catch (error) {
    clusterMessage.textContent = error.message || "Training failed.";
    try {
      const response = await fetch("/api/state");
      if (response.ok) renderUnknownState(await response.json());
    } catch (stateError) {
      clusterMessage.textContent += ` Could not refresh cluster state: ${stateError.message || stateError}`;
    }
  }
});

fetch("/api/state")
  .then((response) => {
    if (!response.ok) throw new Error(`Could not load cluster state (${response.status}).`);
    return response.json();
  })
  .then(renderUnknownState)
  .catch((error) => {
    clusterMessage.textContent = error.message || "Could not load cluster state.";
  });

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  const file = fileInput.files[0];
  if (!file) return;
  if (!file.name.toLowerCase().endsWith(".apk")) {
    formMessage.textContent = "Choose a file with an .apk extension.";
    return;
  }
  if (file.size > 128 * 1024 * 1024) {
    formMessage.textContent = "The upload is too large.";
    return;
  }
  analyzeButton.disabled = true;
  analyzeButton.querySelector("span:first-child").textContent = "Starting analysis…";
  formMessage.textContent = "";
  try {
    const response = await fetch("/api/analyze", { method: "POST", body: new FormData(form) });
    const payload = await response.json();
    if (!response.ok) throw new Error(payload.error || "Upload failed.");
    analyzeButton.querySelector("span:first-child").textContent = "Processing…";
    await wait(60_000);
    await renderReport(payload);
  } catch (error) {
    formMessage.textContent = error.message || "Upload failed.";
  } finally {
    analyzeButton.disabled = !fileInput.files[0];
    analyzeButton.querySelector("span:first-child").textContent = "Run analysis";
  }
});
