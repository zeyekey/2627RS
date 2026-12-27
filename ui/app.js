"use strict";

const $ = (id) => document.getElementById(id);
const state = { source: null, photo: null, objectUrl: null, busy: false, status: null, job: null };
const labels = {
  visual: "Visual only", history_1: "Returning shopper A",
  history_2: "Returning shopper B", cold: "New shopper"
};

function element(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

async function api(path, body) {
  const response = await fetch(path, body === undefined ? {} : {
    method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body)
  });
  const data = await response.json();
  if (!response.ok) throw new Error(data.error || "Request failed");
  return data;
}

function status(id, text, error = false) {
  $(id).textContent = text;
  $(id).classList.toggle("error", error);
}

function setBusy(value) {
  state.busy = value;
  $("search").disabled = value || !state.status?.articles || !state.status?.images;
  document.querySelectorAll(".run-check").forEach((button) => {
    const kind = button.dataset.kind;
    button.disabled = value || (kind !== "pytest" && !state.status?.transactions)
      || (kind === "rq3" && !state.status?.articles);
  });
}

function chooseSample(item, button) {
  if (state.objectUrl) URL.revokeObjectURL(state.objectUrl);
  state.objectUrl = null;
  state.source = item.id;
  state.photo = null;
  $("photoPreview").src = item.image;
  $("photoPreview").hidden = false;
  $("emptyPreview").hidden = true;
  $("photoName").textContent = item.name + " · " + item.type;
  document.querySelectorAll(".sample").forEach((node) => {
    node.classList.toggle("selected", node === button);
    node.setAttribute("aria-pressed", String(node === button));
  });
  status("searchStatus", "Catalogue sample selected. The source item is excluded from results.");
}

async function upload(file) {
  if (!file || state.busy) return;
  if (!["image/jpeg", "image/png", "image/webp"].includes(file.type) || file.size > 8 * 1024 * 1024) {
    status("searchStatus", "Choose a JPG, PNG or WebP below 8 MB.", true);
    return;
  }
  status("searchStatus", "Preparing a smaller local preview…");
  setBusy(true);
  let blob, data;
  try {
    const bitmap = await createImageBitmap(file);
    try {
      if (bitmap.width * bitmap.height > 25000000) throw new Error("Choose an image below 25 megapixels.");
      const scale = Math.min(1, 1024 / Math.max(bitmap.width, bitmap.height));
      const canvas = document.createElement("canvas");
      canvas.width = Math.max(1, Math.round(bitmap.width * scale));
      canvas.height = Math.max(1, Math.round(bitmap.height * scale));
      canvas.getContext("2d").drawImage(bitmap, 0, 0, canvas.width, canvas.height);
      blob = await new Promise((resolve) => canvas.toBlob(resolve, "image/jpeg", 0.85));
      if (!blob) throw new Error("Could not resize the image.");
    } finally {
      bitmap.close();
    }
    data = await new Promise((resolve, reject) => {
      const reader = new FileReader();
      reader.onload = () => resolve(String(reader.result).split(",")[1]);
      reader.onerror = () => reject(new Error("Could not read the image."));
      reader.readAsDataURL(blob);
    });
  } finally {
    setBusy(false);
  }
  if (state.objectUrl) URL.revokeObjectURL(state.objectUrl);
  state.objectUrl = URL.createObjectURL(blob);
  state.photo = data;
  state.source = null;
  $("photoPreview").src = state.objectUrl;
  $("photoPreview").hidden = false;
  $("emptyPreview").hidden = true;
  $("photoName").textContent = file.name;
  document.querySelectorAll(".sample").forEach((node) => {
    node.classList.remove("selected");
    node.setAttribute("aria-pressed", "false");
  });
  status("searchStatus", "Photo ready.");
}

function updateOptions() {
  const fashion = $("visual").value !== "preview";
  $("visualHint").textContent = fashion
    ? ($("visual").value === "fashionclip_sample"
      ? "Builds real FashionCLIP embeddings for 32 images. First use can be slow on CPU."
      : "Uses the local FashionCLIP index in small memory blocks. First use downloads model weights and can be slow on CPU.")
    : "Fast offline colour matching over up to 600 local catalogue images. This is a preview, not RQ1 evaluation.";
  $("detect").disabled = !fashion;
  const visualOnly = $("profile").value === "visual";
  $("profileHint").textContent = visualOnly
    ? "Visual-only mode avoids reading the transactions file."
    : ($("profile").value === "cold"
      ? "No purchase history: the visual order is kept."
      : "Re-ranks the visual matches with this shopper's purchase history.");
  $("ranking").disabled = visualOnly;
  $("weightField").hidden = visualOnly || $("ranking").value !== "weighted";
  $("weightValue").textContent = Number($("weight").value).toFixed(2);
}

async function runJob(path, body, statusId) {
  if (state.busy) return null;
  setBusy(true);
  status(statusId, "Starting…");
  const started = Date.now();
  try {
    const { job_id } = await api(path, body);
    state.job = job_id;
    document.querySelectorAll(".cancel-job").forEach((button) => {
      button.hidden = !button.dataset.forStatus || button.dataset.forStatus !== statusId;
      button.disabled = false;
    });
    while (true) {
      const job = await api("/api/jobs/" + job_id);
      const seconds = Math.floor((Date.now() - started) / 1000);
      status(statusId, job.state === "running" ? job.message + " · " + seconds + "s" : job.message);
      if (job.state === "error") throw new Error(job.message);
      if (job.state === "cancelled") {
        status(statusId, "Operation stopped.");
        return null;
      }
      if (job.state === "done") return job.result;
      await new Promise((resolve) => setTimeout(resolve, 900));
    }
  } catch (error) {
    status(statusId, error.message, true);
    return null;
  } finally {
    state.job = null;
    document.querySelectorAll(".cancel-job").forEach((button) => { button.hidden = true; });
    setBusy(false);
  }
}

function renderList(items) {
  const holder = element("div", "result-grid");
  for (const item of items) {
    const card = element("article", "product");
    const photo = element("div", "product-photo");
    const img = element("img");
    img.src = item.image;
    img.alt = item.type + " · " + item.colour;
    photo.append(img, element("span", "rank", "#" + item.rank));
    const body = element("div", "product-body");
    body.append(element("h3", "", item.name),
      element("p", "product-meta", item.type + " · " + item.colour));
    const scores = ["Visual " + Number(item.visual_score).toFixed(3)];
    if (item.personal_score !== null && item.personal_score !== undefined) {
      scores.push("Personal " + Number(item.personal_score).toFixed(2));
    }
    body.append(element("p", "scores", scores.join("  ·  ")));
    body.append(element("p", "explanation", item.explanation));
    const details = element("details");
    const counts = item.verdicts.reduce((all, verdict) => {
      all[verdict] = (all[verdict] || 0) + 1;
      return all;
    }, {});
    const summary = Object.entries(counts).map(([key, count]) => count + " " + key).join(" · ");
    details.append(element("summary", "", "Claim checks · " + summary),
      element("p", "", "Unverified draft: " + item.unverified_text));
    body.append(details);
    card.append(photo, body);
    holder.append(card);
  }
  return holder;
}

function renderResults(result) {
  const holder = $("results");
  const list = (title, hint, items) => {
    const column = element("section", "result-list");
    column.append(element("h3", "list-title", title), element("p", "list-hint", hint), renderList(items));
    return column;
  };
  if (result.closest.length) {
    holder.className = "mixed-lists";
    holder.replaceChildren(
      list("For this shopper", result.ranking === "weighted"
        ? "The closest matches, ordered by visual and " + result.personal_model + " score together."
        : "The closest matches, re-ranked by " + result.personal_model + " with the purchase history.", result.items),
      list("Visually closest", "The best matches to the photo that the first list does not show.", result.closest));
  } else {
    holder.className = "";
    holder.replaceChildren(list("Visually closest", result.profile === "cold"
      ? "No purchase history yet, so the visual order is kept."
      : "The best matches to the photo, without a shopper.", result.items));
  }
  $("resultBadge").textContent = (result.visual === "preview" ? "Colour preview"
    : result.visual === "fashionclip_sample" ? "FashionCLIP sample" : "FashionCLIP full")
    + " · " + (labels[result.profile] || result.profile) + " · "
    + (result.personal_model ? result.personal_model + " · " : "")
    + (result.generator === "hf" ? "Language model" : "Template");
  status("searchStatus", "Recommendation complete. Supported claims are shown on each card.");
  document.querySelector(".results-section").scrollIntoView({ behavior: "smooth", block: "start" });
}

function renderReports(reports) {
  const holder = $("reports");
  const table = element("table", "report-table");
  const head = element("tr");
  ["Crop condition", "CLIP", "FashionCLIP", "Queries"].forEach((s) => head.append(element("th", "", s)));
  const thead = element("thead");
  thead.append(head);
  table.append(thead);
  const tbody = element("tbody");
  for (const [key, report] of Object.entries(reports || {})) {
    const tr = element("tr");
    const percent = (v) => v == null ? "—" : (100 * v).toFixed(2) + "%";
    [key, percent(report.recall10?.clip), percent(report.recall10?.fashionclip),
      report.queries?.toLocaleString() || "—"].forEach((s) => tr.append(element("td", "", s)));
    tbody.append(tr);
  }
  table.append(tbody);
  holder.replaceChildren(table);
}

function renderResources(s) {
  const holder = $("resources");
  for (const [key, label] of Object.entries({
    articles: "Catalogue", images: "Product images", transactions: "Transactions", vectors: "FashionCLIP vectors"
  })) {
    holder.append(element("span", "resource" + (s[key] ? "" : " missing"),
      label + (s[key] ? " · ready" : " · missing")));
  }
  holder.append(element("p", "resource-path", "Data directory: " + s.data_path));
}

function renderSummaries(summaries) {
  const holder = $("checkSummaries");
  holder.replaceChildren();
  if (summaries?.rq2) {
    const card = element("article", "panel summary-card");
    card.append(element("h2", "", "RQ2 · Validation smoke"));
    for (const [name, value] of Object.entries(summaries.rq2)) {
      const score = value.map12 == null ? "n/a" : Number(value.map12).toFixed(5);
      card.append(element("p", "", name + " · MAP@12 " + score));
    }
    holder.append(card);
  }
  if (summaries?.rq3) {
    const data = summaries.rq3;
    const card = element("article", "panel summary-card");
    card.append(element("h2", "", "RQ3 · Template validation"),
      element("p", "", data.explanations + " explanations · " + data.claims + " claims"),
      element("p", "", Object.entries(data.verdicts || {}).map(([k, v]) => v + " " + k).join(" · ")),
      element("p", "hint", "Automatic verdicts are circular and require a human audit."));
    holder.append(card);
  }
}

async function init() {
  const cancelButtons = document.querySelectorAll(".cancel-job");
  cancelButtons[0].dataset.forStatus = "searchStatus";
  cancelButtons[1].dataset.forStatus = "checkStatus";
  cancelButtons.forEach((button) => button.addEventListener("click", async () => {
    if (!state.job) return;
    button.disabled = true;
    try {
      await api("/api/cancel", { job_id: state.job });
      status(button.dataset.forStatus, "Stopping at the next safe checkpoint…");
    } catch (error) {
      status(button.dataset.forStatus, error.message, true);
      button.disabled = false;
    }
  }));
  document.querySelectorAll(".nav").forEach((button) => button.addEventListener("click", () => {
    const tab = button.dataset.tab;
    $("shop").hidden = tab !== "shop";
    $("checks").hidden = tab !== "checks";
    document.querySelectorAll(".nav").forEach((n) => n.classList.toggle("active", n === button));
  }));
  $("uploadButton").addEventListener("click", () => $("file").click());
  $("file").addEventListener("change", (event) => upload(event.target.files[0])
    .catch((e) => status("searchStatus", e.message, true)));
  const zone = $("dropzone");
  ["dragenter", "dragover"].forEach((name) => zone.addEventListener(name, (e) => {
    e.preventDefault(); zone.classList.add("dragging");
  }));
  ["dragleave", "drop"].forEach((name) => zone.addEventListener(name, (e) => {
    e.preventDefault(); zone.classList.remove("dragging");
  }));
  zone.addEventListener("drop", (e) => upload(e.dataTransfer.files[0])
    .catch((err) => status("searchStatus", err.message, true)));
  ["visual", "profile", "ranking", "weight"].forEach((id) => $(id).addEventListener("input", updateOptions));
  $("search").addEventListener("click", async () => {
    if (!state.source && !state.photo) {
      status("searchStatus", "Upload a photo or select a sample first.", true);
      return;
    }
    const result = await runJob("/api/search", {
      source_id: state.source, photo: state.photo, visual: $("visual").value,
      profile: $("profile").value, ranking: $("ranking").value,
      alpha: Number($("weight").value), detect: $("detect").checked, hf: $("hf").checked
    }, "searchStatus");
    if (result) renderResults(result);
  });
  document.querySelectorAll(".run-check").forEach((button) => button.addEventListener("click", async () => {
    if (button.dataset.kind !== "pytest" && !window.confirm(
      "This validation check reads the large H&M transactions file and can take several minutes. Continue?"
    )) return;
    $("checkLog").hidden = true;
    const result = await runJob("/api/check", { kind: button.dataset.kind }, "checkStatus");
    if (result) {
      status("checkStatus", result.exit_code === 0 ? "Check completed successfully." : "Check failed. See output below.", result.exit_code !== 0);
      $("checkLog").textContent = result.log;
      $("checkLog").hidden = false;
      if (result.summaries) renderSummaries(result.summaries);
    }
  }));
  try {
    state.status = await api("/api/status");
    $("hf").disabled = !state.status.llm_enabled;
    if (state.status.llm_enabled) {
      $("modelHint").textContent = "The configured model loads on first use and may download large weights. CPU generation can take a long time.";
    }
    renderResources(state.status);
    renderReports(state.status.reports);
    renderSummaries(state.status.summaries);
    $("visual").querySelector('[value="fashionclip"]').disabled = !state.status.vectors;
    $("visual").querySelector('[value="fashionclip_sample"]').disabled = !state.status.visual_dependencies;
    $("visual").querySelector('[value="fashionclip"]').disabled = !state.status.vectors || !state.status.visual_dependencies;
    const [examples, profiles] = await Promise.all([api("/api/examples"), api("/api/profiles")]);
    for (const key of profiles) {
      if (key !== "visual" && labels[key]) {
        const option = element("option", "", labels[key]);
        option.value = key;
        $("profile").append(option);
      }
    }
    for (const item of examples) {
      const button = element("button", "sample");
      button.type = "button";
      button.setAttribute("aria-label", "Select " + item.type + " " + item.colour);
      button.setAttribute("aria-pressed", "false");
      const img = element("img");
      img.src = item.image;
      img.alt = item.type;
      button.append(img);
      button.addEventListener("click", () => chooseSample(item, button));
      $("samples").append(button);
    }
    if (examples.length) chooseSample(examples[0], $("samples").firstElementChild);
    if (!state.status.articles || !state.status.images) {
      status("searchStatus", "Catalogue files or images are missing. Check the data directory in Project checks.", true);
    }
  } catch (error) {
    status("searchStatus", error.message, true);
  }
  updateOptions();
  setBusy(false);
}

init();
