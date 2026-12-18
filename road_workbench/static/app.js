"use strict";

const byId = id => document.getElementById(id);
const form = byId("job-form");
const fields = byId("job-fields");
const video = byId("video");
const dropzone = byId("dropzone");
const progress = byId("progress");
const message = byId("message");
const stages = [...document.querySelectorAll("#stages li")];
const layerButtons = [...document.querySelectorAll("[data-layer]")];
const zoomButtons = ["zoom-in", "zoom-out", "fit"].map(byId);
const scroll = byId("image-scroll");
const picture = byId("picture");
const image = byId("main-image");
const focusBox = byId("focus-box");
const map = byId("map");
const reduceMotion = matchMedia("(prefers-reduced-motion: reduce)");
const wait = ms => new Promise(resolve => setTimeout(resolve, ms));

let shownJob = null;
let layer = "annotated";
let fit = true;
let displayWidth = 0;
let selected = null;

function inputMode() {
  const mars = form.elements.mode.value === "mars";
  const calibrationZip = byId("calibration").value === "checkerboard";
  byId("video-fields").hidden = mars;
  byId("mars-fields").hidden = !mars;
  video.disabled = mars;
  form.elements.recording.disabled = !mars;
  form.elements.calibration.disabled = !mars;
  byId("calibration-files").hidden = calibrationZip;
  byId("checkerboard-files").hidden = !calibrationZip;
  form.elements.intrinsics.disabled = !mars || calibrationZip;
  form.elements.joint.disabled = !mars || calibrationZip;
  form.elements.checkerboard.disabled = !mars || !calibrationZip;
}

function videoChanged() {
  const file = video.files[0];
  video.setCustomValidity(file && !/\.mp4$/i.test(file.name) ? "请选择 MP4 视频。" : "");
  byId("video-label").textContent = file ? file.name : "选择或拖入道路视频";
  byId("video-meta").textContent = file ? (file.size / 1048576).toFixed(1) + " MB" : "MP4";
}

form.addEventListener("change", inputMode);
video.addEventListener("change", videoChanged);
dropzone.addEventListener("dragover", event => {
  event.preventDefault();
  if (!fields.disabled) dropzone.classList.add("dragging");
});
dropzone.addEventListener("dragleave", () => dropzone.classList.remove("dragging"));
dropzone.addEventListener("drop", event => {
  event.preventDefault();
  dropzone.classList.remove("dragging");
  const file = event.dataTransfer.files[0];
  if (!file || fields.disabled) return;
  const transfer = new DataTransfer();
  transfer.items.add(file);
  video.files = transfer.files;
  videoChanged();
  video.reportValidity();
});

function setStatus(stage, text, fraction, status = "running") {
  const index = stages.findIndex(item => item.dataset.stage === stage);
  const finished = status === "complete" || status === "partial";
  byId("steps").classList.toggle("completed", finished);
  stages.forEach((item, position) => {
    item.classList.toggle("done", finished || position < index);
    item.classList.toggle("active", !finished && status !== "failed" && position === index);
    item.classList.toggle("error", status === "failed" && position === index);
    if (item.classList.contains("active")) item.setAttribute("aria-current", "step");
    else item.removeAttribute("aria-current");
  });
  if (message.textContent !== text) message.textContent = text;
  message.classList.toggle("error", status === "failed");
  progress.hidden = finished || status === "failed";
  if (fraction == null) progress.removeAttribute("value");
  else progress.value = Math.max(0, Math.min(fraction, 1));
}

function upload(data) {
  return new Promise((resolve, reject) => {
    const request = new XMLHttpRequest();
    request.open("POST", "/api/jobs");
    request.responseType = "json";
    request.upload.onprogress = event => {
      const fraction = event.lengthComputable ? event.loaded / event.total : null;
      const label = fraction === null ? "正在导入录制" : "正在导入录制 " + Math.round(fraction * 100) + "%";
      setStatus("prepare", label, fraction);
    };
    request.onload = () => {
      if (request.status === 202) resolve(request.response);
      else reject(new Error(request.response?.message || "无法导入录制，请检查文件后重试。"));
    };
    request.onerror = () => reject(new Error("无法连接本机工作台，请检查启动窗口。"));
    request.send(data);
  });
}

async function getJson(url) {
  const response = await fetch(url, {cache: "no-store"});
  if (!response.ok) throw new Error(response.status === 404 ? "找不到这次处理结果，请重新导入录制。" : "无法读取处理结果，请检查本机工作台。");
  return response.json();
}

async function monitor(id) {
  let failures = 0;
  while (true) {
    let job;
    try {
      job = await getJson("/api/jobs/" + id);
      failures = 0;
    } catch (error) {
      if (++failures >= 3) throw error;
      await wait(1100);
      continue;
    }
    const stage = job.stage === "validate" ? "prepare" : job.stage;
    setStatus(stage, job.message, job.fraction, job.status);
    if (job.status === "failed") return;
    if (job.status === "complete" || job.status === "partial") {
      await showResult(job);
      return;
    }
    await wait(750);
  }
}

form.addEventListener("submit", async event => {
  event.preventDefault();
  if (fields.disabled) return;
  const data = new FormData(form);
  fields.disabled = true;
  byId("generate").firstChild.textContent = "正在处理 ";
  setStatus("prepare", "正在导入录制", null);
  try {
    const job = await upload(data);
    history.replaceState(null, "", "#" + job.id);
    await monitor(job.id);
  } catch (error) {
    setStatus("prepare", error.message, null, "failed");
  } finally {
    fields.disabled = false;
    byId("generate").firstChild.textContent = "生成裂缝长图 ";
  }
});

function artifact(name) {
  return "/api/jobs/" + shownJob.id + "/files/" + name;
}

function formatTime(seconds) {
  const tenths = Math.round(seconds * 10);
  const minutes = Math.floor(tenths / 600);
  const rest = ((tenths % 600) / 10).toFixed(1).padStart(4, "0");
  return String(minutes).padStart(2, "0") + ":" + rest;
}

function coordinates(hit) {
  const xs = hit.polygon.map(point => point[0]);
  const ys = hit.polygon.map(point => point[1]);
  return [Math.min(...xs), Math.min(...ys), Math.max(...xs), Math.max(...ys)];
}

async function showResult(job) {
  const report = await getJson("/api/jobs/" + job.id + "/files/cracks.json");
  shownJob = job;
  selected = null;
  focusBox.hidden = true;
  fit = true;
  byId("placeholder").hidden = true;
  byId("result").hidden = false;
  byId("hits").hidden = false;
  byId("file-actions").hidden = false;
  byId("size").textContent = report.width + " × " + report.height + " px";
  byId("source-name").textContent = job.source;
  byId("source-name").title = job.source;
  byId("hit-count").textContent = report.count + " 处";
  byId("map-end").textContent = formatTime(report.end_seconds);
  byId("png-download").href = artifact("annotated.png") + "?download=1";
  byId("json-download").href = artifact("cracks.json") + "?download=1";
  byId("map-image").src = artifact("overview.png");
  byId("partial").hidden = !report.partial;
  byId("partial").textContent = "已拼接至 " + formatTime(report.end_seconds) + "。后续画面未能连续配准。";
  byId("footer-mode").textContent = (job.mode === "mars" ? "IMU 正投影" : "视频视觉拼接") + " · 透明区域未覆盖";
  byId("no-hits").hidden = report.count !== 0;
  const list = byId("crack-list");
  const markers = byId("map-marks");
  list.replaceChildren();
  markers.replaceChildren();
  report.detections.forEach(hit => {
    const item = document.createElement("li");
    const button = document.createElement("button");
    const label = document.createElement("span");
    const number = document.createElement("i");
    const value = document.createElement("span");
    button.type = "button";
    button.className = "hit-button";
    button.dataset.hit = hit.id;
    button.setAttribute("aria-pressed", "false");
    button.title = hit.frame == null ? "长图区域检测" : "来源帧 " + hit.frame;
    number.textContent = String(hit.id).padStart(2, "0");
    label.className = "label";
    label.append(number, hit.seconds == null ? "长图区域" : formatTime(hit.seconds));
    value.className = "readout";
    value.textContent = (hit.confidence * 100).toFixed(1) + "%";
    button.append(label, value);
    button.addEventListener("click", () => selectHit(hit));
    item.append(button);
    list.append(item);
    const pin = document.createElement("button");
    pin.className = "pin";
    pin.type = "button";
    pin.tabIndex = -1;
    pin.dataset.hit = hit.id;
    pin.setAttribute("aria-label", "裂缝标记 " + hit.id);
    pin.title = "裂缝标记 " + hit.id;
    const [, top, , bottom] = coordinates(hit);
    pin.style.top = (100 * (top + bottom) / 2 / report.height) + "%";
    pin.addEventListener("click", () => selectHit(hit));
    markers.append(pin);
  });
  [...layerButtons, ...zoomButtons].forEach(button => { button.disabled = false; });
  setLayer("annotated");
  resizeImage();
  scroll.scrollTo(0, 0);
  updateViewport();
}

function setLayer(name) {
  layer = name;
  layerButtons.forEach(button => button.setAttribute("aria-pressed", button.dataset.layer === layer));
  image.src = artifact(layer + ".png");
}

function resizeImage(width) {
  if (!shownJob) return;
  const {width: naturalWidth, height} = shownJob.result;
  const gutter = scroll.clientWidth > 500 ? 42 : 28;
  displayWidth = fit ? Math.max(1, Math.min(naturalWidth, scroll.clientWidth - gutter)) : width || displayWidth;
  picture.style.width = displayWidth + "px";
  picture.style.height = (displayWidth / naturalWidth * height) + "px";
  updateViewport();
}

function zoomBy(factor) {
  if (!shownJob) return;
  const previous = displayWidth;
  const center = scroll.scrollTop + scroll.clientHeight / 2 - pictureTop();
  fit = false;
  resizeImage(Math.max(30, Math.min(5600, previous * factor)));
  scroll.scrollTop = pictureTop() + center * displayWidth / previous - scroll.clientHeight / 2;
}

function pictureTop() {
  return picture.getBoundingClientRect().top - scroll.getBoundingClientRect().top + scroll.scrollTop;
}

function updateViewport() {
  if (!shownJob) return;
  const height = picture.offsetHeight;
  if (!height) return;
  const top = Math.max(0, (scroll.scrollTop - pictureTop()) / height);
  const bottom = Math.min(1, (scroll.scrollTop + scroll.clientHeight - pictureTop()) / height);
  byId("map-viewport").style.top = (100 * top) + "%";
  byId("map-viewport").style.height = (100 * Math.max(0, bottom - top)) + "%";
}

function jumpFraction(fraction) {
  scroll.scrollTo({top: pictureTop() + fraction * picture.offsetHeight - scroll.clientHeight / 2,
                   behavior: reduceMotion.matches ? "instant" : "smooth"});
}

function selectHit(hit) {
  if (selected !== null) {
    document.querySelectorAll('[data-hit="' + selected + '"]').forEach(element => {
      element.classList.remove("selected");
      if (element.hasAttribute("aria-pressed")) element.setAttribute("aria-pressed", "false");
    });
  }
  selected = hit.id;
  document.querySelectorAll('[data-hit="' + selected + '"]').forEach(element => {
    element.classList.add("selected");
    if (element.hasAttribute("aria-pressed")) element.setAttribute("aria-pressed", "true");
  });
  const {width, height} = shownJob.result;
  const [left, top, right, bottom] = coordinates(hit);
  focusBox.hidden = false;
  focusBox.style.left = (100 * left / width) + "%";
  focusBox.style.top = (100 * top / height) + "%";
  focusBox.style.width = (100 * (right - left) / width) + "%";
  focusBox.style.height = (100 * (bottom - top) / height) + "%";
  if (matchMedia("(max-width: 690px)").matches) scroll.scrollIntoView({block: "nearest"});
  jumpFraction((top + bottom) / 2 / height);
  if (scroll.scrollWidth > scroll.clientWidth) {
    scroll.scrollLeft = (left + right) / 2 / width * displayWidth - scroll.clientWidth / 2;
  }
}

layerButtons.forEach(button => button.addEventListener("click", () => setLayer(button.dataset.layer)));
byId("zoom-in").addEventListener("click", () => zoomBy(1.3));
byId("zoom-out").addEventListener("click", () => zoomBy(1 / 1.3));
byId("fit").addEventListener("click", () => { fit = true; resizeImage(); });
byId("map-jump").addEventListener("click", event => {
  if (event.detail === 0) {
    scroll.focus();
    return;
  }
  const bounds = map.getBoundingClientRect();
  jumpFraction(Math.max(0, Math.min(1, (event.clientY - bounds.top) / bounds.height)));
});
byId("map-jump").addEventListener("keydown", event => {
  const delta = {ArrowUp: -.2, ArrowDown: .2, PageUp: -1, PageDown: 1}[event.key];
  if (delta === undefined) return;
  event.preventDefault();
  scroll.scrollBy({top: delta * scroll.clientHeight, behavior: reduceMotion.matches ? "instant" : "smooth"});
});
scroll.addEventListener("scroll", updateViewport, {passive: true});
new ResizeObserver(() => resizeImage()).observe(scroll);

inputMode();
const previousJob = location.hash.slice(1);
if (/^[0-9a-f]{32}$/.test(previousJob)) {
  fields.disabled = true;
  monitor(previousJob).catch(error => setStatus("prepare", error.message, null, "failed"))
    .finally(() => { fields.disabled = false; });
}
