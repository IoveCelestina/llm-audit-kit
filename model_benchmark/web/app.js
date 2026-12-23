/* global document, fetch, setInterval */
const targets = document.getElementById("targets");
const message = document.getElementById("message");
let lastStatus = "";
let meowPackages = [];
let targetSequence = 0;
let catalog = [];
let presets = {};
let suiteNames = {};
let efforts = [];
let revision = 0;
const byId = (id) => document.getElementById(id);
const numericFields = {
  repetitions: "repetitions",
  max_output_tokens: "max-tokens",
  timeout_seconds: "timeout",
  seed: "seed",
  request_limit: "request-limit",
  output_limit: "output-limit",
  swap_pairs: "swap-pairs",
  numeric_samples: "numeric-samples",
  pamela_repetitions: "pamela-repetitions",
};
const states = {
  idle: "准备就绪",
  prepared: "核对计划",
  running: "评测中",
  completed: "已完成",
  completed_with_errors: "已结束 · 有错误",
  cancelled: "已停止",
  failed: "运行失败",
};
function appendOption(field, name) {
  const option = document.createElement("option");
  option.value = name;
  option.textContent = name;
  field.append(option);
}
function selectedSuites() {
  return Array.from(document.querySelectorAll(".suite-grid input:checked"), (field) => field.value);
}
function invalidate() {
  revision += 1;
  byId("estimate-table").hidden = true;
  for (const id of ["planned", "reserved", "skipped"]) byId(id).textContent = "—";
  byId("estimate-result").textContent = "";
  const selected = selectedSuites();
  for (const button of byId("presets").children) {
    const preset = presets[button.dataset.preset];
    button.setAttribute(
      "aria-pressed",
      String(preset.length === selected.length && preset.every((s) => selected.includes(s)))
    );
  }
  const tools = catalog.filter((tool) => selected.includes(tool.name));
  const missing = tools.filter((tool) => !tool.installed);
  byId("tool-status").textContent = missing.length
    ? "待准备 · " + missing.map((tool) => suiteNames[tool.name]).join("、")
    : tools.length
      ? "所选资源已就绪"
      : "仅使用内置功能";
}
function choosePreset(event) {
  const preset = presets[event.target.dataset.preset];
  if (!preset) return;
  for (const field of document.querySelectorAll(".suite-grid input")) field.checked = preset.includes(field.value);
  invalidate();
}
function updateEffort(card) {
  const mode = card.querySelector('[name="effort"]').value;
  for (const key of ["low", "high", "probe", "difficulty"]) {
    card.querySelector('[name="' + key + '"]').disabled =
      mode === "off" ||
      (key === "high" && mode === "control") ||
      (key === "difficulty" && card.querySelector('[name="probe"]').value === "auto");
  }
}

function showError(error) {
  message.className = "error-message";
  message.textContent = error.message;
}
function showMessage(text) {
  message.className = "";
  message.textContent = text;
}
async function api(path, body) {
  const options =
    body === undefined
      ? {}
      : {
          method: "POST",
          headers: { "Content-Type": "application/json", "X-Workbench": "1" },
          body: JSON.stringify(body),
        };
  const response = await fetch(path, options);
  const value = await response.json();
  if (!response.ok) throw new Error(value.error || JSON.stringify(value));
  return value;
}
function addTarget(value = {}, configured = false) {
  const card = document.getElementById("target-template").content.firstElementChild.cloneNode(true);
  for (const key of ["low", "high"]) {
    const field = card.querySelector('[name="' + key + '"]');
    for (const item of efforts) appendOption(field, item);
    field.value = key;
  }
  for (const field of card.querySelectorAll("[name]")) {
    if (Object.hasOwn(value, field.name)) {
      if (field.type === "checkbox") field.checked = value[field.name];
      else field.value = field.name === "parameters" ? JSON.stringify(value[field.name], null, 2) : value[field.name];
    }
  }
  if (configured) card.querySelector('[name="api_key"]').placeholder = "已配置；留空保留，修改地址后需重填";
  const listId = `meow-models-${++targetSequence}`;
  card.querySelector("datalist").id = listId;
  card.querySelector('[name="meow_claimed_model"]').setAttribute("list", listId);
  targets.append(card);
  card.querySelector("h3").textContent = "渠道 " + String(targetSequence).padStart(2, "0");
  updateEffort(card);
  updateMeowOptions(card);
}
function updateMeowOptions(card) {
  const family = card.querySelector('[name="meow_family"]').value;
  const protocol = card.querySelector('[name="protocol"]').value;
  const list = card.querySelector("datalist");
  list.replaceChildren();
  let selected;
  for (const pack of meowPackages) {
    if (pack.family === family && pack.protocol === protocol) selected = pack;
  }
  if (selected) {
    for (const model of selected.models) {
      const option = document.createElement("option");
      option.value = model.id;
      list.append(option);
    }
  }
  card.querySelector("[data-meow-help]").textContent = selected
    ? "选择要对照的官方模型基准，可与接口模型名不同；候选已按上方协议筛选。"
    : "请先准备社区基准；若仍无候选，说明所选模型族与协议没有配套基准。";
}
function targetChanged(event) {
  updateEffort(event.target.closest(".target"));
  if (["meow_family", "protocol"].includes(event.target.name)) updateMeowOptions(event.target.closest(".target"));
}
function readConfig() {
  const channels = [];
  for (const card of targets.children) {
    const value = {};
    for (const field of card.querySelectorAll("[name]")) {
      value[field.name] = field.type === "checkbox" ? field.checked : field.value.trim();
    }
    value.parameters = JSON.parse(value.parameters);
    channels.push(value);
  }
  const selected = selectedSuites();
  const lengths = document.getElementById("context-tokens").value.split(",");
  const contextTokens = [];
  for (const length of lengths) contextTokens.push(Number(length.trim()));
  return {
    targets: channels,
    suites: selected,
    ...Object.fromEntries(Object.entries(numericFields).map(([key, id]) => [key, Number(byId(id).value)])),
    context_tokens: contextTokens,
    proxy: document.getElementById("proxy").value.trim(),
    meow_noncommercial: document.getElementById("meow-license").checked,
    meow_tier: document.getElementById("meow-tier").value,
  };
}
function requestBody() {
  return { config: readConfig(), save_keys: document.getElementById("save-keys").checked };
}
async function saveConfig() {
  try {
    await api("/api/config", requestBody());
    showMessage("配置已保存。");
  } catch (error) {
    showError(error);
  }
}
async function estimateRun() {
  try {
    const expected = ++revision;
    const value = await api("/api/estimate", requestBody());
    if (expected !== revision) return;
    byId("planned").textContent = value.request_ceiling.toLocaleString();
    byId("reserved").textContent = value.output_ceiling.toLocaleString();
    byId("skipped").textContent = value.items.filter((item) => item.skip).length;
    byId("plan").replaceChildren();
    for (const item of value.items) {
      const row = document.createElement("tr");
      const notes =
        item.skip ||
        item.reference ||
        item.condition ||
        item.candidate ||
        (item.suite === "dubias" ? "未匹配 · 仅库内排序" : "—");
      for (const entry of [item.target, suiteNames[item.suite] || item.suite, item.requests, item.tokens, notes]) {
        const cell = document.createElement("td");
        cell.textContent = entry.toLocaleString();
        row.append(cell);
      }
      if (item.skip) row.className = "muted";
      byId("plan").append(row);
    }
    byId("estimate-table").hidden = !value.items.length;
    byId("estimate-result").textContent = [...value.problems, ...value.community_budgets, value.note].join(" · ");
    byId("estimate-result").className = value.problems.length ? "error-message" : "muted";
    showMessage(value.problems.join(" · ") || "运行计划已更新");
  } catch (error) {
    showError(error);
  }
}
async function startRun() {
  document.getElementById("start").disabled = true;
  try {
    await api("/api/start", requestBody());
    showMessage("");
    await pollStatus();
  } catch (error) {
    showError(error);
  } finally {
    await pollStatus();
  }
}
async function stopRun() {
  try {
    await api("/api/stop", {});
    showMessage("已停止，已完成的结果保留在报告中。");
    await pollStatus();
  } catch (error) {
    showError(error);
  }
}
async function loadCatalog() {
  const value = await api("/api/community/catalog");
  catalog = value.tools;
  byId("sources").replaceChildren();
  for (const tool of value.tools) {
    const link = document.createElement("a");
    link.href = tool.source + "/tree/" + tool.commit;
    link.target = "_blank";
    link.rel = "noreferrer";
    link.textContent = [suiteNames[tool.name], tool.commit.slice(0, 8), tool.license].join(" · ");
    byId("sources").append(link);
  }
  byId("claims").replaceChildren();
  for (const name of new Set(Object.values(value.candidates).flat())) appendOption(byId("claims"), name);
  invalidate();
  meowPackages = value.meow;
  for (const card of targets.children) updateMeowOptions(card);
}
async function prepareTools() {
  const button = document.getElementById("prepare");
  button.disabled = true;
  try {
    showMessage("正在下载固定版本社区工具与基准，不发送模型请求……");
    await api("/api/community/prepare", {
      tools: catalog.filter((tool) => selectedSuites().includes(tool.name)).map((tool) => tool.name),
      proxy: document.getElementById("proxy").value.trim(),
    });
    await loadCatalog();
    showMessage("已校验所选资源，未发送模型请求。");
  } catch (error) {
    showError(error);
  } finally {
    button.disabled = false;
  }
}
async function loadReports() {
  const values = await api("/api/reports");
  const list = document.getElementById("reports");
  list.replaceChildren();
  for (const value of values) {
    const row = document.createElement("div");
    const link = document.createElement(value.url ? "a" : "span");
    if (value.url) {
      link.href = value.url;
      link.target = "_blank";
      link.rel = "noreferrer";
    }
    link.textContent = value.id;
    const button = document.createElement("button");
    button.textContent = value.url ? "离线重算 Dubias" : "恢复中断报告";
    button.dataset.run = value.id;
    button.dataset.operation = value.url ? "rescore" : "recover";
    row.append(link, button);
    list.append(row);
  }
  if (!values.length) list.textContent = "完成首批评测后，HTML 报告会出现在这里。";
}
async function reviewSavedReport(event) {
  const button = event.target.closest("[data-run]");
  if (!button) return;
  button.disabled = true;
  try {
    const result = await api("/api/reports/" + button.dataset.run + "/" + button.dataset.operation, {});
    await loadReports();
    showMessage("离线报告已生成 · " + result.id);
    byId("history").scrollIntoView();
  } catch (error) {
    showError(error);
  } finally {
    button.disabled = false;
  }
}
async function pollStatus() {
  try {
    const value = await api("/api/status");
    const running = value.status === "running" || value.status === "prepared";
    document.getElementById("start").disabled = running;
    byId("stop").hidden = !running;
    byId("state").textContent = states[value.status];
    byId("latest").hidden = running || !value.id;
    if (value.id) byId("latest").href = "/reports/" + value.id + "/report.html";
    byId("progress").max = Math.max(value.total, 1);
    byId("progress").value = value.completed;
    byId("progress-text").textContent = value.id
      ? `${value.completed} / ${value.total} 次请求上限\n已预留 ${value.meter.reserved.toLocaleString()} token\n` +
        (running ? value.current : "本批次已结束")
      : "尚未运行";
    if (value.error) showError(new Error(value.error));
    if (lastStatus !== value.status) {
      lastStatus = value.status;
      await loadReports();
    }
  } catch (error) {
    showError(error);
  }
}
function addEmptyTarget() {
  addTarget();
  invalidate();
}
function removeTarget(event) {
  if (event.target.closest(".remove-target")) {
    event.target.closest(".target").remove();
    invalidate();
  }
}
async function initialize() {
  try {
    const value = await api("/api/config");
    presets = value.presets;
    efforts = value.efforts;
    suiteNames = value.suites;
    const config = value.config;
    for (const target of config.targets) addTarget(target, value.key_configured.includes(target.label));
    if (!config.targets.length) addTarget();
    const fields = {
      ...numericFields,
      proxy: "proxy",
      meow_tier: "meow-tier",
    };
    for (const [name, id] of Object.entries(fields)) document.getElementById(id).value = config[name];
    document.getElementById("context-tokens").value = config.context_tokens.join(",");
    document.getElementById("meow-license").checked = config.meow_noncommercial;
    for (const field of document.querySelectorAll(".suite-grid input"))
      field.checked = config.suites.includes(field.value);
    await loadCatalog();
    await pollStatus();
  } catch (error) {
    showError(error);
  }
}
targets.addEventListener("click", removeTarget);
byId("presets").addEventListener("click", choosePreset);
byId("reports").addEventListener("click", reviewSavedReport);
document.querySelector("main").addEventListener("input", invalidate);
targets.addEventListener("change", targetChanged);
document.getElementById("add-target").addEventListener("click", addEmptyTarget);
document.getElementById("save").addEventListener("click", saveConfig);
document.getElementById("estimate").addEventListener("click", estimateRun);
document.getElementById("start").addEventListener("click", startRun);
document.getElementById("stop").addEventListener("click", stopRun);
document.getElementById("prepare").addEventListener("click", prepareTools);
initialize();
setInterval(pollStatus, 1500);
