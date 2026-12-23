/* global document, URL, Blob */
function switchPane(event) {
  const button = event.target.closest("[data-pane]");
  if (!button) return;
  for (const item of document.querySelectorAll("[data-pane]")) {
    item.classList.toggle("active", item === button);
  }
  for (const section of document.querySelectorAll("[data-section]")) {
    section.hidden = section.dataset.section !== button.dataset.pane;
  }
}
function filterRows(event) {
  const term = event.target.value.toLowerCase();
  for (const row of document.querySelectorAll("[data-search]")) {
    row.hidden = !row.dataset.search.toLowerCase().includes(term);
  }
}
function toggleTheme() {
  document.body.dataset.theme = document.body.dataset.theme === "dark" ? "light" : "dark";
}
function exportReport() {
  const value = document.getElementById("report-data").textContent;
  const blob = new Blob([value], { type: "application/json" });
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = "benchmark-results.json";
  link.click();
  URL.revokeObjectURL(url);
}
document.querySelector(".tab-bar").addEventListener("click", switchPane);
document.getElementById("search").addEventListener("input", filterRows);
document.getElementById("theme").addEventListener("click", toggleTheme);
document.getElementById("export").addEventListener("click", exportReport);
