const API_URL = "http://localhost:8000/predict";

async function getActiveTabTitle() {
  const [tab] = await chrome.tabs.query({ active: true, currentWindow: true });
  const [{ result }] = await chrome.scripting.executeScript({
    target: { tabId: tab.id },
    func: () => {
      const h1 = document.querySelector("h1");
      return (h1 && h1.innerText.trim()) || document.title;
    },
  });
  return result || "";
}

async function classify(headline) {
  const res = await fetch(API_URL, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ headline }),
  });
  if (!res.ok) throw new Error(`API error ${res.status}`);
  return res.json();
}

async function run() {
  const headlineEl = document.getElementById("headline");
  const resultEl = document.getElementById("result");
  const confEl = document.getElementById("conf");

  resultEl.textContent = "";
  confEl.textContent = "";

  try {
    const headline = await getActiveTabTitle();
    headlineEl.textContent = headline || "(no headline found)";
    if (!headline) return;

    const { label, confidence } = await classify(headline);
    resultEl.textContent = label.toUpperCase();
    resultEl.className = label;
    confEl.textContent = `confidence: ${(confidence * 100).toFixed(1)}%`;
  } catch (err) {
    resultEl.textContent = "Error";
    confEl.textContent = String(err.message || err);
  }
}

document.getElementById("check").addEventListener("click", run);
document.addEventListener("DOMContentLoaded", run);
