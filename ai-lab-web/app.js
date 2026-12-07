/* AI Lab Solutions — lookup + clipboard */
(() => {
  "use strict";

  const MAX = 62;
  const SOLUTIONS = window.SOLUTIONS || {};

  const form = document.getElementById("lookup");
  const input = document.getElementById("q");
  const status = document.getElementById("status");
  const result = document.getElementById("result");
  const badge = document.getElementById("badge");
  const title = document.getElementById("title");
  const statement = document.getElementById("statement");
  const statementBox = document.querySelector(".statement");
  const filename = document.getElementById("filename");
  const code = document.getElementById("code");
  const codePre = document.getElementById("code-pre");
  const copyBtn = document.getElementById("copy");

  let current = null;
  let statusTimer = 0;

  const pad2 = (n) => String(n).padStart(2, "0");

  function setStatus(text, kind) {
    window.clearTimeout(statusTimer);
    status.className = "status" + (kind ? " " + kind : "");
    status.innerHTML = text ? '<span class="dot" aria-hidden="true"></span>' + text : "";
  }

  function flash(text, kind) {
    setStatus(text, kind);
    if (kind === "ok") {
      statusTimer = window.setTimeout(() => {
        if (current) setStatus(`Q${pad2(current.n)} · code copied to clipboard`, "ok");
      }, 2600);
    }
  }

  function legacyCopy(text) {
    const area = document.createElement("textarea");
    area.value = text;
    area.setAttribute("readonly", "");
    area.style.cssText = "position:fixed;top:0;left:-9999px;opacity:0";
    document.body.appendChild(area);
    area.select();
    let ok = false;
    try {
      ok = document.execCommand("copy");
    } catch (_) {
      ok = false;
    }
    area.remove();
    if (!ok) throw new Error("clipboard unavailable");
  }

  function copyText(text) {
    if (navigator.clipboard && window.isSecureContext) {
      return navigator.clipboard.writeText(text).catch(() => legacyCopy(text));
    }
    return new Promise((resolve) => {
      legacyCopy(text);
      resolve();
    });
  }

  function render(n) {
    const item = SOLUTIONS[String(n)];
    if (!item) {
      result.hidden = true;
      current = null;
      setStatus(`No solution found for Q${n}. Choose a number from 1 to ${MAX}.`, "error");
      return null;
    }

    current = { n, item };
    badge.textContent = "Q" + pad2(n);
    title.textContent = item.title;
    filename.textContent = "q" + pad2(n) + ".cpp";
    code.textContent = item.code;
    statement.textContent = item.statement || "Statement unavailable.";
    codePre.scrollTop = 0;
    codePre.scrollLeft = 0;
    statementBox.open = false;

    result.hidden = false;
    return item;
  }

  function parseNumber(raw) {
    if (raw === null || String(raw).trim() === "") return null;
    const n = Number(raw);
    if (!Number.isInteger(n) || n < 1 || n > MAX) return null;
    return n;
  }

  async function submit(n, { copy = true } = {}) {
    const item = render(n);
    if (!item) return;

    try {
      history.replaceState(null, "", "?q=" + n);
    } catch (_) {
      /* file:// or a sandboxed preview may refuse; the page still works */
    }

    if (copy) {
      result.scrollIntoView({ behavior: "smooth", block: "start" });
    }

    if (!copy) {
      setStatus(`Q${pad2(n)} · press Get code to copy`);
      return;
    }

    try {
      await copyText(item.code);
      flash(`Q${pad2(n)} copied to clipboard`, "ok");
      copyBtn.classList.add("copied");
      copyBtn.textContent = "Copied";
      window.setTimeout(() => {
        copyBtn.classList.remove("copied");
        copyBtn.textContent = "Copy code";
      }, 2200);
    } catch (_) {
      setStatus(`Q${pad2(n)} is ready below — clipboard is blocked, select the code and press Ctrl+C.`, "error");
    }
  }

  form.addEventListener("submit", (event) => {
    event.preventDefault();
    const n = parseNumber(input.value);
    if (n === null) {
      setStatus(`Enter a whole number between 1 and ${MAX}.`, "error");
      input.focus();
      input.select();
      return;
    }
    input.value = n;
    submit(n);
  });

  input.addEventListener("input", () => {
    if (status.classList.contains("error")) setStatus("");
  });

  copyBtn.addEventListener("click", async () => {
    if (!current) return;
    try {
      await copyText(current.item.code);
      flash(`Q${pad2(current.n)} copied to clipboard`, "ok");
      copyBtn.classList.add("copied");
      copyBtn.textContent = "Copied";
      window.setTimeout(() => {
        copyBtn.classList.remove("copied");
        copyBtn.textContent = "Copy code";
      }, 2200);
    } catch (_) {
      setStatus("Clipboard is blocked — select the code and press Ctrl+C.", "error");
    }
  });

  // Support /?q=12 links.
  const fromUrl = parseNumber(new URLSearchParams(location.search).get("q"));
  if (fromUrl !== null) {
    input.value = fromUrl;
    submit(fromUrl, { copy: false });
  } else {
    input.focus();
  }
})();
