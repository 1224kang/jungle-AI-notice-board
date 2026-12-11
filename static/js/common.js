// 모든 페이지에서 쓰는 공통 함수

/**
 * fetch 래퍼. 실패하면 서버의 {error: {code, message, details}}를 담은 Error를 던진다.
 */
async function api(path, { method = "GET", body } = {}) {
  const options = { method, headers: {} };
  if (body !== undefined) {
    options.headers["Content-Type"] = "application/json";
    options.body = JSON.stringify(body);
  }
  const res = await fetch(path, options);
  const data = await res.json().catch(() => ({}));
  if (!res.ok) {
    const err = new Error(data?.error?.message || `요청 실패 (${res.status})`);
    err.status = res.status;
    err.code = data?.error?.code;
    err.details = data?.error?.details || [];
    throw err;
  }
  return data;
}

function escapeHtml(value) {
  return String(value ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#39;");
}

// "2026-12-11T09:20:00" → "2026-12-11 09:20"
function formatDate(iso) {
  return String(iso || "").replace("T", " ").slice(0, 16);
}

function renderTags(tags) {
  return (tags || [])
    .map((t) => `<a class="tag" href="/?tag=${encodeURIComponent(t)}">#${escapeHtml(t)}</a>`)
    .join("");
}

// 오류 메시지 + 필드별 상세를 HTML로
function renderError(err) {
  const details = (err.details || [])
    .map((d) => `<li>${escapeHtml(d.field)}: ${escapeHtml(d.message)}</li>`)
    .join("");
  return `${escapeHtml(err.message)}${details ? `<ul>${details}</ul>` : ""}`;
}

// 현재 페이지 메뉴 강조
document.querySelectorAll(".site-header nav a").forEach((a) => {
  if (a.getAttribute("href") === location.pathname) a.classList.add("active");
});
