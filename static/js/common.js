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

// ---------- Day 5: Agent 결과 표시 ----------

const DUPLICATE_LABEL = {
  high: { text: "중복 가능성 높음", cls: "high" },
  possible: { text: "비슷한 글 있음", cls: "possible" },
  none: { text: "중복 없음", cls: "none" },
};

const TOOL_LABEL = {
  rag_answer: "RAG 검색",
  search_posts: "search_posts",
  get_post: "get_post",
  detect_duplicate: "detect_duplicate",
  suggest_tags: "suggest_tags",
  create_post_draft: "create_post_draft",
};

// 답변 속 [#18 제목] 또는 #18을 게시글 링크로 바꾼다. (escape 후에 처리)
// 원문에서 #숫자를 먼저 찾고 조각마다 escape한다. (escape 후에 찾으면 &#39; 같은 엔티티가 링크가 된다)
function linkPostRefs(text) {
  return String(text ?? "")
    .split(/(#\d+)/)
    .map((part) => {
      const m = part.match(/^#(\d+)$/);
      return m ? `<a href="/post.html?id=${m[1]}">${part}</a>` : escapeHtml(part);
    })
    .join("");
}

/**
 * /api/agent/run 응답을 HTML로. 값이 있는 항목만 보여 준다.
 * options.applyable=true면 추천 제목·태그에 "적용" 버튼을 붙인다. (글쓰기 화면)
 */
function renderAgentResult(r, { applyable = false } = {}) {
  const parts = [];

  if (r.duplicate) {
    const d = DUPLICATE_LABEL[r.duplicate.level] || { text: r.duplicate.level, cls: "" };
    const suggestion =
      r.suggestion === "comment"
        ? "기존 글에 댓글로 질문하는 것을 추천해요."
        : r.suggestion === "new_post"
          ? "새 글로 올려도 좋아요."
          : "";
    parts.push(`<div class="agent-row">
      <span class="badge ${d.cls}">${escapeHtml(d.text)}</span>
      <span>${escapeHtml(suggestion)}</span></div>`);
  }

  parts.push(`<div class="agent-answer">${linkPostRefs(r.answer)}</div>`);

  if (r.suggested_title) {
    parts.push(`<div class="agent-section"><h3>추천 제목</h3>
      <div class="agent-row"><span class="suggested-title">${escapeHtml(r.suggested_title)}</span>
      ${applyable ? `<button type="button" class="secondary small" data-apply="title">적용</button>` : ""}</div></div>`);
  }

  if (r.suggested_body) {
    parts.push(`<div class="agent-section"><h3>추천 본문 구조</h3>
      <pre class="suggested-body">${escapeHtml(r.suggested_body)}</pre>
      ${applyable ? `<button type="button" class="secondary small" data-apply="body">본문에 적용</button>` : ""}</div>`);
  }

  if (r.warnings?.length) {
    parts.push(r.warnings.map((w) => `<p class="warning">⚠️ ${escapeHtml(w)}</p>`).join(""));
  }

  if (r.suggested_tags?.length) {
    const tags = r.suggested_tags.map((t) => `<span class="tag">#${escapeHtml(t)}</span>`).join("");
    parts.push(`<div class="agent-section"><h3>추천 태그</h3>
      <div class="agent-row"><span>${tags}</span>
      ${applyable ? `<button type="button" class="secondary small" data-apply="tags">적용</button>` : ""}</div></div>`);
  }

  if (r.top_tags?.length) {
    const items = r.top_tags.map((t) => `<li>#${escapeHtml(t.tag)} <span class="meta">${t.count}개</span></li>`).join("");
    parts.push(`<div class="agent-section"><h3>많이 나온 주제</h3><ul>${items}</ul></div>`);
  }

  if (r.related_posts?.length) {
    const items = r.related_posts
      .map(
        (p) => `<li><a href="/post.html?id=${p.id}" target="_blank">#${p.id} ${escapeHtml(p.title)}</a>
          ${p.score != null ? `<span class="meta">유사도 ${Number(p.score).toFixed(2)}</span>` : ""}</li>`,
      )
      .join("");
    parts.push(`<div class="agent-section"><h3>참고 게시글</h3><ul>${items}</ul></div>`);
  }

  const tools = (r.tools_used || []).map((t) => `<code>${escapeHtml(TOOL_LABEL[t] || t)}</code>`).join(" → ");
  const steps = (r.steps || [])
    .map((s) => {
      const mark = s.tool ? (s.ok ? "✅" : "❌") : "•";
      const name = s.tool ? `<code>${escapeHtml(s.tool)}</code> ` : "";
      const why = s.thought ? `<div class="meta">${escapeHtml(s.thought)} (${escapeHtml(s.planner || "")})</div>` : "";
      return `<li>${mark} ${name}${escapeHtml(s.summary)}${why}</li>`;
    })
    .join("");
  parts.push(`<details class="agent-trace">
    <summary>사용한 tool: ${tools || "없음"} <span class="meta">· 유형 ${escapeHtml(r.type)} · ${escapeHtml(r.status)}</span></summary>
    <ol>${steps}</ol>
    <div class="meta">run_id ${escapeHtml(r.run_id)} · <a href="/api/agent/runs/${encodeURIComponent(r.run_id)}" target="_blank">실행 로그</a></div>
  </details>`);

  return `<div class="agent-result">${parts.join("")}</div>`;
}
