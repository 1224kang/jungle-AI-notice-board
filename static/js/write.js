const errorEl = document.getElementById("form-error");

function readForm() {
  return {
    author: document.getElementById("author").value,
    title: document.getElementById("title").value,
    body: document.getElementById("body").value,
    tags: document
      .getElementById("tags")
      .value.split(",")
      .map((t) => t.trim())
      .filter(Boolean),
  };
}

document.getElementById("post-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  errorEl.innerHTML = "";
  try {
    const post = await api("/api/posts", { method: "POST", body: readForm() });
    location.href = `/post.html?id=${post.id}`;
  } catch (err) {
    errorEl.innerHTML = renderError(err);
  }
});

// Day 5 통합 시나리오: 초안을 Agent에 보내 중복 여부, 추천 제목/태그, 참고 게시글을 받는다.
//   1. 초안 입력 → 2. "AI로 점검" → 3~5. Agent(detect_duplicate → get_post → suggest_tags) → 6. 적용 후 저장
const checkBtn = document.getElementById("check-btn");
const checkBox = document.getElementById("check-result");
let lastResult = null;

checkBtn.addEventListener("click", async () => {
  const { title, body } = readForm();
  errorEl.innerHTML = "";
  if (!title.trim() && !body.trim()) {
    errorEl.textContent = "제목이나 본문을 먼저 입력해 주세요.";
    return;
  }
  checkBtn.disabled = true;
  checkBox.innerHTML = `<p class="status">AI가 비슷한 글을 찾고 초안을 점검하고 있어요... (10초 정도 걸릴 수 있어요)</p>`;
  try {
    lastResult = await api("/api/agent/run", {
      method: "POST",
      body: {
        request: "이 질문을 게시판에 새 글로 올려도 될까? 중복 여부를 확인하고 제목과 태그를 추천해줘.",
        title: title.trim() || null,
        body: body.trim() || title.trim(),
      },
    });
    checkBox.innerHTML = renderAgentResult(lastResult, { applyable: true });
  } catch (err) {
    checkBox.innerHTML = `<p class="error">${renderError(err)}</p>`;
  } finally {
    checkBtn.disabled = false;
  }
});

// 추천 제목/태그 "적용" 버튼 (결과 HTML이 매번 바뀌어서 이벤트 위임)
checkBox.addEventListener("click", (e) => {
  const btn = e.target.closest("[data-apply]");
  if (!btn || !lastResult) return;
  if (btn.dataset.apply === "title") {
    document.getElementById("title").value = lastResult.suggested_title;
  } else if (btn.dataset.apply === "body") {
    const bodyEl = document.getElementById("body");
    if (bodyEl.value.trim() && !confirm("지금 쓴 본문을 추천 본문으로 바꿀까요?")) return;
    bodyEl.value = lastResult.suggested_body;
  } else if (btn.dataset.apply === "tags") {
    const input = document.getElementById("tags");
    const current = input.value.split(",").map((t) => t.trim()).filter(Boolean);
    const merged = [...current];
    for (const t of lastResult.suggested_tags) {
      if (!merged.some((m) => m.toLowerCase() === t.toLowerCase())) merged.push(t);
    }
    input.value = merged.slice(0, 10).join(", ");
  }
  btn.textContent = "적용됨";
  btn.disabled = true;
});
