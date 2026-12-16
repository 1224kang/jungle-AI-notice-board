// Day 5: AI 도우미 → /api/agent/run
//   Agent가 요청 유형(qa / duplicate_check / writing / summary / weekly_report)을 판단하고 tool을 골라 답한다.
//   "RAG만 사용"을 켜면 Day 3 /api/rag/ask를 그대로 부른다. (Agent와 비교용)
const form = document.getElementById("ask-form");
const questionEl = document.getElementById("question");
const answerEl = document.getElementById("answer");
const askBtn = document.getElementById("ask-btn");
const ragOnlyEl = document.getElementById("rag-only");

function renderRagResult(result) {
  const sources = (result.sources || [])
    .map((s) => `<li><a href="/post.html?id=${s.id}" target="_blank">#${s.id} ${escapeHtml(s.title)}</a></li>`)
    .join("");
  return `<div class="agent-result">
    <div class="agent-answer">${linkPostRefs(result.answer)}</div>
    <div class="agent-section"><h3>참고 게시글</h3>
      ${sources ? `<ul>${sources}</ul>` : `<p class="empty">참고한 게시글이 없습니다.</p>`}</div>
  </div>`;
}

form.addEventListener("submit", async (e) => {
  e.preventDefault();
  const request = questionEl.value.trim();
  if (!request) return;
  const ragOnly = ragOnlyEl.checked;

  askBtn.disabled = true;
  answerEl.className = "post-body status";
  answerEl.textContent = ragOnly
    ? "게시판을 검색하는 중..."
    : "Agent가 요청을 판단하고 tool을 실행하는 중... (10초 정도 걸릴 수 있어요)";

  try {
    const result = ragOnly
      ? await api("/api/rag/ask", { method: "POST", body: { question: request } })
      : await api("/api/agent/run", { method: "POST", body: { request } });
    answerEl.className = "post-body";
    answerEl.innerHTML = ragOnly ? renderRagResult(result) : renderAgentResult(result);
  } catch (err) {
    answerEl.className = "post-body error";
    answerEl.innerHTML = renderError(err);
  } finally {
    askBtn.disabled = false;
  }
});

// 예시 버튼: 입력창에 채우기만 하고 실행은 사용자가 누른다
document.querySelectorAll(".chip").forEach((chip) => {
  chip.addEventListener("click", () => {
    questionEl.value = chip.dataset.q;
    questionEl.focus();
  });
});
