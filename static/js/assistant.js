// Day 3: /api/rag/ask 연결. 응답 형식(예정): { answer, sources: [{ id, title }] }
const answerEl = document.getElementById("answer");
const sourcesEl = document.getElementById("sources");

document.getElementById("ask-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  const question = document.getElementById("question").value.trim();
  if (!question) return;

  answerEl.className = "post-body status";
  answerEl.textContent = "게시판을 검색하는 중...";
  sourcesEl.innerHTML = "";

  try {
    const result = await api("/api/rag/ask", { method: "POST", body: { question } });
    answerEl.className = "post-body";
    answerEl.textContent = result.answer;
    sourcesEl.innerHTML = (result.sources || [])
      .map(
        (s) => `<li class="post-item"><a class="post-title" href="/post.html?id=${s.id}">#${s.id} ${escapeHtml(s.title)}</a></li>`
      )
      .join("") || `<p class="empty">참고한 게시글이 없습니다.</p>`;
  } catch (err) {
    answerEl.className = "post-body error";
    answerEl.textContent = err.message;
  }
});
