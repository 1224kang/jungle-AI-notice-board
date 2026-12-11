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

// Day 5 통합 시나리오: Agent가 중복 여부, 추천 제목/태그, 참고 게시글을 제안한다.
// 지금은 501 응답 메시지를 그대로 보여준다.
document.getElementById("check-btn").addEventListener("click", async () => {
  const box = document.getElementById("check-result");
  const { title, body, tags } = readForm();
  box.textContent = "AI가 점검 중...";
  try {
    const result = await api("/api/agent/run", {
      method: "POST",
      body: { request: "이 질문을 새 글로 올려도 될까?", draft: { title, body, tags } },
    });
    box.textContent = result.answer;
  } catch (err) {
    box.textContent = err.message;
  }
});
