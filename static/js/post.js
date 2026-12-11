const postId = new URLSearchParams(location.search).get("id");
const statusEl = document.getElementById("status");

function renderComments(comments) {
  document.getElementById("comment-count").textContent = comments.length;
  document.getElementById("comments").innerHTML = comments.length
    ? comments
        .map(
          (c) => `
          <div class="comment">
            <div class="meta"><span>${escapeHtml(c.author)}</span><span>${formatDate(c.created_at)}</span></div>
            <div class="comment-body">${escapeHtml(c.body)}</div>
          </div>`
        )
        .join("")
    : `<p class="empty">아직 댓글이 없습니다.</p>`;
}

async function loadPost() {
  try {
    const post = await api(`/api/posts/${encodeURIComponent(postId)}`);
    document.title = `${post.title} · 정글 AI 게시판`;
    document.getElementById("post-title").textContent = post.title;
    document.getElementById("post-author").textContent = post.author;
    document.getElementById("post-date").textContent = formatDate(post.created_at);
    document.getElementById("post-tags").innerHTML = renderTags(post.tags);
    document.getElementById("post-body").textContent = post.body;
    renderComments(post.comments);

    statusEl.hidden = true;
    document.getElementById("post").hidden = false;
    document.getElementById("comments-section").hidden = false;
  } catch (err) {
    statusEl.className = "error";
    statusEl.innerHTML = renderError(err);
  }
}

document.getElementById("comment-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  const errorEl = document.getElementById("comment-error");
  errorEl.innerHTML = "";
  try {
    await api(`/api/posts/${postId}/comments`, {
      method: "POST",
      body: {
        author: document.getElementById("comment-author").value,
        body: document.getElementById("comment-body").value,
      },
    });
    document.getElementById("comment-body").value = "";
    const post = await api(`/api/posts/${postId}`);
    renderComments(post.comments);
  } catch (err) {
    errorEl.innerHTML = renderError(err);
  }
});

// Day 4~5: summarize_thread tool 또는 Agent로 연결. 지금은 501 응답을 그대로 보여준다.
document.getElementById("summary-btn").addEventListener("click", async () => {
  const box = document.getElementById("summary");
  box.textContent = "요약 중...";
  try {
    const result = await api("/api/agent/run", {
      method: "POST",
      body: { request: "이 게시글 댓글 흐름을 정리해줘", post_id: Number(postId) },
    });
    box.textContent = result.answer;
  } catch (err) {
    box.textContent = err.message;
  }
});

loadPost();
