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

// Day 5: Agent summary 유형 (get_post → LLM 요약)
document.getElementById("summary-btn").addEventListener("click", async () => {
  const box = document.getElementById("summary");
  const btn = document.getElementById("summary-btn");
  btn.disabled = true;
  box.innerHTML = `<p class="status">AI가 글과 댓글을 읽고 있어요...</p>`;
  try {
    const result = await api("/api/agent/run", {
      method: "POST",
      body: { request: "이 게시글 댓글 흐름을 정리해줘", post_id: Number(postId) },
    });
    box.innerHTML = renderAgentResult(result);
  } catch (err) {
    box.innerHTML = `<p class="error">${renderError(err)}</p>`;
  } finally {
    btn.disabled = false;
  }
});

loadPost();
