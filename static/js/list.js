const params = new URLSearchParams(location.search);
const tag = params.get("tag") || "";
const q = params.get("q") || "";

const listEl = document.getElementById("post-list");
const statusEl = document.getElementById("status");
document.getElementById("q").value = q;

if (tag) {
  document.getElementById("active-tag").innerHTML =
    `태그: <span class="tag">#${escapeHtml(tag)}</span><a href="/">필터 해제</a>`;
}

document.getElementById("search-form").addEventListener("submit", (e) => {
  e.preventDefault();
  const next = new URLSearchParams();
  const value = document.getElementById("q").value.trim();
  if (value) next.set("q", value);
  if (tag) next.set("tag", tag);
  location.search = next.toString();
});

async function loadPosts() {
  const query = new URLSearchParams();
  if (tag) query.set("tag", tag);
  if (q) query.set("q", q);

  try {
    const data = await api(`/api/posts?${query}`);
    statusEl.textContent = data.count ? `게시글 ${data.count}개` : "게시글이 없습니다.";
    listEl.innerHTML = data.posts
      .map(
        (p) => `
        <li class="post-item">
          <a class="post-title" href="/post.html?id=${p.id}">${escapeHtml(p.title)}</a>
          ${p.comment_count ? `<span class="comment-count">[${p.comment_count}]</span>` : ""}
          <div class="meta"><span>${escapeHtml(p.author)}</span><span>${formatDate(p.created_at)}</span></div>
          <div class="tags">${renderTags(p.tags)}</div>
        </li>`
      )
      .join("");
  } catch (err) {
    statusEl.className = "error";
    statusEl.innerHTML = renderError(err);
  }
}

loadPosts();
