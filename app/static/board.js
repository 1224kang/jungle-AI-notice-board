"use strict";

const search = document.querySelector("#search");
const allPostsButton = document.querySelector("#all-posts");
const tagFilters = document.querySelector("#tag-filters");
const feedHeading = document.querySelector("#feed-heading");
const postCount = document.querySelector("#post-count");
const postList = document.querySelector("#post-list");
const feedState = document.querySelector("#feed-state");
const feedMessage = document.querySelector("#feed-message");
const feedHint = document.querySelector("#feed-hint");
const feedAction = document.querySelector("#feed-action");

const composeDialog = document.querySelector("#compose-dialog");
const composeForm = document.querySelector("#compose-form");
const composeMessage = document.querySelector("#compose-message");
const detailDialog = document.querySelector("#detail-dialog");
const detailHeading = document.querySelector("#detail-heading");
const detailMessage = document.querySelector("#detail-message");
const detailContent = document.querySelector("#detail-content");
const summarizeButton = document.querySelector("#summarize-post");
const summaryResult = document.querySelector("#summary-result");
const commentList = document.querySelector("#comment-list");
const commentForm = document.querySelector("#comment-form");
const commentMessage = document.querySelector("#comment-message");

let posts = [];
let activeTag = null;
let feedReady = false;
let activePost = null;
let detailRequest = null;

const dateFormat = new Intl.DateTimeFormat("ko-KR", { dateStyle: "medium" });

function element(tag, text, className) {
  const node = document.createElement(tag);
  node.textContent = text;
  if (className) node.className = className;
  return node;
}

async function requestJson(path, options = {}) {
  const { body, signal, method = body ? "POST" : "GET" } = options;
  let response;
  try {
    response = await fetch(path, {
      method,
      headers: body ? { "Content-Type": "application/json" } : undefined,
      body: body ? JSON.stringify(body) : undefined,
      signal,
    });
  } catch (error) {
    if (error.name === "AbortError") throw error;
    throw new Error("서버에 연결할 수 없어요. 잠시 후 다시 시도해 주세요.");
  }

  if (!response.ok) {
    const errorBody = await response.json().catch(() => null);
    const detail = errorBody?.detail;
    if (typeof detail === "string") throw new Error(detail);
    throw new Error(
      response.status === 422
        ? "입력한 내용을 다시 확인해 주세요."
        : "요청을 처리하지 못했어요. 잠시 후 다시 시도해 주세요.",
    );
  }

  return response.json();
}

function renderMeta(container, author, createdAt) {
  container.replaceChildren(element("span", author));
  const date = new Date(createdAt);
  if (!Number.isNaN(date.getTime())) {
    const time = element("time", dateFormat.format(date));
    time.dateTime = createdAt;
    container.append(time);
  }
}

function renderChips(container, tags) {
  container.replaceChildren(...tags.map((tag) => element("span", "#" + tag, "tag-chip")));
}

function showFeedState(message, hint = "", actionLabel = "", action = null) {
  postList.hidden = true;
  feedState.hidden = false;
  feedMessage.textContent = message;
  feedHint.textContent = hint;
  feedHint.hidden = !hint;
  feedAction.textContent = actionLabel;
  feedAction.hidden = !action;
  feedAction.onclick = action;
}

function renderTagFilters() {
  const counts = new Map();
  for (const post of posts) {
    for (const tag of post.tags) counts.set(tag, (counts.get(tag) ?? 0) + 1);
  }
  const tags = [...counts].sort(([first], [second]) => first.localeCompare(second, "ko"));
  const buttons = tags.map(([name, count]) => {
    const button = element("button", "", "tag-filter");
    button.type = "button";
    button.dataset.tag = name;
    button.append(element("span", name), element("span", String(count), "tag-filter-count"));
    button.addEventListener("click", () => {
      activeTag = activeTag === name ? null : name;
      renderFeed();
    });
    return button;
  });
  tagFilters.replaceChildren(...buttons);
  document.querySelector("#tag-empty").hidden = buttons.length > 0;
}

function postCard(post) {
  const item = element("li", "", "post-card");
  const heading = element("h3", "");
  const title = element("button", post.title, "post-title");
  title.type = "button";
  title.addEventListener("click", () => openPost(post.id));
  heading.append(title);

  const footer = element("div", "", "card-footer");
  const meta = element("div", "", "post-meta");
  renderMeta(meta, post.author, post.created_at);
  footer.append(meta);
  if (post.tags.length) {
    const tags = element("div", "", "tag-list");
    renderChips(tags, post.tags);
    footer.append(tags);
  }
  item.append(heading, element("p", post.body, "post-excerpt"), footer);
  return item;
}

function clearFilters() {
  activeTag = null;
  search.value = "";
  renderFeed();
}

function renderFeed() {
  allPostsButton.setAttribute("aria-pressed", String(activeTag === null));
  for (const button of tagFilters.querySelectorAll("button")) {
    button.setAttribute("aria-pressed", String(button.dataset.tag === activeTag));
  }
  feedHeading.textContent = activeTag === null ? "전체 게시글" : "#" + activeTag;
  if (!feedReady) return;

  const query = search.value.trim().toLocaleLowerCase("ko");
  const visible = posts.filter((post) => {
    if (activeTag !== null && !post.tags.includes(activeTag)) return false;
    const searchable = [post.title, post.author, ...post.tags];
    return searchable.some((value) => value.toLocaleLowerCase("ko").includes(query));
  });
  postCount.hidden = false;
  postCount.textContent = visible.length + "개";

  if (!visible.length) {
    if (query || activeTag !== null) {
      showFeedState("조건에 맞는 게시글이 없어요.", "검색어나 태그를 바꿔 보세요.", "필터 초기화", clearFilters);
    } else {
      showFeedState("아직 게시글이 없어요.", "첫 게시글을 작성해 보세요.", "글 쓰기", openCompose);
    }
    return;
  }

  postList.replaceChildren(...visible.map(postCard));
  postList.hidden = false;
  feedState.hidden = true;
}

async function loadPosts() {
  feedReady = false;
  postCount.hidden = true;
  showFeedState("게시글을 불러오는 중이에요.");
  try {
    posts = await requestJson("/api/posts/list");
    posts.sort((first, second) => second.id - first.id);
    feedReady = true;
    renderTagFilters();
    renderFeed();
  } catch (error) {
    showFeedState("게시글을 불러오지 못했어요.", error.message, "다시 시도", loadPosts);
  }
}

function setMessage(node, message = "") {
  node.textContent = message;
  node.hidden = !message;
}

function openCompose() {
  setMessage(composeMessage);
  composeDialog.showModal();
}

function renderComments(comments) {
  document.querySelector("#comments-heading").textContent = "댓글 " + comments.length;
  document.querySelector("#comment-empty").hidden = comments.length > 0;
  commentList.replaceChildren(
    ...comments.map((comment) => {
      const item = element("li", "");
      const meta = element("div", "", "post-meta");
      renderMeta(meta, comment.author, comment.created_at);
      item.append(meta, element("p", comment.body));
      return item;
    }),
  );
}

async function openPost(id) {
  detailRequest?.abort();
  const controller = new AbortController();
  detailRequest = controller;
  activePost = null;
  detailHeading.textContent = "게시글";
  setMessage(detailMessage, "게시글을 불러오는 중이에요.");
  summarizeButton.disabled = false;
  summaryResult.textContent = "";
  setMessage(commentMessage);
  commentForm.reset();
  detailContent.hidden = true;
  if (!detailDialog.open) detailDialog.showModal();

  try {
    const post = await requestJson("/api/posts/?id=" + encodeURIComponent(id), { signal: controller.signal });
    if (detailRequest !== controller || !detailDialog.open) return;
    activePost = post;
    detailHeading.textContent = post.title;
    renderMeta(document.querySelector("#detail-meta"), post.author, post.created_at);
    renderChips(document.querySelector("#detail-tags"), post.tags);
    document.querySelector("#detail-body").textContent = post.body;
    renderComments(post.comments);
    setMessage(detailMessage);
    detailContent.hidden = false;
  } catch (error) {
    if (error.name !== "AbortError" && detailRequest === controller) {
      setMessage(detailMessage, error.message);
    }
  }
}

summarizeButton.addEventListener("click", async () => {
  const post = activePost;
  if (post === null || summarizeButton.disabled) return;

  summarizeButton.disabled = true;
  summaryResult.textContent = "게시글을 요약하고 있어요.";
  try {
    const { summary } = await requestJson(`/api/posts/${encodeURIComponent(post.id)}/summary`, {
      method: "POST",
      signal: detailRequest.signal,
    });
    if (activePost === post && detailDialog.open) summaryResult.textContent = summary;
  } catch (error) {
    if (error.name !== "AbortError" && activePost === post && detailDialog.open) {
      summaryResult.textContent = error.message;
    }
  } finally {
    if (activePost === post && detailDialog.open) summarizeButton.disabled = false;
  }
});

function trimmedFields(form, fields) {
  const data = new FormData(form);
  return Object.fromEntries(fields.map((field) => [field, data.get(field).trim()]));
}

composeForm.addEventListener("submit", async (event) => {
  event.preventDefault();
  const { title, author, body, tags } = trimmedFields(composeForm, ["title", "author", "body", "tags"]);
  if (!title || !author || !body) {
    setMessage(composeMessage, "제목, 작성자, 내용을 모두 입력해 주세요.");
    return;
  }

  const button = composeForm.querySelector('[type="submit"]');
  button.disabled = true;
  setMessage(composeMessage);
  try {
    await requestJson("/api/posts/", {
      body: { title, author, body, tags: tags.split(",").map((tag) => tag.trim()).filter(Boolean) },
    });
    composeForm.reset();
    composeDialog.close();
    clearFilters();
    await loadPosts();
  } catch (error) {
    setMessage(composeMessage, error.message);
  } finally {
    button.disabled = false;
  }
});

commentForm.addEventListener("submit", async (event) => {
  event.preventDefault();
  const post = activePost;
  if (post === null) return;
  const { author, body } = trimmedFields(commentForm, ["author", "body"]);
  if (!author || !body) {
    setMessage(commentMessage, "작성자와 댓글을 입력해 주세요.");
    return;
  }

  const button = commentForm.querySelector('[type="submit"]');
  button.disabled = true;
  setMessage(commentMessage);
  try {
    const comment = await requestJson("/api/posts/comments?id=" + encodeURIComponent(post.id), {
      body: { author, body },
    });
    if (activePost !== post || !detailDialog.open) return;
    post.comments.push(comment);
    renderComments(post.comments);
    commentForm.reset();
  } catch (error) {
    if (activePost === post) setMessage(commentMessage, error.message);
  } finally {
    button.disabled = false;
  }
});

detailDialog.addEventListener("close", () => {
  detailRequest?.abort();
  detailRequest = null;
  activePost = null;
});
document.querySelectorAll("[data-close]").forEach((button) => {
  button.addEventListener("click", () => button.closest("dialog").close());
});
document.querySelector("#brand-button").addEventListener("click", clearFilters);
allPostsButton.addEventListener("click", clearFilters);
document.querySelector("#open-compose").addEventListener("click", openCompose);
search.addEventListener("input", renderFeed);
loadPosts();

const linkedPost = new URLSearchParams(window.location.search).get("post");
if (linkedPost && /^[1-9]\d*$/.test(linkedPost)) openPost(linkedPost);
