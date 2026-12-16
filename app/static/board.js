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
  resetReview();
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
    resetReview();
    composeDialog.close();
    clearFilters();
    await loadPosts();
  } catch (error) {
    setMessage(composeMessage, error.message);
  } finally {
    button.disabled = false;
  }
});

// 통합 시나리오: 글 쓰기 화면의 "AI로 점검"
//   초안을 /api/agent/review로 보내면 에이전트가 유사 글 검색 → 상세 조회 → 태그 확인을 하고
//   중복 가능성, 새 글/댓글 제안, 관련 글, 추천 제목·태그를 돌려줘요. 사용자는 골라 넣고 "게시하기"로 저장해요.
const review = document.querySelector("#review");
const reviewStatus = document.querySelector("#review-status");
const reviewContent = document.querySelector("#review-content");
const reviewButton = document.querySelector("#review-button");
const LEVEL_LABELS = { high: "높음", medium: "보통", low: "낮음" };
let reviewRequest = null;

function resetReview() {
  reviewRequest?.abort();
  reviewRequest = null;
  review.hidden = true;
  reviewContent.hidden = true;
  reviewButton.disabled = false;
}

function postLink(id, title) {
  const link = element("a", `#${id} ${title}`);
  link.href = `/?post=${encodeURIComponent(id)}`;
  link.target = "_blank";  // 새 탭: 작성 중인 초안이 사라지지 않게
  link.rel = "noopener";
  return link;
}

function currentTags() {
  return composeForm.elements.tags.value.split(",").map((tag) => tag.trim()).filter(Boolean);
}

function renderReview(result) {
  const level = document.querySelector("#review-level");
  level.textContent = LEVEL_LABELS[result.duplicate_level] ?? result.duplicate_level;
  level.className = `review-level review-level-${result.duplicate_level}`;
  document.querySelector("#review-duplicate").textContent = result.duplicate_reason;

  const recommendation = document.querySelector("#review-recommendation");
  const rec = result.recommendation;
  recommendation.replaceChildren();
  if (rec.action === "comment" && rec.target_post_id) {
    recommendation.append("새 글 대신 기존 글 ", postLink(rec.target_post_id, rec.target_title), "에 댓글로 묻는 걸 추천해요. ");
  } else {
    recommendation.append("새 글로 올리는 걸 추천해요. ");
  }
  recommendation.append(rec.reason);

  const related = document.querySelector("#review-related");
  related.replaceChildren();
  document.querySelector("#review-no-related").hidden = result.related_posts.length > 0;
  for (const post of result.related_posts) {
    const item = document.createElement("li");
    item.append(postLink(post.id, post.title), element("span", post.reason));
    related.append(item);
  }

  const titles = document.querySelector("#review-titles");
  titles.replaceChildren();
  for (const title of result.improved_titles) {
    const button = element("button", title, "review-choice");
    button.type = "button";
    button.addEventListener("click", () => {
      composeForm.elements.title.value = title;
      for (const other of titles.children) other.setAttribute("aria-pressed", String(other === button));
    });
    titles.append(button);
  }

  const tags = document.querySelector("#review-tags");
  tags.replaceChildren();
  for (const tag of result.tags) {
    const button = element("button", `#${tag}`, "review-choice");
    button.type = "button";
    button.setAttribute("aria-pressed", String(currentTags().includes(tag)));
    button.addEventListener("click", () => {
      const now = currentTags();
      const next = now.includes(tag) ? now.filter((t) => t !== tag) : [...now, tag];
      composeForm.elements.tags.value = next.join(", ");
      button.setAttribute("aria-pressed", String(next.includes(tag)));
    });
    tags.append(button);
  }

  document.querySelector("#review-summary").textContent = result.summary;
}

reviewButton.addEventListener("click", async () => {
  const { title, body } = trimmedFields(composeForm, ["title", "body"]);
  if (!body) {
    setMessage(composeMessage, "점검하려면 내용을 먼저 입력해 주세요.");
    composeForm.elements.body.focus();
    return;
  }

  reviewRequest?.abort();
  const request = new AbortController();
  reviewRequest = request;
  setMessage(composeMessage);
  reviewButton.disabled = true;
  review.hidden = false;
  reviewContent.hidden = true;
  reviewStatus.textContent = "에이전트가 비슷한 글을 찾고, 관련 글을 읽고, 태그를 확인하고 있어요. 20~40초쯤 걸려요.";

  try {
    const result = await requestJson("/api/agent/review", {
      body: { title, body, tags: currentTags() },
      signal: request.signal,
    });
    if (reviewRequest !== request) return;
    renderReview(result);
    reviewStatus.textContent = "제안을 참고해 제목과 태그를 고른 뒤 게시하세요.";
    reviewContent.hidden = false;
  } catch (error) {
    if (error.name === "AbortError" || reviewRequest !== request) return;
    reviewStatus.textContent = `점검하지 못했어요. ${error.message}`;
  } finally {
    if (reviewRequest === request) {
      reviewRequest = null;
      reviewButton.disabled = false;
    }
  }
});
composeDialog.addEventListener("close", () => reviewRequest?.abort());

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
