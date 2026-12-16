// 상세 화면: 답변(댓글) 등록
// 흐름: 폼 submit → POST /api/posts/<id>/comments → 받은 댓글을 목록 끝에 붙이고 개수·배지 갱신
const form = document.getElementById("cform");
const msg = document.getElementById("c-msg");
const list = document.getElementById("c-list");

form.addEventListener("submit", async (e) => {
  e.preventDefault(); // 기본 동작(페이지 이동) 막고 fetch로 보낸다
  const button = form.querySelector("button[type=submit]");
  msg.textContent = "";
  button.disabled = true;
  try {
    const comment = await postJSON(`/api/posts/${form.dataset.postId}/comments`, {
      author: form.elements.author.value,
      body: form.elements.body.value,
    });
    appendComment(comment);
    form.elements.body.value = ""; // 닉네임은 남겨 두면 연속으로 쓰기 편하다
  } catch (err) {
    msg.textContent = err.message;
  } finally {
    button.disabled = false;
  }
});

function appendComment(c) {
  document.getElementById("c-empty")?.remove();

  // 사용자 입력은 innerHTML이 아니라 textContent로 넣어야 <script> 같은 문자열이 실행되지 않는다(XSS 방지)
  const card = document.createElement("div");
  card.className = "card cmt";
  const who = document.createElement("b");
  who.textContent = c.author;
  const when = document.createElement("span");
  when.className = "meta";
  when.textContent = formatDate(c.created_at);
  const text = document.createElement("p");
  text.textContent = c.body;
  card.append(who, " ", when, text);
  list.append(card);

  const count = document.getElementById("c-count");
  count.textContent = Number(count.textContent) + 1;
  const badge = document.querySelector("#p-badge .badge.wait");
  if (badge) {
    badge.className = "badge done";
    badge.textContent = "답변완료";
  }
}

// '2026-12-10 14:30:00' → '2026.12.10 14:30' (서버의 date 필터와 같은 모양)
function formatDate(s) {
  return s.slice(0, 16).replaceAll("-", ".");
}

// ---------- AI 요약 ----------
// 흐름: 버튼 → POST /api/posts/<id>/summary → "질문: …\n답변: …\n남은 문제: …" 세 줄을 쪽지(slip) 모양으로 보여 준다.
// 서버가 글 지문(제목·본문·태그·댓글)으로 캐시하므로, 글이 그대로면 Gemini를 다시 부르지 않고 저장된 요약이 온다.
// 답변을 새로 달면 지문이 바뀌어 다음 요약은 새로 만든다.
const sumButton = document.getElementById("sum-btn");
const sumOut = document.getElementById("sum-out");

sumButton.addEventListener("click", async () => {
  sumButton.disabled = true;
  sumButton.textContent = "요약 중…";
  sumOut.innerHTML = "";
  const loading = document.createElement("div");
  loading.className = "slip loading";
  loading.textContent = `// summarize_thread(post_id=${form.dataset.postId}) 요약 중…`;
  sumOut.append(loading);
  try {
    const res = await postJSON(`/api/posts/${form.dataset.postId}/summary`, {});
    renderSummary(res);
    sumButton.textContent = "다시 요약";
  } catch (err) {
    loading.classList.remove("loading");
    loading.textContent = err.message;
    sumButton.textContent = "AI 요약";
  } finally {
    sumButton.disabled = false;
  }
});

// 모델 출력이라 textContent로만 넣는다(XSS 방지). 줄마다 li 하나.
function renderSummary(res) {
  const slip = document.createElement("div");
  slip.className = "slip";
  const hd = document.createElement("div");
  hd.className = "hd";
  const left = document.createElement("span");
  left.textContent = "// AI 요약";
  const right = document.createElement("span");
  right.textContent = `답변 ${res.comment_count}개 기준${res.cached ? " · 저장된 요약" : ""}`;
  hd.append(left, right);
  const ul = document.createElement("ul");
  for (const line of res.summary.split("\n")) {
    if (!line.trim()) continue;
    const li = document.createElement("li");
    li.textContent = line.trim();
    ul.append(li);
  }
  slip.append(hd, ul);
  sumOut.replaceChildren(slip);
}
