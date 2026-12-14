// 글쓰기 화면: 새 글 등록
// 흐름: 폼 submit → POST /api/posts → 성공하면 새 글 상세(/posts/<id>)로 이동
const form = document.getElementById("wform");
const msg = document.getElementById("w-msg");

form.addEventListener("submit", async (e) => {
  e.preventDefault();
  const button = document.getElementById("w-submit");
  msg.textContent = "";
  button.disabled = true;
  try {
    // form.title은 폼 자체의 title 속성과 이름이 겹쳐서 form.elements로 꺼낸다
    const post = await postJSON("/api/posts", {
      author: form.elements.author.value,
      title: form.elements.title.value,
      body: form.elements.body.value,
      tags: form.elements.tags.value, // "a, b" 문자열 그대로 보내면 서버가 쪼개고 정리한다
    });
    location.href = `/posts/${post.id}`;
  } catch (err) {
    msg.textContent = err.message;
    button.disabled = false;
  }
});

// ---------- Day 4: 비슷한 글 ----------
// 흐름: 제목(또는 본문) 칸을 떠남(blur) → 내용이 지난번 검색과 다르면 POST /api/posts/similar
//       → 서버가 제목+본문을 임베딩 1회로 기존 글과 비교 → 문턱(0.65) 넘은 글만 → 제목 칸 아래 목록
// 언제 부르나: 타이핑마다 부르면 Gemini 요청이 너무 많아져서, 칸을 떠날 때만 + 같은 내용이면 다시 안 부른다.
// 링크는 새 탭으로 연다. 같은 탭으로 가면 쓰던 글이 날아가니까.
// "중복인지" 판단은 여기서 하지 않는다(점수만 보여 줌). 판단은 Day 5 "AI로 점검"(Agent)이 한다.
const similarBox = document.getElementById("w-similar");
const MIN_TITLE_CHARS = 4; // 너무 짧은 제목은 의미가 거의 없어 엉뚱한 글만 걸린다
let lastSimilarQuery = "";
let similarSeq = 0; // 응답이 늦게 도착해 최신 결과를 덮어쓰는 걸 막는 번호표

function escapeHTML(s) {
  return s.replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]);
}

function badgeHTML(p) {
  // templates/_badge.html과 같은 규칙: 공지 > 답변완료(댓글 있음) > 답변대기
  if (p.tags.includes("공지")) return '<span class="badge notice">공지</span>';
  return p.comment_count ? '<span class="badge done">답변완료</span>' : '<span class="badge wait">답변대기</span>';
}

function renderSimilar(state, data) {
  similarBox.hidden = false;
  similarBox.classList.toggle("loading", state === "loading");
  if (state === "loading") {
    similarBox.innerHTML = '<div class="hd">비슷한 글 찾는 중…</div>';
  } else if (state === "error") {
    similarBox.innerHTML = `<div class="hd">비슷한 글</div><p class="err">${escapeHTML(data)}</p>`;
  } else if (data.results.length === 0) {
    similarBox.innerHTML = '<div class="hd">비슷한 글</div><p class="none">비슷한 글이 없어.</p>';
  } else {
    const items = data.results
      .map((p) => `<li>${badgeHTML(p)}<a href="/posts/${p.id}" target="_blank" rel="noopener">${escapeHTML(p.title)}</a><span class="sc">${p.score.toFixed(2)}</span></li>`)
      .join("");
    similarBox.innerHTML = `<div class="hd"><span>비슷한 글 ${data.results.length}개</span><span>유사도</span></div><ul>${items}</ul>`;
  }
}

async function findSimilar() {
  const title = form.elements.title.value.trim();
  const body = form.elements.body.value.trim();
  if (title.length < MIN_TITLE_CHARS) return;
  const query = `${title}\n${body}`;
  if (query === lastSimilarQuery) return; // 같은 내용이면 다시 안 부른다(요청 절약)
  lastSimilarQuery = query;

  const seq = ++similarSeq;
  renderSimilar("loading");
  try {
    const data = await postJSON("/api/posts/similar", { title, body });
    if (seq === similarSeq) renderSimilar("ok", data);
  } catch (err) {
    if (seq === similarSeq) {
      renderSimilar("error", err.message);
      lastSimilarQuery = ""; // 실패했으면 다음에 다시 시도할 수 있게
    }
  }
}

form.elements.title.addEventListener("blur", findSimilar);
form.elements.body.addEventListener("blur", findSimilar);

// ---------- Day 5: AI로 점검 (Agent) ----------
// 흐름: 버튼 → POST /api/agent/run {mode: "check", title, body, tags}
//       → 서버 Agent가 search_posts → get_post → suggest_tags를 MCP로 부르며 판단 (요청 하나 안에서 전부 끝남)
//       → 응답의 steps로 콘솔 로그를, result로 판정 도장·제안 제목·추천 태그·참고글·사용 tool을 그린다.
// 단계가 실시간으로 찍히지 않는 이유: 응답이 한 번에 온다(스트리밍 아님). 그래서 기다리는 동안엔 "진행 중" 한 줄만 보이고,
// 응답이 오면 실제 호출 순서대로 한꺼번에 그린다. 지어낸 진행 표시는 쓰지 않는다.
const checkButton = document.getElementById("w-check");
const consoleState = document.getElementById("c-state");
const consoleLog = document.getElementById("c-log");
const consoleResult = document.getElementById("c-result");
let lastCheck = null; // 마지막 점검 결과(적용 버튼이 쓴다)

const STAMPS = {
  duplicate: { cls: "", text: "DUPLICATE ALERT" },
  similar: { cls: "similar", text: "SIMILAR FOUND" },
  new: { cls: "clear", text: "CLEAR TO POST" },
};

const pad3 = (n) => "#" + String(n).padStart(3, "0");

// 모델이 쓴 문장 속 [#6]을 글 링크 배지로. 먼저 escapeHTML로 전부 글자로 만든 뒤 [#숫자]만 <a>로 바꾸므로
// 모델 출력에 태그가 섞여 있어도 HTML로 해석되지 않는다.
function citeHTML(text) {
  return escapeHTML(text || "").replace(
    /\[#0*(\d+)\]/g,
    (_, id) => `<a class="cite" href="/posts/${id}" target="_blank" rel="noopener">${pad3(id)}</a>`
  );
}

// 인자를 콘솔용 짧은 문자열로: {query: "fork", k: 4} → query="fork", k=4
function argsText(args) {
  return Object.entries(args || {})
    .map(([k, v]) => {
      let text = typeof v === "string" ? `"${v.length > 40 ? v.slice(0, 40) + "…" : v}"` : String(v);
      return `${k}=${text}`;
    })
    .join(", ");
}

// 단계 상태: 실행 성공 ok / 실행했는데 실패 fail / 안전장치가 막음 skip
function stepState(s) {
  if (s.blocked) return { cls: "skip", label: "SKIP" };
  return s.ok ? { cls: "ok", label: "OK" } : { cls: "fail", label: "FAIL" };
}

function renderSteps(res) {
  const rows = [
    `<li class="ok"><span class="n">01</span><span><span class="k"><i>[INTENT]</i></span>` +
      `<span class="d">요청 유형: ${escapeHTML(res.intent_label)} (${escapeHTML(res.intent)})</span></span><span class="s">OK</span></li>`,
  ];
  res.steps.forEach((s, i) => {
    const st = stepState(s);
    rows.push(
      `<li class="${st.cls}"><span class="n">${String(i + 2).padStart(2, "0")}</span>` +
        `<span><span class="k"><i>[MCP: ${escapeHTML(s.tool)}]</i> <span class="a">${escapeHTML(argsText(s.args))}</span></span>` +
        `<span class="d">${escapeHTML(s.summary || "")}</span></span><span class="s">${st.label}</span></li>`
    );
  });
  consoleLog.innerHTML = `<ol class="log">${rows.join("")}</ol>`;
}

function renderCheckResult(res) {
  const r = res.result;
  const stamp = STAMPS[r.verdict];
  const dupLinks = r.duplicate_of
    .map((p) => `<a class="cite" href="/posts/${p.id}" target="_blank" rel="noopener">${pad3(p.id)}</a>`)
    .join(" ");
  const refs = r.references.length
    ? r.references
        .map((p) => `<a class="ref" href="/posts/${p.id}" target="_blank" rel="noopener"><span class="no">${pad3(p.id)}</span> ${escapeHTML(p.title)}<span class="meta">${escapeHTML(p.why.replace(/\s*\[#\d+\]/g, ""))}</span></a>`)
        .join("")
    : '<p class="none-t">참고할 글이 없어.</p>';
  const tags = r.suggested_tags.length
    ? `<div class="tagsug">${r.suggested_tags.map((t) => `<button type="button" data-tag="${escapeHTML(t)}">#${escapeHTML(t)}</button>`).join("")}</div>`
    : '<p class="none-t">비슷한 글이 없어 추천할 태그가 없어.</p>';
  // 사용한 tool: 이름별 실행 횟수 + 실패 횟수(막힌 호출은 실행 안 했으니 빼고 따로 센다)
  const counts = {};
  for (const s of res.steps) {
    counts[s.tool] ??= { run: 0, fail: 0, skip: 0 };
    if (s.blocked) counts[s.tool].skip++;
    else {
      counts[s.tool].run++;
      if (!s.ok) counts[s.tool].fail++;
    }
  }
  const used = Object.entries(counts)
    .map(([name, c]) =>
      (c.run ? `<span>${escapeHTML(name)} ×${c.run}</span>` : "") +
      (c.fail ? `<span class="f">실패 ${c.fail}</span>` : "") +
      (c.skip ? `<span class="f">막힘 ${c.skip}</span>` : ""))
    .join("");

  consoleResult.innerHTML = `<div class="receipt">
    <div class="verdict"><span class="stamp ${stamp.cls}">${stamp.text}</span>
      <p>${citeHTML(r.verdict_reason)} ${dupLinks}</p></div>
    ${r.advice ? `<div class="advice"><p>${citeHTML(r.advice)}</p></div>` : ""}
    ${r.improved_title ? `<div><p class="sec-t">개선 제목</p><div class="sug"><span>${escapeHTML(r.improved_title)}</span><button type="button" class="apply" id="apply-title">적용</button></div></div>` : ""}
    <div><p class="sec-t">추천 태그</p>${tags}</div>
    <div><p class="sec-t">참고 게시글</p>${refs}</div>
    <div><p class="sec-t">사용한 tool</p><div class="used">${used || "<span>없음</span>"}</div></div>
  </div>`;
  syncTagButtons();
}

// 태그 칸에 이미 들어 있는 추천 태그는 켜진(on) 모양으로
function syncTagButtons() {
  const current = form.elements.tags.value.split(",").map((t) => t.trim().replace(/^#/, "").toLowerCase());
  consoleResult.querySelectorAll("[data-tag]").forEach((b) => b.classList.toggle("on", current.includes(b.dataset.tag)));
}

checkButton.addEventListener("click", async () => {
  const title = form.elements.title.value.trim();
  const body = form.elements.body.value.trim();
  if (!title || !body) {
    msg.textContent = "점검하려면 제목과 본문을 먼저 써 줘.";
    return;
  }
  msg.textContent = "";
  checkButton.disabled = true;
  checkButton.textContent = "점검 중…";
  consoleState.textContent = "실행 중";
  consoleResult.innerHTML = "";
  consoleLog.innerHTML =
    '<ol class="log"><li class="run"><span class="n">01</span><span><span class="k"><i>[AGENT]</i></span>' +
    '<span class="d">비슷한 글 찾고 비교하는 중…</span></span><span class="s">RUN</span></li></ol>';
  try {
    const res = await postJSON("/api/agent/run", { mode: "check", title, body, tags: form.elements.tags.value });
    lastCheck = res.result;
    renderSteps(res);
    renderCheckResult(res);
    const note = res.status === "max_steps" ? " · 반복 한도 도달" : "";
    consoleState.textContent = `완료 · tool ${res.steps.length}회 · ${(res.duration_ms / 1000).toFixed(1)}초${note}`;
  } catch (err) {
    consoleState.textContent = "실패";
    consoleLog.innerHTML = `<p class="c-err">${escapeHTML(err.message)}</p>`;
  } finally {
    checkButton.disabled = false;
    checkButton.textContent = "다시 점검";
  }
});

// 결과 안의 버튼(제목 적용, 태그 토글). 결과는 매번 새로 그려지니 부모에 한 번만 이벤트를 단다(이벤트 위임).
consoleResult.addEventListener("click", (e) => {
  if (e.target.closest("#apply-title") && lastCheck) {
    form.elements.title.value = lastCheck.improved_title;
    const b = e.target.closest("#apply-title");
    b.classList.add("done");
    b.textContent = "적용됨";
    return;
  }
  const tagButton = e.target.closest("[data-tag]");
  if (tagButton) {
    const tag = tagButton.dataset.tag;
    let list = form.elements.tags.value.split(",").map((t) => t.trim()).filter(Boolean);
    // 이미 있으면 빼고, 없으면 넣는다. 게시판 규칙상 3개까지.
    list = list.includes(tag) ? list.filter((t) => t !== tag) : list.concat(tag).slice(0, 3);
    form.elements.tags.value = list.join(", ");
    syncTagButtons();
  }
});
form.elements.tags.addEventListener("input", syncTagButtons);
