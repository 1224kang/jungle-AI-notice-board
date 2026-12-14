// AI 도우미 화면 (Day 5: 통합 도우미)
// 흐름: 요청 submit → POST /api/agent/run {message}
//       → 서버 Agent가 요청 유형을 분류하고, 그 유형에 맞는 MCP tool을 골라 부른 뒤 답한다
//       → 답변 말풍선(유형 칩 포함) + 오른쪽 "참고한 게시글"과 "처리 과정"(부른 tool 순서) 갱신
//
// 서버 응답 모양 (agent.run_agent 참고)
//   { intent: "qa", intent_label: "질문 답변", intent_reason: "…", status: "ok",
//     answer: "…[#9]…", sources: [{id: 9, title: "…"}],
//     tools_used: ["search_posts", "get_post"],
//     steps: [{step: 1, tool: "search_posts", args: {…}, ok: true, blocked: false, summary: "관련 1건: #009", …}],
//     duration_ms: 4200 }
// Day 3의 /api/rag/ask(고정 RAG 흐름)는 그대로 남아 있다. 이 화면만 Agent로 바꿨다.
const form = document.getElementById("aform");
const input = document.getElementById("a-in");
const sendButton = document.getElementById("a-send");
const msgs = document.getElementById("msgs");
const refs = document.getElementById("refs");
const trace = document.getElementById("trace");

form.addEventListener("submit", (e) => {
  e.preventDefault();
  ask(input.value);
});

// 예시 칩: 누르면 그 문장으로 바로 요청
document.getElementById("presets").addEventListener("click", (e) => {
  const chip = e.target.closest(".chip");
  if (chip) ask(chip.textContent);
});

async function ask(message) {
  message = message.trim();
  if (!message || sendButton.disabled) return; // 응답 기다리는 중엔 중복 전송 막기
  document.getElementById("a-empty")?.remove();
  input.value = "";
  sendButton.disabled = true;

  addBubble("me", "나", message);
  const typing = document.createElement("div");
  typing.className = "typing";
  typing.textContent = "요청 분류하고 게시판 tool 부르는 중…";
  msgs.append(typing);

  try {
    const res = await postJSON("/api/agent/run", { message });
    // 지원 안 하는 요청은 "근거 없음"과 같은 흐린 말풍선으로
    addAnswer(res.answer, res.intent_label, res.intent === "unsupported");
    renderRefs(res);
    renderTrace(res);
  } catch (err) {
    // 429(한도 초과), 503(키 없음·Gemini 오류), 400(입력 오류) 모두 서버가 보낸 error 문구를 그대로 보여준다.
    addBubble("ai nosig", "오류", err.message);
  } finally {
    typing.remove();
    sendButton.disabled = false;
    input.focus();
  }
}

// 말풍선 하나. 사용자 입력·모델 출력은 전부 textContent로 넣는다(XSS 방지).
function addBubble(kind, who, text) {
  const box = document.createElement("div");
  box.className = "msg " + kind;
  const label = document.createElement("div");
  label.className = "who";
  label.textContent = who;
  const p = document.createElement("p");
  p.textContent = text;
  box.append(label, p);
  msgs.append(box);
  return box;
}

// 답변 속 "[#9]" 같은 출처 표시를 그 글로 가는 링크 배지로 바꾼다.
// innerHTML에 모델 출력을 넣으면 위험하니, 문자열을 [#숫자] 기준으로 쪼개서 텍스트 노드와 <a>를 번갈아 붙인다.
//   "버퍼 때문이야 [#9] 그래서" → split → ["버퍼 때문이야 ", "9", " 그래서"]
//   (정규식에 괄호 그룹이 있으면 split 결과에 그 그룹(숫자)도 끼어 들어온다: 홀수 칸 = 글 번호)
function addAnswer(answer, intentLabel, dim) {
  const box = addBubble(dim ? "ai nosig" : "ai", "AI 도우미", "");
  const chip = document.createElement("span");
  chip.className = "intent";
  chip.textContent = intentLabel;
  box.querySelector(".who").append(chip);
  const p = box.querySelector("p");
  answer.split(/\[#0*(\d+)\]/).forEach((part, i) => {
    if (i % 2 === 0) {
      p.append(part);
    } else {
      const a = document.createElement("a");
      a.className = "cite";
      a.href = `/posts/${part}`;
      a.textContent = "#" + part.padStart(3, "0");
      p.append(a);
    }
  });
}

function note(text) {
  const p = document.createElement("p");
  p.className = "meta";
  p.style.margin = "10px 0 0";
  p.textContent = text;
  return p;
}

// 출처: 서버가 "답에 [#번호]로 나왔고, tool로 실제 본 글"만 골라 준다(agent.cited_sources).
function renderRefs(res) {
  refs.replaceChildren();
  if (!res.sources.length) {
    refs.append(note(res.intent === "unsupported" ? "게시판을 찾아보지 않은 요청이야." : "근거로 쓴 글이 없어."));
    return;
  }
  const ol = document.createElement("ol");
  ol.className = "refs";
  for (const s of res.sources) {
    const li = document.createElement("li");
    const a = document.createElement("a");
    a.href = `/posts/${s.id}`;
    const no = document.createElement("span");
    no.className = "no";
    no.textContent = "#" + String(s.id).padStart(3, "0");
    a.append(no, " ", s.title);
    li.append(a);
    ol.append(li);
  }
  refs.append(ol);
}

// 처리 과정: 요청 유형(+분류 이유) → tool 호출 순서. 막힌 호출(같은 호출 반복 등)도 보여 준다.
function renderTrace(res) {
  trace.replaceChildren();
  const ol = document.createElement("ol");
  ol.className = "steps";
  ol.append(stepItem("ok", `유형: ${res.intent_label}`, "OK", res.intent_reason));
  for (const s of res.steps) {
    const args = Object.entries(s.args || {})
      .map(([k, v]) => `${k}=${typeof v === "string" ? JSON.stringify(v.length > 30 ? v.slice(0, 30) + "…" : v) : v}`)
      .join(", ");
    const [cls, label] = s.blocked ? ["skip", "SKIP"] : s.ok ? ["ok", "OK"] : ["fail", "FAIL"];
    ol.append(stepItem(cls, `${s.tool}(${args})`, label, s.summary));
  }
  trace.append(ol);
  const done = [`사용한 tool: ${res.tools_used.length ? res.tools_used.join(", ") : "없음"}`,
    `${(res.duration_ms / 1000).toFixed(1)}초`];
  if (res.status === "max_steps") done.push("반복 한도 도달");
  trace.append(note(done.join(" · ")));
}

function stepItem(cls, title, label, why) {
  const li = document.createElement("li");
  li.className = cls;
  const left = document.createElement("span");
  left.className = "t";
  left.textContent = title;
  if (why) {
    const w = document.createElement("span");
    w.className = "why";
    w.textContent = why;
    left.append(w);
  }
  const right = document.createElement("span");
  right.className = "s";
  right.textContent = label;
  li.append(left, right);
  return li;
}
