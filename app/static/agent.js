"use strict";

const form = document.querySelector("#agent-form");
const messageField = document.querySelector("#agent-message");
const submitButton = form.querySelector('button[type="submit"]');
const answer = document.querySelector("#agent-answer");
const errorMessage = document.querySelector("#agent-error");
const typeLine = document.querySelector("#agent-type");
const noSteps = document.querySelector("#agent-no-steps");
const stepList = document.querySelector("#agent-steps");

const TYPE_LABELS = {
  board_qa: "게시판 질문 답변",
  duplicate_check: "중복 글 확인",
  writing_help: "글쓰기 보조",
  comment_summary: "댓글 요약",
  moderation: "운영자 보조 (댓글 점검)",
  unsupported: "지원하지 않는 요청",
};
const STATUS_LABELS = { ok: "성공", error: "실패", skipped: "건너뜀" };

for (const example of document.querySelectorAll(".agent-example")) {
  example.addEventListener("click", () => {
    messageField.value = example.textContent;
    messageField.focus();
  });
}

function showSteps(result) {
  typeLine.textContent = `요청 유형: ${TYPE_LABELS[result.request_type] ?? result.request_type}`;
  typeLine.hidden = false;

  noSteps.textContent = "도구를 사용하지 않았어요.";
  noSteps.hidden = result.steps.length > 0;
  for (const step of result.steps) {
    const item = document.createElement("li");
    item.className = `agent-step agent-step-${step.status}`;

    const title = document.createElement("strong");
    title.textContent = `${step.step}바퀴 · ${step.tool}`;
    const status = document.createElement("span");
    status.className = "agent-step-status";
    status.textContent = STATUS_LABELS[step.status] ?? step.status;
    const args = document.createElement("code");
    args.textContent = JSON.stringify(step.args);

    item.append(title, " ", status, document.createElement("br"), args);
    if (step.error) {
      const reason = document.createElement("p");
      reason.textContent = step.error;
      item.append(reason);
    }
    stepList.append(item);
  }
}

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  if (submitButton.disabled) return;

  const message = messageField.value.trim();
  if (!message) {
    errorMessage.textContent = "요청을 입력해 주세요.";
    errorMessage.hidden = false;
    messageField.focus();
    return;
  }

  submitButton.disabled = true;
  errorMessage.hidden = true;
  typeLine.hidden = true;
  stepList.replaceChildren();
  noSteps.hidden = true;
  answer.textContent = "요청을 분류하고 필요한 도구를 실행하고 있어요. 몇 초에서 30초쯤 걸려요.";

  try {
    const response = await fetch("/api/agent/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ message }),
    });
    const result = await response.json();
    if (!response.ok) {
      const detail = typeof result.detail === "string" ? result.detail : "요청을 처리하지 못했어요.";
      errorMessage.textContent = detail;
      errorMessage.hidden = false;
      answer.textContent = "답변을 가져오지 못했어요. 다시 시도해 주세요.";
      return;
    }

    answer.textContent = result.answer;
    showSteps(result);
  } catch {
    answer.textContent = "답변을 가져오지 못했어요. 잠시 후 다시 시도해 주세요.";
  } finally {
    submitButton.disabled = false;
  }
});
