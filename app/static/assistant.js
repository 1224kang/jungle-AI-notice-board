"use strict";

const form = document.querySelector("#assistant-form");
const questionField = document.querySelector("#assistant-question");
const submitButton = form.querySelector('button[type="submit"]');
const answer = document.querySelector("#assistant-answer");
const errorMessage = document.querySelector("#assistant-error");
const noSources = document.querySelector("#assistant-no-sources");
const sourceList = document.querySelector("#assistant-sources");

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  if (submitButton.disabled) return;

  const question = questionField.value.trim();
  if (!question) {
    errorMessage.textContent = "질문을 입력해 주세요.";
    errorMessage.hidden = false;
    questionField.focus();
    return;
  }

  submitButton.disabled = true;
  errorMessage.hidden = true;
  sourceList.replaceChildren();
  noSources.hidden = true;
  answer.textContent = "관련 게시글을 찾아 답변을 작성하고 있어요.";

  try {
    const response = await fetch("/api/rag/ask", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question }),
    });
    const result = await response.json();
    if (!response.ok) {
      const detail = typeof result.detail === "string" ? result.detail : "질문을 처리하지 못했어요.";
      errorMessage.textContent = detail;
      errorMessage.hidden = false;
      answer.textContent = "답변을 가져오지 못했어요. 다시 시도해 주세요.";
      return;
    }

    answer.textContent = result.answer;
    noSources.textContent = "참고한 게시글이 없어요.";
    noSources.hidden = result.sources.length > 0;
    for (const source of result.sources) {
      const item = document.createElement("li");
      const link = document.createElement("a");
      link.href = `/?post=${encodeURIComponent(source.id)}`;
      link.textContent = `#${source.id} ${source.title}`;
      item.append(link);
      sourceList.append(item);
    }
  } catch {
    answer.textContent = "답변을 가져오지 못했어요. 잠시 후 다시 시도해 주세요.";
  } finally {
    submitButton.disabled = false;
  }
});
