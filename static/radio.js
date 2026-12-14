// 게시판 라디오 (사이드바)
// 데이터: 서버가 페이지와 같이 보낸 #radio-data (radio.py channels: [{freq, name, empty, items: [{id, text, sub}]}])
// 동작
//   - 프리셋 1·2·3 또는 노브: 채널 전환 → 첫 항목부터, 아래 티커(흐르는 띠)도 그 채널 목록으로
//   - 재생 중이면 4초마다 다음 항목. 마우스를 올리고 있으면 멈춘다(읽는 중에 바뀌지 않게)
//   - ◀ ▶: 직접 넘김, 정지/재생: 자동 넘김 끄고 켜기
//   - 항목(또는 티커 글)을 누르면 그 글로 이동
// 사용자 글·댓글이 들어가므로 전부 textContent로 넣는다(XSS 방지).
(() => {
  const radio = document.getElementById("radio");
  const dataEl = document.getElementById("radio-data");
  if (!radio || !dataEl) return;
  const channels = JSON.parse(dataEl.textContent);
  const INTERVAL_MS = 4000;
  let ch = 0; // 지금 채널 번호
  let i = 0;  // 그 채널에서 지금 항목 번호

  const $ = (sel) => radio.querySelector(sel);
  const pad3 = (n) => "#" + String(n).padStart(3, "0");

  function paint(tune) {
    const c = channels[ch];
    const items = c.items;
    if (i >= items.length) i = 0; // 끝까지 갔으면 처음으로(순환)
    $("[data-f]").textContent = c.freq;
    $("[data-n]").textContent = c.name;
    radio.querySelectorAll("[data-preset]").forEach((b) => b.setAttribute("aria-pressed", String(+b.dataset.preset === ch)));
    // 노브 눈금: 채널 0/1/2 → -60/0/60도
    $("[data-knob]").style.transform = `rotate(${ch * 60 - 60}deg)`;
    $("[data-count]").textContent = items.length ? `${i + 1} / ${items.length}` : "0 / 0";

    const now = $("[data-now]");
    now.replaceChildren();
    if (items.length) {
      const it = items[i];
      now.href = `/posts/${it.id}`;
      const sub = document.createElement("small");
      sub.textContent = it.sub;
      now.append(it.text, sub);
    } else {
      now.href = "/write";
      now.textContent = c.empty;
    }

    if (tune) {
      // 티커: 목록을 두 번 이어 붙이고 CSS가 -50%까지 흘린다 → 끝과 처음이 이어져 끊김 없이 돈다
      const track = $("[data-track]");
      track.replaceChildren();
      for (const it of items.concat(items)) {
        const a = document.createElement("a");
        a.href = `/posts/${it.id}`;
        a.tabIndex = -1; // 키보드 이동은 위 항목 링크로 충분해서 띠는 건너뛴다
        a.textContent = `${pad3(it.id)} ${it.text}`;
        track.append(a);
      }
      // 채널 바꿀 때 LCD 깜빡임. 클래스를 뗐다 붙여야 애니메이션이 다시 돈다(offsetWidth로 리플로 강제)
      const lcd = $(".lcd");
      lcd.classList.remove("tune");
      void lcd.offsetWidth;
      lcd.classList.add("tune");
    }
  }

  radio.addEventListener("click", (e) => {
    const preset = e.target.closest("[data-preset]");
    const knob = e.target.closest("[data-knob]");
    const act = e.target.closest("[data-act]");
    if (preset || knob) {
      ch = preset ? +preset.dataset.preset : (ch + 1) % channels.length;
      i = 0;
      paint(true);
    }
    if (act) {
      const n = channels[ch].items.length || 1;
      if (act.dataset.act === "next") i = (i + 1) % n;
      if (act.dataset.act === "prev") i = (i - 1 + n) % n; // + n: 0에서 뒤로 가면 -1이 아니라 마지막으로
      if (act.dataset.act === "play") {
        const on = radio.classList.toggle("on");
        act.textContent = on ? "❚❚ 정지" : "▶ 재생";
      }
      paint(false);
    }
  });

  setInterval(() => {
    if (!radio.classList.contains("on") || radio.matches(":hover")) return;
    if (channels[ch].items.length < 2) return;
    i += 1;
    paint(false);
  }, INTERVAL_MS);

  paint(true);
})();
