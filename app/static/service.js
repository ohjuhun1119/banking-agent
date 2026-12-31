(function () {
  "use strict";

  function $(id) { return document.getElementById(id); }
  function el(tag, cls, text) {
    var node = document.createElement(tag);
    if (cls) node.className = cls;
    if (text !== undefined) node.textContent = text;
    return node;
  }
  function won(n) { return Number(n).toLocaleString("ko-KR"); }

  var memorySid = null;
  function sessionId() {
    try {
      var v = sessionStorage.getItem("sid");
      if (!v) { v = crypto.randomUUID(); sessionStorage.setItem("sid", v); }
      return v;
    } catch (e) {
      if (!memorySid) memorySid = "s" + Date.now().toString(36) + Math.random().toString(36).slice(2, 10);
      return memorySid;
    }
  }
  function newSession() {
    try { sessionStorage.removeItem("sid"); } catch (e) { /* 저장소를 못 쓰면 메모리 값만 바꾼다 */ }
    memorySid = null;
  }

  function call(path, options) {
    var init = Object.assign({ credentials: "same-origin", headers: { "Content-Type": "application/json" } }, options || {});
    return fetch(path, init).then(function (res) {
      if (res.status === 401) { window.location.href = "/login"; return null; }
      return res.json().then(function (data) { return { status: res.status, data: data }; }, function () { return { status: res.status, data: null }; });
    });
  }

  // 답을 만드는 동안 서버가 보내는 진행 상태(status)와 쓰는 중인 글(delta)은 onEvent로 넘기고, 마지막 result를 call과 같은 모양으로 돌려준다
  function ask(body, onEvent) {
    return fetch("/chat/stream", { method: "POST", credentials: "same-origin", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) }).then(function (res) {
      if (res.status === 401) { window.location.href = "/login"; return null; }
      if (!res.ok) return { status: res.status, data: null };
      var reader = res.body.getReader();
      var decoder = new TextDecoder();
      var buffer = "";
      function read() {
        return reader.read().then(function (part) {
          if (part.done) return null;
          buffer += decoder.decode(part.value, { stream: true });
          var blocks = buffer.split("\n\n");
          buffer = blocks.pop();
          for (var i = 0; i < blocks.length; i++) {
            var m = /^event: (\w+)\ndata: (.*)$/.exec(blocks[i]);
            if (!m) continue;
            var data = JSON.parse(m[2]);
            if (m[1] === "result") return { status: data.status, data: data.body };
            onEvent(m[1], data);
          }
          return read();
        });
      }
      return read();
    });
  }

  function rich(parent, text) {
    String(text || "").split(/\n+/).forEach(function (raw) {
      var line = raw.trim();
      if (!line) return;
      var isItem = /^([-*•]|\d+\.)\s+/.test(line);
      var p = el("p", isItem ? "item" : "");
      line = line.replace(/^#{1,6}\s*/, "").replace(/^([-*•])\s+/, "· ").replace(/`/g, "");
      line.split(/(\*\*[^*]+\*\*)/).forEach(function (part) {
        if (/^\*\*[^*]+\*\*$/.test(part)) p.appendChild(el("strong", "", part.slice(2, -2)));
        else if (part) p.appendChild(document.createTextNode(part));
      });
      parent.appendChild(p);
    });
  }

  function clauseLabel(c) {
    return [c.doc_title, c.article, c.page ? "쪽 " + c.page : ""].filter(Boolean).join(" · ");
  }

  // 근거 카드: 조항은 열 때 한 번만 본문을 불러와 보여 주고, 계산은 계산식을 바로 보여 준다
  function evidence(parent, cards) {
    var items = (cards || []).filter(function (c) { return c && (c.kind === "계산" || c.kind === "약관" || c.kind === "웹"); });
    if (!items.length) return;
    var clauses = items.filter(function (c) { return c.kind === "약관"; }).length;
    var box = el("details", "evidence");
    box.appendChild(el("summary", "", clauses ? "근거 약관 " + clauses + "건" : items.some(function (c) { return c.kind === "웹"; }) ? "찾아본 공식 자료" : "계산 근거"));
    items.forEach(function (c) {
      if (c.kind === "계산") {
        box.appendChild(el("p", "calc", c.summary || "계산 결과"));
        var steps = el("ul");
        (c.formula || []).concat((c.assumptions || []).map(function (a) { return "가정: " + a; }), (c.warnings || []).map(function (w) { return "주의: " + w; }))
          .forEach(function (line) { steps.appendChild(el("li", "", line)); });
        box.appendChild(steps);
      } else if (c.kind === "웹") {
        var page = el("p", "calc", c.label + ": ");
        if (/^https:\/\//.test(c.url || "")) {
          var link = el("a", "", c.title);
          link.href = c.url;
          link.target = "_blank";
          link.rel = "noopener noreferrer";
          page.appendChild(link);
        } else page.appendChild(document.createTextNode(c.title));
        page.appendChild(document.createTextNode(" (" + c.date + ")"));
        box.appendChild(page);
      } else if (c.chunk_id) {
        var clause = el("details", "clause");
        clause.appendChild(el("summary", "", clauseLabel(c)));
        var text = el("div", "clause-text");
        clause.appendChild(text);
        var loaded = false;
        clause.addEventListener("toggle", function () {
          if (!clause.open || loaded) return;
          loaded = true;
          text.textContent = "불러오는 중";
          call("/api/chunks/" + encodeURIComponent(c.chunk_id), { method: "GET" }).then(function (res) {
            text.textContent = "";
            if (res && res.status === 200 && res.data && res.data.text) rich(text, res.data.text);
            else { text.textContent = "내용을 불러오지 못했어요."; loaded = false; }
          }, function () { text.textContent = "내용을 불러오지 못했어요."; loaded = false; });
        });
        box.appendChild(clause);
      } else if (c.role) {
        box.appendChild(el("p", "calc", c.role));
      }
    });
    parent.appendChild(box);
  }

  var messages = $("messages");
  var question = $("question");
  var busy = false;

  function scrollDown() { window.scrollTo(0, document.body.scrollHeight); }
  var faq = $("faq");
  function clearEmpty() { faq.remove(); }
  function addUser(text) { clearEmpty(); var m = el("div", "msg-user", text); messages.appendChild(m); scrollDown(); return m; }
  function addBot(cls) { clearEmpty(); var m = el("div", "msg-bot" + (cls ? " " + cls : "")); messages.appendChild(m); scrollDown(); return m; }

  var HISTORY_KEY = "chat_history";
  function loadHistory() {
    try { var v = JSON.parse(localStorage.getItem(HISTORY_KEY) || "[]"); return Array.isArray(v) ? v : []; } catch (e) { return []; }
  }
  function saveHistory(list) {
    try { localStorage.setItem(HISTORY_KEY, JSON.stringify(list.slice(0, 20))); } catch (e) { /* 저장소를 못 쓰면 이번 기록만 건너뛴다 */ }
  }
  var serverHistory = false;        // 로그인(계정 모드)이면 이력은 서버가 사용자별로 보관한다 (/api/history)
  function remember(q, a) {
    if (serverHistory) return;
    var sid = sessionId();
    var list = loadHistory();
    var conv = list.filter(function (c) { return c.id === sid; })[0];
    if (!conv) { conv = { id: sid, at: Date.now(), items: [] }; list.unshift(conv); }
    conv.items = conv.items.concat([{ q: q, a: a }]).slice(-50);
    saveHistory(list);
  }
  function renderServerHistory() {
    var box = $("history-list");
    box.textContent = "";
    call("/api/history", { method: "GET" }).then(function (res) {
      var items = (res && res.data && res.data.items) || [];
      if (!items.length) { box.appendChild(el("p", "help", "지난 문의가 없어요.")); return; }
      items.forEach(function (it) {
        var d = el("details");
        var when = new Date(it.at).toLocaleString("ko-KR", { month: "numeric", day: "numeric", hour: "2-digit", minute: "2-digit" });
        var q = String(it.question);
        d.appendChild(el("summary", "", when + " · " + (q.length > 24 ? q.slice(0, 24) + "…" : q)));
        d.appendChild(el("p", "q", q));
        var a = el("div", "a");
        rich(a, it.answer);
        d.appendChild(a);
        box.appendChild(d);
      });
    });
  }
  function renderHistory() {
    if (serverHistory) { renderServerHistory(); return; }
    var box = $("history-list");
    box.textContent = "";
    var past = loadHistory().filter(function (c) { return c.items && c.items.length; });
    if (!past.length) { box.appendChild(el("p", "help", "지난 문의가 없어요.")); return; }
    past.forEach(function (c) {
      var d = el("details");
      var when = new Date(c.at).toLocaleString("ko-KR", { month: "numeric", day: "numeric", hour: "2-digit", minute: "2-digit" });
      var first = String(c.items[0].q);
      d.appendChild(el("summary", "", when + " · " + (first.length > 24 ? first.slice(0, 24) + "…" : first)));
      c.items.forEach(function (it) {
        d.appendChild(el("p", "q", String(it.q)));
        var a = el("div", "a");
        rich(a, it.a);
        d.appendChild(a);
      });
      box.appendChild(d);
    });
  }
  $("history-clear").addEventListener("click", function () {
    if (serverHistory) { call("/api/history", { method: "DELETE" }).then(renderHistory); return; }
    try { localStorage.removeItem(HISTORY_KEY); } catch (e) { /* 지울 게 없다 */ }
    renderHistory();
  });

  var REQUEST_KEY = "handoff_requests";
  function loadRequests() {
    try { var v = JSON.parse(localStorage.getItem(REQUEST_KEY) || "[]"); return Array.isArray(v) ? v : []; } catch (e) { return []; }
  }
  function renderHandoffLog() {
    var box = $("handoff-log");
    box.textContent = "";
    var list = loadRequests();
    if (!list.length) { box.appendChild(el("p", "help", "남긴 요청이 없어요.")); return; }
    list.forEach(function (r) {
      var when = new Date(r.at).toLocaleString("ko-KR", { month: "numeric", day: "numeric", hour: "2-digit", minute: "2-digit" });
      var row = el("div", "req");
      row.appendChild(el("p", "q", "접수번호 " + r.ticket + " · " + when));
      row.appendChild(el("p", "", String(r.note)));
      box.appendChild(row);
    });
  }
  $("handoff-clear").addEventListener("click", function () {
    try { localStorage.removeItem(REQUEST_KEY); } catch (e) { /* 지울 게 없다 */ }
    renderHandoffLog();
  });
  // 상담 문의에서 남긴 요청도, 상담원 연결 화면에서 남긴 요청도 답변에 접수번호가 있으면 같은 내역에 쌓는다
  function rememberRequest(answer, note) {
    var m = /접수번호는\s*(\d{8}-\d+)/.exec(String(answer || ""));
    if (!m) return;
    var list = loadRequests().filter(function (r) { return r.ticket !== m[1]; });
    list.unshift({ ticket: m[1], at: Date.now(), note: String(note).slice(0, 150) });
    try { localStorage.setItem(REQUEST_KEY, JSON.stringify(list.slice(0, 50))); } catch (e) { /* 저장소를 못 쓰면 이번 기록만 건너뛴다 */ }
    renderHandoffLog();
  }

  // 추천 질문: 입력창 안, 글 쓰는 줄 아래에 뜬다. 글을 쓰면 숨기고 모두 지우면 다시 보인다
  var suggestBox = $("suggest-box");
  var suggestList = $("suggestions");
  var suggested = [];
  var picked = -1;
  var asking = 0;                                      // 늦게 온 추천이 다음 질문 뒤에 뜨지 않게 한다
  function pick(index) {
    picked = index;
    Array.prototype.forEach.call(suggestList.children, function (row, i) { row.setAttribute("aria-selected", i === index ? "true" : "false"); });
    if (index < 0) question.removeAttribute("aria-activedescendant");
    else { question.setAttribute("aria-activedescendant", "suggestion-" + index); suggestList.children[index].scrollIntoView({ block: "nearest" }); }
  }
  function showSuggestions() {
    var on = suggested.length > 0 && !busy && question.value === "";
    suggestBox.hidden = !on;
    question.setAttribute("aria-expanded", on ? "true" : "false");
    pick(-1);
  }
  function setSuggestions(items) {
    suggested = items;
    suggestList.textContent = "";
    items.forEach(function (text, i) {
      var row = el("li", "", text);
      row.id = "suggestion-" + i;
      row.setAttribute("role", "option");
      row.addEventListener("click", function () { send(text); });
      suggestList.appendChild(row);
    });
    showSuggestions();
  }
  function clearSuggestions() { asking++; setSuggestions([]); }
  function loadSuggestions() {
    var mine = ++asking;
    call("/chat/" + encodeURIComponent(sessionId()) + "/suggestions", { method: "POST" }).then(function (res) {
      if (mine !== asking || !res || res.status !== 200 || !res.data || !Array.isArray(res.data.items)) return;
      var atEnd = window.innerHeight + window.scrollY >= document.body.scrollHeight - 40;
      setSuggestions(res.data.items);
      if (atEnd) scrollDown();
    }, function () { /* 추천은 없어도 된다 */ });
  }
  function send(text) {
    if (busy) return;
    question.value = text;
    var form = $("chat-form");
    if (form.requestSubmit) form.requestSubmit();
    else form.dispatchEvent(new Event("submit", { cancelable: true }));
  }
  question.addEventListener("input", showSuggestions);
  question.addEventListener("keydown", function (ev) {
    if (suggestBox.hidden || ev.isComposing || ev.keyCode === 229) return;
    var n = suggested.length;
    if (ev.key === "ArrowDown") pick((picked + 1) % n);
    else if (ev.key === "ArrowUp") pick(picked <= 0 ? n - 1 : picked - 1);
    else if (ev.key === "Enter" && picked >= 0) send(suggested[picked]);
    else if (ev.key === "Escape") clearSuggestions();
    else return;
    ev.preventDefault();
  });

  function failureText(result) {
    var err = result && result.data && result.data.error;
    if (typeof err === "string" && err.indexOf("한도") !== -1) return err;
    if (result && result.status === 429) return "요청이 너무 많아요. 잠시 후 다시 시도해 주세요.";
    if (result && result.status === 413) return "질문이 너무 길어요. 짧게 줄여 주세요.";
    return "답변을 가져오지 못했어요. 잠시 후 다시 시도해 주세요.";
  }

  $("chat-form").addEventListener("submit", function (ev) {
    ev.preventDefault();
    var q = question.value.trim();
    if (!q || busy) return;
    busy = true;
    question.value = "";
    clearSuggestions();
    addUser(q);
    var bot = addBot("pending");
    var started = Date.now();
    var steps = el("div");
    var draft = el("div");
    var finished = el("div");                          // 여러 질문 중 점검까지 끝난 답
    var checking = el("p", "help", "내용을 확인하고 있어요");
    var current = null;
    var written = "";
    finished.setAttribute("aria-hidden", "true");
    draft.setAttribute("aria-hidden", "true");        // 쓰는 중인 글은 화면 낭독기가 읽지 않고, 확인이 끝난 답만 읽는다
    [finished, steps, draft, checking].forEach(function (node) { bot.appendChild(node); });
    function showDraft(on) { steps.hidden = on; draft.hidden = checking.hidden = !on; }
    function step(text, done) {
      written = "";
      checking.textContent = "내용을 확인하고 있어요";
      showDraft(false);
      if (current && current.text === text) return;
      if (current) {
        current.row.className = "step done";
        current.row.textContent = current.done;
      }
      var row = el("p", "step");
      var elapsed = el("span");
      var spinner = el("span", "spinner");
      spinner.setAttribute("aria-hidden", "true");
      elapsed.setAttribute("aria-hidden", "true");    // 1초마다 바뀌는 숫자는 읽지 않게 한다
      [spinner, el("span", "", text), elapsed].forEach(function (node) { row.appendChild(node); });
      steps.appendChild(row);
      current = { row: row, text: text, done: done, elapsed: elapsed };
      scrollDown();
    }
    function progress(kind, data) {
      if (kind === "status") { step(data.text, data.done); return; }
      if (kind === "draft") {                          // 다 쓴 답을 자료와 대조하는 동안 보여 준다
        written = data.text;
        draft.textContent = "";
        rich(draft, written);
        checking.textContent = data.note;
        showDraft(true);
        return;
      }
      if (kind === "part") {
        rich(finished.appendChild(el("div", "part")), data.text);
        steps.textContent = "";
        current = null;
        step("질문을 살펴보는 중입니다", "질문을 살펴봤습니다");
        return;
      }
      var atEnd = window.innerHeight + window.scrollY >= document.body.scrollHeight - 40;       // 위를 읽고 있으면 끌어내리지 않는다
      written += data.text;
      draft.textContent = "";
      rich(draft, written);
      showDraft(true);
      if (atEnd) scrollDown();
    }
    function fail(res) {                               // 여러 질문 중 이미 끝난 답은 남긴다
      var kept = finished.firstChild;
      bot.className = kept ? "msg-bot" : "msg-bot problem";
      bot.textContent = "";
      if (kept) { finished.removeAttribute("aria-hidden"); bot.appendChild(finished); }
      bot.appendChild(el("p", "", failureText(res)));
    }
    step("질문을 보내는 중입니다", "질문을 보냈습니다");
    var answered = false;
    var timer = setInterval(function () {
      current.elapsed.textContent = " (" + Math.floor((Date.now() - started) / 1000) + "초)";
    }, 1000);
    ask({ question: q, session_id: sessionId() }, progress).then(function (res) {
      clearInterval(timer);
      bot.className = "msg-bot";
      bot.textContent = "";
      var d = res && res.data;
      if (res && res.status === 200 && d && d.answer) {
        rich(bot, d.answer);
        evidence(bot, d.evidence);
        remember(q, d.saved_answer || d.answer);      // 금리 안내는 저장할 수 없어 메모만 남긴다
        rememberRequest(d.answer, q);
        answered = true;
      } else {
        fail(res);
      }
    }, function () {
      clearInterval(timer);
      fail(null);
    }).then(function () { busy = false; scrollDown(); question.focus(); if (answered) loadSuggestions(); });
  });

  Array.prototype.forEach.call(document.querySelectorAll(".faq-item"), function (button) {
    button.addEventListener("click", function () { send(button.getAttribute("data-q")); });
  });

  $("reset").addEventListener("click", function () {
    var old = sessionId();
    call("/chat/" + encodeURIComponent(old), { method: "DELETE" }).then(function () {}, function () {});
    newSession();
    messages.textContent = "";
    clearSuggestions();
    messages.appendChild(faq);
    $("calc-result").textContent = "";
    question.focus();
  });

  var tabs = [["tab-home", "panel-home"], ["tab-chat", "panel-chat"], ["tab-history", "panel-history"], ["tab-calc", "panel-calc"], ["tab-handoff", "panel-handoff"]];
  function selectTab(index) {
    tabs.forEach(function (pair, i) {
      $(pair[0]).setAttribute("aria-selected", i === index ? "true" : "false");
      $(pair[1]).hidden = i !== index;
    });
    if (tabs[index][0] === "tab-history") renderHistory();
    if (tabs[index][0] === "tab-handoff") renderHandoffLog();
    window.scrollTo(0, 0);
  }
  tabs.forEach(function (pair, i) {
    $(pair[0]).addEventListener("click", function () { selectTab(i); });
    $(pair[0]).addEventListener("keydown", function (ev) {
      if (ev.key === "ArrowRight" || ev.key === "ArrowLeft") { var next = (i + 1) % tabs.length; selectTab(next); $(tabs[next][0]).focus(); }
    });
  });

  Array.prototype.forEach.call(document.querySelectorAll("[data-go]"), function (button) {
    button.addEventListener("click", function () {
      var target = button.getAttribute("data-go");
      tabs.forEach(function (pair, i) { if (pair[0] === target) selectTab(i); });
    });
  });

  function list(parent, summary, lines) {
    if (!lines || !lines.length) return;
    var box = el("details");
    box.appendChild(el("summary", "", summary));
    var ul = el("ul");
    lines.forEach(function (l) { ul.appendChild(el("li", "", l)); });
    box.appendChild(ul);
    parent.appendChild(box);
  }

  $("calc-form").addEventListener("submit", function (ev) {
    ev.preventDefault();
    var out = $("calc-result");
    var digits = $("principal").value.replace(/[^0-9]/g, "");
    var rate = $("base_rate").value.trim();
    var body = {
      principal: digits ? Number(digits) : null,
      start_date: $("start_date").value || null,
      maturity_date: $("maturity_date").value || null,
      termination_date: $("termination_date").value || null,
      base_rate: rate ? rate : null
    };
    out.textContent = "";
    call("/api/calc", { method: "POST", body: JSON.stringify(body) }).then(function (res) {
      var r = res && res.data;
      if (!r) { out.appendChild(el("p", "alert", "계산하지 못했어요. 잠시 후 다시 시도해 주세요.")); return; }
      if (r.status === "ok") {
        out.appendChild(el("div", "label", "세전 이자"));
        out.appendChild(el("div", "amount", won(r.interest_krw) + "원"));
        out.appendChild(el("p", "sub", "연 " + r.rate_pct + "% · 경과 " + r.elapsed_days + "일 · " + r.section));
        out.appendChild(el("p", "sub", "원금과 이자 합계 " + won(r.payout_krw) + "원 (세전)"));
        list(out, "계산식 보기", r.formula);
        list(out, "계산 기준 보기", r.assumptions);
      } else if (r.status === "need_base_rate") {
        out.appendChild(el("p", "guide", r.message));
        $("base_rate").focus();
      } else {
        out.appendChild(el("p", "alert", r.message || "입력값을 확인해 주세요."));
      }
    }, function () { out.appendChild(el("p", "alert", "계산하지 못했어요. 잠시 후 다시 시도해 주세요.")); });
  });

  var HANDOFF_PREFIX = "상담원 연결을 요청합니다. 문의 내용: ";
  var handoffConfirm = $("handoff-confirm");
  var handoffStart = $("handoff-start");
  var handoffText = $("handoff-text");
  var handoffResult = $("handoff-result");
  var handoffBusy = false;

  function handoffMessage(cls, text) {
    handoffResult.textContent = "";
    handoffResult.appendChild(el("p", cls, text));
  }

  handoffStart.addEventListener("click", function () {
    var note = handoffText.value.trim();
    handoffResult.textContent = "";
    if (!note) {
      handoffMessage("alert", "상담받고 싶은 내용을 입력해 주세요.");
      handoffText.focus();
      return;
    }
    $("handoff-preview").textContent = note;
    handoffConfirm.hidden = false;
    handoffStart.hidden = true;
  });

  $("handoff-cancel").addEventListener("click", function () {
    handoffConfirm.hidden = true;
    handoffStart.hidden = false;
  });

  $("handoff-save").addEventListener("click", function () {
    var note = handoffText.value.trim();
    if (!note || handoffBusy) return;
    handoffBusy = true;
    handoffMessage("guide", "저장하고 있어요");
    call("/chat", { method: "POST", body: JSON.stringify({ question: HANDOFF_PREFIX + note, session_id: sessionId() }) }).then(function (res) {
      var d = res && res.data;
      handoffResult.textContent = "";
      if (res && res.status === 200 && d && d.answer) {
        rich(handoffResult, d.answer);
        rememberRequest(d.answer, note);
        if (/접수번호/.test(d.answer)) handoffText.value = "";
      } else {
        handoffMessage("alert", "저장하지 못했어요. 하나은행 고객센터나 영업점에 직접 문의해 주세요.");
      }
    }, function () {
      handoffMessage("alert", "저장하지 못했어요. 하나은행 고객센터나 영업점에 직접 문의해 주세요.");
    }).then(function () {
      handoffBusy = false;
      handoffConfirm.hidden = true;
      handoffStart.hidden = false;
    });
  });

  // 계정 모드: 로그인한 아이디와 로그아웃을 보여 주고, 이력은 서버 것을 쓴다 (접근 키 모드에서는 username이 비어 있어 그대로 둔다)
  call("/api/me", { method: "GET" }).then(function (res) {
    var name = res && res.data && res.data.username;
    if (!name) return;
    serverHistory = true;
    $("who-name").textContent = name;
    $("who").hidden = false;
    var help = document.querySelector("#panel-history .help");
    if (help) help.textContent = "지난 문의는 내 계정에 30일 동안 저장돼요. 다른 사람은 볼 수 없어요.";
  });
})();
