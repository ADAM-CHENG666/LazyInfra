(() => {
  const article = document.querySelector("article.reader");
  const panel = document.getElementById("ask-dialog");
  const field = id => panel.querySelector("#ask-" + id);
  const quote = field("quote");
  const question = field("question");
  const presets = [...document.getElementById("ask-presets").content.children];
  const suggestions = field("suggestions");
  const toggle = field("toggle");
  const more = field("more");
  const shortScreen = matchMedia("(max-width: 540px) and (max-height: 779px)");
  const provider = field("provider");
  const custom = field("custom");
  const includeContext = field("with-context").querySelector("input");
  const preview = field("preview");
  const prompt = field("prompt");
  const openButton = field("open");
  const status = field("status");
  const preference = "atlas-ask-provider:" + new URL(".", location.href).pathname;

  const modes = {
    通俗解释: "先说这段内容要解决什么问题，再用原文里的一个值或动作解释关键概念。",
    举例说明: "举一个能手算的小例子，从输入一步步算到输出，再给一种核对结果的方法。",
    公式推导: "解释符号、形状和单位，写出每一步推导及依据，最后代入一组数验算。",
    代码解析: "逐行解释关键代码，跟踪张量形状、读写和输出，估算显存与计算量并说明假设。只讲解，不运行代码。",
    补足基础: "指出读懂这里需要的前置知识，从最基础的一项讲起，再回到原文。",
    思维导图: "用缩进列表画出知识点之间的关系，标明学习顺序和各自解决的问题。",
    复习自测: "总结要点，再出三道由浅入深的自测题。等我作答后再讲解。",
    自由提问: "请针对我的问题作答。",
    图解说明: "结合图注和上下文，说明从哪里看起、怎样跟踪一个对象、能得出什么结论。若看不到图，请说明。",
  };
  let source, mode, destination;
  let choices = [], offset = 0, selectedPreset;

  function buildPrompt() {
    const topic = selectedPreset && !source.topic && document.getElementById(selectedPreset.dataset.topic);
    const titles = topic ? [...source.titles, topic.querySelector("h2").textContent] : source.titles;
    const page = topic ? source.page.split("#")[0] + "#" + topic.id : source.page;
    const parts = [
      "我在学习《Infra宝典》（LazyInfra），请用中文为初学者讲解。" + modes[mode],
      question.value.trim() && "我的问题\n" + question.value.trim(),
      titles.join(" / "),
      includeContext.checked && source.before && "上文\n" + source.before,
      quote.value.trim() && source.label + "\n" + quote.value,
      includeContext.checked && source.after && "下文\n" + source.after,
      "阅读页 " + page + "\nMarkdown " + source.markdown,
    ];
    return parts.filter(Boolean).join("\n\n");
  }

  function update() {
    status.textContent = "";
    prompt.value = buildPrompt();
    field("count").textContent = Array.from(prompt.value).length + " 字";
    const free = mode === "自由提问";
    question.placeholder = free ? "写下你想问的问题" : "补充你的疑问（可选）";
    const missing = free && !question.value.trim();
    field("copy").disabled = missing;
    custom.hidden = provider.value !== "custom";
    destination = askDestination(provider.value, prompt.value, custom.value.trim());
    const copyOnly = destination && !destination.href;
    openButton.hidden = Boolean(copyOnly);
    openButton.disabled = missing || !destination;
    openButton.querySelector("span").textContent = destination?.copy ? "复制并打开" :
      destination?.autoSend ? "打开并发送" : "前往提问";
    const hint = field("hint");
    if (!destination) {
      hint.textContent = "填写 HTTPS 网页地址。支持预填的应用可把 {prompt} 作为查询参数的值。";
    } else if (copyOnly) {
      hint.textContent = "复制完整提问后，切换到" + (provider.value === "local" ? "你的应用" : " " + destination.name) + " 粘贴。";
    } else if (destination.copy) {
      hint.textContent = (destination.tooLong ? "提问较长，已改用复制。" : "") +
        "打开 " + destination.name + " 后，请粘贴完整提问。";
    } else if (destination.app) {
      hint.textContent = "需要安装并注册对应应用。若未唤起，可复制提问后粘贴。";
    } else {
      const notice = destination.notice || (destination.autoSend
        ? "打开 " + destination.name + " 后会直接发送提问。"
        : "提问会传给 " + destination.name + "，可能直接发送。");
      hint.textContent = notice + "提问链接可能保留在浏览历史中。";
    }
  }

  function choose(next) {
    mode = next;
    for (const button of field("modes").children) {
      button.setAttribute("aria-pressed", button.textContent === mode);
    }
    update();
  }

  function displayChoices() {
    const count = Math.min(shortScreen.matches ? 1 : 2, choices.length);
    const group = Array.from({ length: count }, (_, i) => choices[(offset + i) % choices.length]);
    suggestions.replaceChildren(...group);
    more.hidden = suggestions.hidden || choices.length <= count;
  }

  function prepareChoices() {
    selectedPreset?.setAttribute("aria-pressed", "false");
    selectedPreset = null;
    choices = source.topic ? presets.filter(button => button.dataset.topic === source.topic) : presets;
    field("ideas").hidden = !choices.length;
    suggestions.classList.toggle("single-topic", Boolean(source.topic));
    const scope = source.topic && choices.length ? choices[0].querySelector("small").textContent : "本章";
    field("scope").textContent = scope + " · " + choices.length + " 题";
    offset = 0;
    displayChoices();
  }

  toggle.addEventListener("click", () => {
    suggestions.hidden = !suggestions.hidden;
    toggle.setAttribute("aria-expanded", !suggestions.hidden);
    displayChoices();
  });
  more.addEventListener("click", () => {
    offset = (offset + suggestions.childElementCount) % choices.length;
    displayChoices();
  });
  shortScreen.addEventListener("change", displayChoices);

  function presetText(button) {
    return button.querySelector("span").textContent;
  }
  for (const button of presets) {
    button.addEventListener("click", () => {
      // Replace just the previous preset. Keep any notes the reader added.
      const notes = selectedPreset
        ? question.value.slice(presetText(selectedPreset).length).replace(/^\n/, "")
        : question.value;
      selectedPreset?.setAttribute("aria-pressed", "false");
      selectedPreset = selectedPreset === button ? null : button;
      selectedPreset?.setAttribute("aria-pressed", "true");
      question.value = selectedPreset ? [presetText(button), notes].filter(Boolean).join("\n") : notes;
      choose(selectedPreset ? "自由提问" : source.mode);
    });
  }
  question.addEventListener("input", () => {
    // An edited preset has become the reader's own draft.
    if (selectedPreset && !question.value.startsWith(presetText(selectedPreset))) {
      selectedPreset.setAttribute("aria-pressed", "false");
      selectedPreset = null;
    }
  });

  function show(info) {
    // Another chapter or tab may have changed the choice since this page loaded.
    restoreProvider();
    source = info;
    selectionButton.hidden = true;
    field("location").textContent = info.titles.slice(-2).join(" / ");
    field("source").textContent = info.label;
    quote.value = info.quote;
    quote.classList.toggle("literal", ["代码解析", "公式推导"].includes(info.mode));
    question.value = "";
    prepareChoices();
    field("with-context").hidden = !info.before && !info.after;
    includeContext.checked = true;
    preview.open = false;
    const figure = info.mode === "图解说明";
    for (const button of field("modes").children) {
      button.hidden = button.textContent === (figure ? "代码解析" : "图解说明");
    }
    choose(info.mode);
    panel.showModal();
    panel.scrollTop = 0;
  }

  for (const label of Object.keys(modes)) {
    const button = document.createElement("button");
    button.type = "button";
    button.textContent = label;
    button.addEventListener("click", () => {
      choose(label);
      if (label === "自由提问") question.focus();
    });
    field("modes").append(button);
  }
  for (const [label, entries] of Object.entries(askProviderGroups)) {
    const group = document.createElement("optgroup");
    group.label = label;
    for (const [id, entry] of Object.entries(entries)) group.append(new Option(entry.name, id));
    provider.append(group);
  }
  provider.add(new Option("自定义网页…", "custom"));

  // Share just the option ID across this book. Never store text or a custom URL.
  function restoreProvider() {
    for (const store of ["localStorage", "sessionStorage"]) {
      try {
        const last = window[store].getItem(preference);
        if (last === "custom" || Object.hasOwn(askProviders, last)) {
          provider.value = last;
          return;
        }
      } catch { /* Storage can be restricted in private or local previews. */ }
    }
  }
  function rememberProvider() {
    for (const store of ["localStorage", "sessionStorage"]) {
      try {
        window[store].setItem(preference, provider.value);
        return;
      } catch { /* Keep the current selection even if neither store is writable. */ }
    }
  }
  restoreProvider();
  provider.addEventListener("change", () => {
    rememberProvider();
    update();
  });
  panel.addEventListener("input", event => {
    if (event.target !== provider) update();
  });
  field("close").addEventListener("click", () => panel.close());
  panel.addEventListener("click", event => {
    if (event.target !== panel) return;
    const rect = panel.getBoundingClientRect();
    if (event.clientX < rect.left || event.clientX > rect.right ||
        event.clientY < rect.top || event.clientY > rect.bottom) panel.close();
  });

  async function copyPrompt() {
    try {
      await navigator.clipboard.writeText(prompt.value);
      status.textContent = "已复制完整提问。";
      return true;
    } catch {
      preview.open = true;
      prompt.focus();
      prompt.select();
      status.textContent = "浏览器未允许自动复制。已选中完整提问，请手动复制。";
      return false;
    }
  }
  field("copy").addEventListener("click", copyPrompt);
  function offerLink(target) {
    const link = document.createElement("a");
    link.textContent = "打开 " + target.name;
    link.href = target.href;
    if (!target.app) {
      link.target = "_blank";
      link.rel = "noopener noreferrer";
    }
    status.append(" ", link);
  }
  openButton.addEventListener("click", async () => {
    const target = destination;
    if (!target?.href) return;
    const copied = target.copy && await copyPrompt();
    if (destination !== target || !panel.open) return;
    if (target.copy && !copied) return offerLink(target);
    if (target.app) {
      location.assign(target.href);
    } else {
      window.open(target.href, "_blank", "noopener,noreferrer");
      if (copied) {
        // An async clipboard write can outlive the browser's popup allowance.
        status.textContent = "已复制。若新标签页未打开，请点击";
        offerLink(target);
      } else {
        status.textContent = "若未带入提问，可复制后粘贴。";
      }
    }
  });

  function trigger(title, label = "AI") {
    const button = document.getElementById("ask-trigger").content.firstElementChild.cloneNode(true);
    button.setAttribute("aria-label", title);
    button.title = title;
    button.dataset.label = label;
    return button;
  }

  function action(node, title, label) {
    const button = trigger(title, label);
    button.addEventListener("click", event => {
      event.preventDefault(); // Keep the surrounding question's summary in its current state.
      show(askContext.from(node));
    });
    return button;
  }

  const head = article.querySelector(".article-head");
  head.prepend(action(head.querySelector("h1"), "向 AI 提问本章内容", "向 AI 提问"));
  for (const heading of article.querySelectorAll(".topic > h2, .topic > h3, .topic summary > h3")) {
    heading.append(action(heading, "向 AI 提问本节内容"));
  }
  for (const formula of article.querySelectorAll(".math-display")) {
    formula.append(action(formula, "让 AI 推导公式"));
  }
  for (const figure of article.querySelectorAll("figure")) {
    const caption = figure.querySelector("figcaption");
    if (caption && figure.querySelector("img")) caption.prepend(action(figure, "根据图注和链接向 AI 提问"));
  }
  for (const code of article.querySelectorAll("pre > code")) {
    const pre = code.parentElement;
    const box = document.createElement("div");
    box.className = "ask-code";
    const tools = document.createElement("div");
    tools.className = "ask-code-tools";
    tools.textContent = code.className.replace(/^language-/, "");
    const copy = document.createElement("button");
    copy.type = "button";
    copy.textContent = "复制代码";
    copy.addEventListener("click", async () => {
      try {
        await navigator.clipboard.writeText(code.textContent);
        copy.textContent = "已复制";
      } catch {
        const range = document.createRange();
        range.selectNodeContents(code);
        getSelection().removeAllRanges();
        getSelection().addRange(range);
        copy.textContent = "请手动复制";
      }
      setTimeout(() => { copy.textContent = "复制代码"; }, 2200);
    });
    tools.append(action(pre, "让 AI 解析代码", "解析代码"), copy);
    pre.before(box);
    box.append(tools, pre);
  }

  const selectionButton = trigger("针对选中文字向 AI 提问", "向 AI 提问");
  selectionButton.id = "ask-selection";
  selectionButton.hidden = true;
  document.body.append(selectionButton);
  let selected;
  function updateSelection() {
    const selection = getSelection();
    selectionButton.hidden = true;
    if (!selection?.rangeCount || selection.isCollapsed || document.querySelector("dialog[open]")) return;
    const range = selection.getRangeAt(0);
    if (!article.contains(range.commonAncestorContainer) || !selection.toString().trim()) return;
    for (const node of [range.startContainer, range.endContainer]) {
      const el = node.nodeType === Node.ELEMENT_NODE ? node : node.parentElement;
      if (el.closest("button,select,input,textarea,nav,.ask-code-tools")) return;
    }
    const rect = range.getBoundingClientRect();
    if (!rect.height || rect.bottom < 0 || rect.top > innerHeight) return;
    selected = range.cloneRange();
    selectionButton.hidden = false;
    const width = selectionButton.offsetWidth;
    const height = selectionButton.offsetHeight;
    const minTop = parseFloat(getComputedStyle(document.documentElement).scrollPaddingTop);
    const above = rect.top - height - 8;
    const top = above >= minTop ? above : Math.min(rect.bottom + 8, innerHeight - height - 8);
    const left = Math.min((rect.left + rect.right - width) / 2, innerWidth - width - 8);
    selectionButton.style.top = Math.max(minTop, top) + "px";
    selectionButton.style.left = Math.max(8, left) + "px";
  }
  selectionButton.addEventListener("pointerdown", event => event.preventDefault());
  selectionButton.addEventListener("click", () => show(askContext.selection(selected)));
  document.addEventListener("selectionchange", updateSelection);
  document.addEventListener("keydown", event => {
    if (event.key === "Escape") selectionButton.hidden = true;
  });
  window.addEventListener("resize", () => { selectionButton.hidden = true; });
  document.addEventListener("scroll", () => { selectionButton.hidden = true; }, true);
})();
