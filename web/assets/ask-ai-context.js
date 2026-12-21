// Work with a copy of the reader DOM. KaTeX includes both typeset symbols and
// their TeX source; taking textContent directly would include the formula twice.
const askContext = (() => {
  const article = document.querySelector("article.reader");
  const chapter = article.querySelector("h1").textContent;
  const { chapter: slug, markdown: filename } = document.querySelector("#ask-dialog").dataset;
  // Keep local paths, query parameters and preview hosts out of shared questions.
  const published = location.protocol === "https:" && location.hostname.endsWith(".github.io");
  const base = published ? new URL(".", location.href) : new URL("https://lazyagi.github.io/LazyInfra/");
  const markdown = published ? new URL(filename, base).href
    : "https://raw.githubusercontent.com/LazyAGI/LazyInfra/main/chapters/" + filename;

  function read(fragment) {
    const ignored = "button,script,style,select,svg,.ask-code-tools,[hidden],details:not([open]) > :not(summary)";
    for (const el of fragment.querySelectorAll(ignored)) el.remove();
    for (const math of fragment.querySelectorAll("math")) {
      const tex = math.querySelector('annotation[encoding="application/x-tex"]');
      if (tex) math.replaceWith("$" + tex.textContent + "$");
    }
    for (const row of fragment.querySelectorAll("tr")) {
      row.replaceWith([...row.cells].map(cell => cell.textContent.trim()).join(" | ") + "\n");
    }
    for (const block of fragment.querySelectorAll("p,li,h2,h3,h4,pre,br,.math-display")) block.after("\n");
    return fragment.textContent.trim().replace(/\n{2,}/g, "\n");
  }

  function text(node) {
    return read(node.cloneNode(true));
  }

  function element(node) {
    return node.nodeType === Node.ELEMENT_NODE ? node : node.parentElement;
  }

  function clip(value, limit, tail = false) {
    const chars = Array.from(value);
    if (chars.length <= limit) return value;
    // Keep a whole sentence or table row when it fits most of the excerpt.
    const slice = tail ? chars.slice(-limit) : chars.slice(0, limit);
    const boundary = ch => /[。！？\n]/.test(ch);
    if (tail) {
      const start = slice.findIndex(boundary);
      if (start >= 0 && start < limit / 2) return slice.slice(start + 1).join("").trimStart();
      return "…" + slice.join("");
    }
    const end = slice.findLastIndex(boundary);
    if (end >= limit / 2) return slice.slice(0, end + 1).join("").trimEnd();
    return slice.join("") + "…";
  }

  function position(node) {
    const topic = node.closest(".topic");
    const section = topic?.querySelector("h2");
    const heading = topic && [...topic.querySelectorAll("h3[id],h4[id]")].reverse().find(h => {
      const fold = h.closest("details");
      return (!fold || fold.contains(node)) &&
        (h === node || h.contains(node) || (h.compareDocumentPosition(node) & Node.DOCUMENT_POSITION_FOLLOWING));
    });
    const anchor = node.closest("figure[id]")?.id || heading?.id || topic?.id;
    const page = new URL(slug + ".html", base).href + (anchor ? "#" + anchor : "");
    const titles = [chapter, section && text(section), heading && text(heading)].filter(Boolean);
    return { titles, page, markdown, topic: topic?.id };
  }

  // Limit surrounding prose to the selection's own block and its immediate
  // neighbours. The range itself (including code indentation) is never clipped.
  function context(range) {
    function side(before) {
      const edge = element(before ? range.startContainer : range.endContainer);
      const block = edge.closest("p,li,tr,pre,figcaption,h2,h3,h4");
      const part = range.cloneRange();
      part.collapse(before);
      if (block) {
        if (before) part.setStart(block, 0);
        else part.setEnd(block, block.childNodes.length);
      }
      const other = before ? block?.previousElementSibling : block?.nextElementSibling;
      const nearby = other?.matches("p,li,tr") ? text(other) : "";
      const pieces = [read(part.cloneContents()), nearby];
      return clip((before ? pieces.reverse() : pieces).filter(Boolean).join("\n"), 90, before);
    }
    return { before: side(true), after: side(false) };
  }

  function selection(range) {
    const start = element(range.startContainer);
    const end = element(range.endContainer);
    // A partial MathML tree can omit its annotation. Include the entire expression.
    const first = start.closest("math");
    const last = end.closest("math");
    if (first) range.setStartBefore(first);
    if (last) range.setEndAfter(last);
    const code = start.closest("pre")?.contains(end);
    const quote = code ? range.toString() : read(range.cloneContents());
    return { ...position(start), ...context(range), quote, label: "选中原文",
      mode: code ? "代码解析" : first && first === last ? "公式推导" : "通俗解释" };
  }

  function excerpt(heading) {
    // A collapsed question keeps the answer next to its summary, not its h3.
    const chunks = [];
    let next = (heading.closest("summary") || heading).nextElementSibling;
    while (next && !next.matches("h3,details,.topic-questions")) {
      if (next.matches("p,ul,ol,blockquote,.math-display,.table-wrap,.topic-answer,pre,.ask-code")) {
        chunks.push(text(next));
        if (chunks.join("\n").length >= 380) break;
      }
      next = next.nextElementSibling;
    }
    if (heading.matches("h2")) {
      const titles = [...heading.parentElement.querySelectorAll(":scope > h3")].map(text);
      if (titles.length) return [clip(chunks.join("\n"), 240), "本节提纲", ...titles].filter(Boolean).join("\n");
    }
    return clip(chunks.join("\n"), 480) || text(heading);
  }

  function from(node) {
    const info = position(node);
    if (node.matches("h1")) {
      const intro = [...article.querySelectorAll(".article-head p")].map(text).join("\n");
      const sections = [...article.querySelectorAll(".topic > h2")].map(text);
      return { ...info, label: "本章导读与提纲", quote: [clip(intro, 220), ...sections].join("\n"), mode: "复习自测" };
    }
    if (node.matches("h2,h3")) {
      return { ...info, label: "小节摘录", quote: excerpt(node), mode: "通俗解释" };
    }

    const block = node.closest(".ask-code") || node;
    const previous = block.previousElementSibling;
    const next = block.nextElementSibling;
    info.before = previous?.matches("p,li,ul,ol") ? clip(text(previous), 120, true) : "";
    info.after = next?.matches("p,li,ul,ol") ? clip(text(next), 180) : "";
    if (node.matches(".math-display")) {
      const tex = node.querySelector('annotation[encoding="application/x-tex"]');
      return { ...info, label: "公式 · LaTeX", quote: tex?.textContent || text(node), mode: "公式推导" };
    }
    if (node.matches("pre")) {
      const code = node.querySelector("code");
      const lang = code.className.replace(/^language-/, "");
      return { ...info, label: lang ? "代码 · " + lang : "代码", quote: code.textContent, mode: "代码解析" };
    }
    const image = node.querySelector("img");
    const caption = text(node.querySelector("figcaption"));
    const src = new URL(image.getAttribute("src"), base);
    const quote = [caption, image.alt && !caption.includes(image.alt) ? image.alt : "",
      src.protocol === "https:" ? src.href : ""].filter(Boolean).join("\n");
    return { ...info, label: "图注与链接", quote, mode: "图解说明" };
  }
  return { from, selection };
})();
