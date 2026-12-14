// One modal for both static pages and dynamically rendered quick-reference entries.
(() => {
  const viewer = document.createElement("dialog");
  viewer.className = "image-viewer";
  viewer.setAttribute("aria-label", "图片预览");
  viewer.innerHTML = `
    <img draggable="false" alt="">
    <button type="button" aria-label="关闭图片预览">×</button>
    <span class="image-hint"></span>`;
  const image = viewer.querySelector("img");
  const hint = viewer.querySelector(".image-hint");
  const pointers = new Map();
  let aspect, width, height, x, y, zoom;

  function render() {
    // Keep a piece of the picture reachable even after a long drag.
    const w = width * zoom, h = height * zoom;
    const limitX = (viewer.clientWidth + w) / 2 - Math.min(80, w / 2);
    const limitY = (viewer.clientHeight + h) / 2 - Math.min(80, h / 2);
    x = Math.max(-limitX, Math.min(limitX, x));
    y = Math.max(-limitY, Math.min(limitY, y));
    hint.hidden = zoom !== 1 || x !== 0 || y !== 0;
    // Resize the image itself so vector diagrams stay crisp when magnified.
    image.style.width = w + "px";
    image.style.height = h + "px";
    image.style.transform = `translate(-50%, -50%) translate(${x}px, ${y}px)`;
  }

  function fit() {
    const availableHeight = viewer.clientHeight - Math.min(100, viewer.clientHeight * .16);
    width = Math.min(viewer.clientWidth * .96, availableHeight * aspect);
    height = width / aspect;
    x = y = 0;
    zoom = 1;
    render();
  }

  function zoomAt(factor, clientX, clientY) {
    const next = Math.max(.25, Math.min(10, zoom * factor));
    // Preserve the point beneath the wheel pointer or the midpoint of a pinch.
    x += (clientX - viewer.clientWidth / 2 - x) * (1 - next / zoom);
    y += (clientY - viewer.clientHeight / 2 - y) * (1 - next / zoom);
    zoom = next;
    render();
  }

  function open(source) {
    if (viewer.open || !source.naturalWidth || !source.naturalHeight) return;
    aspect = source.naturalWidth / source.naturalHeight;
    image.alt = source.alt;
    image.src = source.currentSrc || source.src;
    hint.textContent = matchMedia("(pointer: coarse)").matches
      ? "双指缩放 · 拖动平移 · 轻触背景关闭"
      : "滚轮缩放 · 拖动平移 · 点击背景关闭";
    viewer.showModal();
    fit();
  }

  viewer.addEventListener("wheel", event => {
    event.preventDefault();
    const unit = event.deltaMode === 1 ? 16 : event.deltaMode === 2 ? viewer.clientHeight : 1;
    zoomAt(Math.exp(-event.deltaY * unit * .002), event.clientX, event.clientY);
  }, {passive:false});

  function gesture() {
    const [a, b = a] = pointers.values();
    return {x:(a.x + b.x) / 2, y:(a.y + b.y) / 2, distance:Math.hypot(a.x - b.x, a.y - b.y)};
  }
  image.addEventListener("pointerdown", event => {
    if (event.button !== 0 || pointers.size >= 2) return;
    image.setPointerCapture(event.pointerId);
    pointers.set(event.pointerId, {x:event.clientX, y:event.clientY});
  });
  image.addEventListener("pointermove", event => {
    if (!pointers.has(event.pointerId)) return;
    const before = gesture();
    pointers.set(event.pointerId, {x:event.clientX, y:event.clientY});
    const after = gesture();
    x += after.x - before.x;
    y += after.y - before.y;
    if (before.distance) zoomAt(after.distance / before.distance, after.x, after.y);
    else render();
  });
  image.addEventListener("lostpointercapture", event => pointers.delete(event.pointerId));

  viewer.addEventListener("click", event => {
    if (event.target !== image) viewer.close();
  });
  viewer.addEventListener("keydown", event => {
    event.stopPropagation();
    if (event.ctrlKey || event.metaKey || event.altKey) return;
    switch (event.key) {
      case "+": case "=": zoomAt(1.25, viewer.clientWidth / 2, viewer.clientHeight / 2); break;
      case "-": zoomAt(.8, viewer.clientWidth / 2, viewer.clientHeight / 2); break;
      case "0": fit(); break;
      case "ArrowLeft": x -= 48; break;
      case "ArrowRight": x += 48; break;
      case "ArrowUp": y -= 48; break;
      case "ArrowDown": y += 48; break;
      default: return; // Native dialog handles Escape and focus restoration.
    }
    event.preventDefault();
    if (event.key.startsWith("Arrow")) render();
  });
  window.addEventListener("resize", () => {
    if (viewer.open) fit();
  });
  viewer.addEventListener("close", () => {
    pointers.clear();
    image.removeAttribute("src");
  });
  document.body.append(viewer);

  const main = document.querySelector("main");
  function prepare(root) {
    for (const img of root.querySelectorAll("img")) {
      img.tabIndex = 0;
      img.setAttribute("role", "button");
      img.setAttribute("aria-haspopup", "dialog");
      img.setAttribute("aria-label", "放大图片 " + img.alt);
    }
  }
  prepare(main);
  const detail = document.querySelector("#quick-detail");
  if (detail) new MutationObserver(() => prepare(detail)).observe(detail, {childList:true});

  main.addEventListener("click", event => {
    if (event.target instanceof HTMLImageElement) {
      event.preventDefault();
      open(event.target);
    }
  });
  main.addEventListener("keydown", event => {
    if (event.target instanceof HTMLImageElement && (event.key === "Enter" || event.key === " ")) {
      event.preventDefault();
      open(event.target);
    }
  });
})();
