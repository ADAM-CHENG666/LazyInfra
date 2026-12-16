function openDirectoryBookmark() {
  if (location.hash && !document.getElementById(location.hash.slice(1))) {
    location.replace("contents.html" + location.hash);
  }
}

openDirectoryBookmark();
window.addEventListener("hashchange", openDirectoryBookmark);

const map = document.querySelector(".course-map");
const graph = map.querySelector(".course-graph");
const topics = map.querySelector(".map-topics");
const stages = [...graph.querySelectorAll(".stage-nodes")];
const lines = graph.querySelector(".map-lines");
const endpoints = lines.querySelector(".map-endpoints");
const across = lines.querySelector(".map-connection");
let connection = [];

// Measure the rendered modules so the arrows stay attached as descriptions wrap.
function drawRoutes() {
  const bounds = graph.getBoundingClientRect();
  const mobile = getComputedStyle(graph).getPropertyValue("--stacked").trim() === "1";
  function box(node) {
    const rect = node.getBoundingClientRect();
    const x = rect.left - bounds.left;
    const y = rect.top - bounds.top;
    return {x, y, cx:x + rect.width / 2, cy:y + rect.height / 2,
            right:x + rect.width, bottom:y + rect.height};
  }
  const branches = [];
  const arrows = [];
  function arrow(d) {
    const path = document.createElementNS(lines.namespaceURI, "path");
    path.setAttribute("d", d);
    arrows.push(path);
  }

  if (mobile) {
    // A single spine connects the stacked modules without running through the text.
    const nodes = [...graph.querySelectorAll(".course-node")].map(box);
    branches.push(`M${nodes[0].x} ${nodes[0].cy} H5 V${nodes.at(-1).cy}`);
    for (const node of nodes.slice(1)) arrow(`M5 ${node.cy} H${node.x - 2}`);
  } else {
    const rows = stages.map(stage => [...stage.children].map(box));
    for (let i = 1; i < rows.length; i++) {
      const above = rows[i - 1], below = rows[i];
      const middle = (above[0].bottom + below[0].y) / 2;
      const xs = [...above, ...below].map(node => node.cx);
      branches.push(`M${Math.min(...xs)} ${middle} H${Math.max(...xs)}`);
      for (const node of above) branches.push(`M${node.cx} ${node.bottom} V${middle}`);
      for (const node of below) arrow(`M${node.cx} ${middle} V${node.y - 2}`);
    }
  }
  lines.querySelector(".map-branches").setAttribute("d", branches.join(" "));
  endpoints.replaceChildren(...arrows);

  if (!connection.length) {
    across.removeAttribute("d");
    return;
  }
  const [a, b] = connection.map(box);
  const middle = (a.bottom + b.y) / 2;
  if (mobile) across.setAttribute("d", `M${a.x} ${a.cy} H5 V${b.cy} H${b.x - 2}`);
  else if (a.right < b.x) across.setAttribute("d", `M${a.right} ${a.cy} H${b.x - 2}`);
  else across.setAttribute("d", `M${a.cx} ${a.bottom} V${middle} H${b.cx} V${b.y - 2}`);
}

for (const button of graph.querySelectorAll(".node-head button")) {
  button.setAttribute("aria-expanded", "false");
  button.addEventListener("click", () => {
    button.setAttribute("aria-expanded", String(button.getAttribute("aria-expanded") !== "true"));
  });
}
topics.hidden = false;
topics.addEventListener("click", event => {
  const selected = event.target.closest("button");
  if (!selected) return;
  for (const button of topics.querySelectorAll("button")) {
    button.setAttribute("aria-pressed", String(button === selected));
    document.getElementById(button.getAttribute("aria-controls")).hidden = button !== selected;
  }
  for (const item of graph.querySelectorAll(".on-route")) item.classList.remove("on-route");
  const note = document.getElementById(selected.getAttribute("aria-controls"));
  connection = [...note.querySelectorAll("a")].map(link => {
    const page = link.getAttribute("href").split("#")[0];
    const chapter = graph.querySelector(`.map-chapter[href="${page}"]`);
    const node = chapter.closest(".course-node");
    chapter.classList.add("on-route");
    node.classList.add("on-route");
    return node;
  });
  drawRoutes();
});
const observer = new ResizeObserver(drawRoutes);
observer.observe(graph);
for (const stage of stages) observer.observe(stage);
