(() => {
  const figure = document.querySelector("#vl");
  const input = document.querySelector("#vl-step");
  const trace = validationSteps.map(row => ({
    step: row.step,
    grad: 100 * Math.abs(row.grad_norm_b - row.grad_norm_a) / row.grad_norm_a,
    loss: Math.abs(row.loss_b - row.loss_a),
    a: row.grad_norm_a,
    b: row.grad_norm_b,
  }));
  const position = step => (step - 1) * 100 / (trace.length - 1);
  const failed = row => row.grad > 5 || row.loss > 0.05;

  function plot(key, max, limit, ticks) {
    const panel = figure.querySelector("#vl-" + key);
    const y = n => 100 - n * 100 / max;
    for (const n of ticks) {
      const tick = document.createElement("div");
      tick.className = n === limit ? "vl-limit" : "vl-tick";
      tick.style.top = y(n) + "%";
      const label = document.createElement("span");
      label.textContent = n;
      tick.append(label);
      panel.append(tick);
    }
    const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
    svg.setAttribute("viewBox", "0 0 100 100");
    svg.setAttribute("preserveAspectRatio", "none");
    const path = document.createElementNS(svg.namespaceURI, "polyline");
    path.setAttribute("points", trace.map(row => position(row.step) + "," + y(row[key])).join(" "));
    path.setAttribute("vector-effect", "non-scaling-stroke");
    svg.append(path);
    panel.append(svg);
    trace.filter(row => row[key] > limit).forEach(row => {
      const dot = document.createElement("span");
      dot.className = "vl-exception";
      dot.style.left = position(row.step) + "%";
      dot.style.top = y(row[key]) + "%";
      panel.append(dot);
    });
    panel.addEventListener("click", e => {
      const {left, width} = panel.getBoundingClientRect();
      input.value = Math.round((e.clientX - left) / width * (trace.length - 1)) + 1;
      select();
    });
  }

  function select() {
    const row = trace[Number(input.value) - 1];
    figure.style.setProperty("--selected", position(row.step) + "%");
    const count = trace.slice(0, row.step).filter(failed).length;
    figure.querySelector("output").textContent =
      `第 ${row.step} 步　·　梯度范数 ${row.a.toFixed(4)} → ${row.b.toFixed(4)}\n` +
      `相对偏差 ${row.grad.toFixed(2)}%　·　损失绝对差 ${row.loss.toFixed(5)}\n` +
      `本步${failed(row) ? "超限" : "在容差内"}，截至本步累计超限 ${count} 次。`;
  }

  plot("grad", 75, 5, [5, 25, 50, 75]);
  plot("loss", 0.06, 0.05, [0, 0.02, 0.04, 0.05]);
  for (const step of [1, 20, 40, 60, 80, 100]) {
    const tick = document.createElement("span");
    tick.textContent = step;
    tick.style.left = position(step) + "%";
    figure.querySelector(".vl-axis").append(tick);
  }
  for (const row of trace.filter(failed)) {
    const button = document.createElement("button");
    button.type = "button";
    button.textContent = "超限 · " + row.step;
    button.addEventListener("click", () => { input.value = row.step; select(); });
    figure.querySelector("#vl-jump").append(button);
  }
  input.addEventListener("input", select);
  select();
  figure.hidden = false;
})();
