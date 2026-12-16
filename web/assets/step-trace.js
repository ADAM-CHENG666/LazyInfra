(() => {
  const panel = document.querySelector(".step-trace");
  if (!panel) return;
  const slider = panel.querySelector("#trace-time");
  const duration = panel.querySelector("#trace-duration");
  const presets = panel.querySelectorAll("button");
  const lanes = panel.querySelectorAll(".trace-lane");
  const scale = panel.querySelector(".trace-scale");
  const percent = t => (100 * t / slider.max) + "%";
  for (let t = 0; t <= slider.max; t += 2) {
    const tick = document.createElement("span");
    tick.textContent = t;
    tick.style.left = percent(t);
    scale.append(tick);
  }

  let merged, start;
  function scrub() {
    const t = Number(slider.value);
    panel.style.setProperty("--cursor", percent(t));
    const state = t < 5 ? "两卡同时计算梯度" :
      t < 7 ? "卡 0 已交出梯度，通信还在等卡 1" :
      t < Math.min(9, merged) ? "合并梯度与独立计算重叠" :
      t < start ? (merged > 9 ? "独立计算完成，等通信" : "通信完成，等独立计算") :
      t < start + 2 ? "两项结果已就绪，正在更新" : "本步完成";
    panel.querySelector('output[for="trace-time"]').textContent =
      t.toFixed(1) + " ms · " + state;
  }

  function draw() {
    const comm = Number(duration.value);
    merged = 7 + comm;
    panel.querySelector(".trace-control output").textContent = comm.toFixed(1) + " ms";
    presets.forEach(button => button.setAttribute("aria-pressed", String(button.value === duration.value)));
    start = Math.max(9, merged);
    lanes.forEach(lane => lane.replaceChildren());
    function block(row, left, right, label, color) {
      const bar = document.createElement("span");
      bar.textContent = label;
      bar.title = label + " " + left + "–" + right + " ms";
      bar.style.left = percent(left);
      bar.style.width = percent(right - left);
      bar.style.background = color;
      lanes[row].append(bar);
    }
    block(0, 0, 5, "梯度", "#336998");
    block(0, 5, 9, "独立计算", "#14766d");
    block(1, 0, 7, "梯度", "#336998");
    if (comm > 0) block(2, 7, merged, comm >= 1 ? String(comm) : "", "#a55416");
    block(3, start, start + 2, "更新", "#715397");
    const step = start + 2;
    const path = merged > 9 ? "卡 1 梯度 → 归约 → 更新" :
      merged < 9 ? "卡 0 梯度 → 剩余反向 → 更新" : "归约和剩余反向在 9 ms 同时完成，两条路径都关键";
    panel.querySelector(".trace-result").textContent =
      "归约完成 " + merged.toFixed(1) + " ms　·　单独等通信 " + (start - 9).toFixed(1) + " ms\n" +
      "整步 " + step.toFixed(1) + " ms　·　吞吐增幅 " + ((12 / step - 1) * 100).toFixed(2) + "%\n" +
      "关键路径　" + path;
    scrub();
  }
  slider.addEventListener("input", scrub);
  duration.addEventListener("input", draw);
  presets.forEach(button => button.addEventListener("click", () => {
    duration.value = button.value;
    draw();
  }));
  draw();
  panel.hidden = false;
})();
