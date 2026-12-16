(() => {
  const panel = document.getElementById("collective-trace");
  const scene = panel.querySelector("#ct-scene");
  const intervention = panel.querySelector("#ct-change");
  const tracks = panel.querySelectorAll(".ct-track");
  const pct = time => time / 14 * 100 + "%";
  for (let time = 0; time <= 14; time += 2) {
    const tick = document.createElement("span");
    tick.style.left = pct(time);
    tick.textContent = time;
    panel.querySelector(".ct-axis").append(tick);
  }

  function drawRow(after) {
    const change = after ? intervention.value : "";
    const ready = scene.value === "late" && change !== "balance" ? 10 : 4;
    const free = scene.value === "queue" && change !== "free" ? 10 : 4;
    const duration = (scene.value === "wire" ? 8 : 2) / (change === "half" ? 2 : 1);
    const begin = Math.max(4, ready, free);
    const readable = begin + duration;
    const update = Math.max(9, readable);

    function bar(index, left, right, kind, label) {
      const item = document.createElement("span");
      item.className = kind;
      item.style.left = pct(left);
      item.style.width = pct(right - left);
      item.style.top = after ? "19px" : "3px";
      item.title = (after ? "改动后" : "原配置") + " · " + label + "  " + left + "–" + right + " ms";
      tracks[index].append(item);
    }
    bar(0, 0, 4, "ct-compute", "卡 0");
    bar(1, 0, ready, "ct-compute", "卡 1");
    if (free > 4) bar(2, 4, free, "ct-previous", "前一桶占用");
    bar(2, begin, readable, "ct-current", "本次通信");
    bar(3, 4, 9, "ct-compute", "独立计算");
    bar(4, update, update + 2, "ct-update", "更新");
    return {begin, readable, finish: update + 2};
  }

  function draw() {
    tracks.forEach(track => track.replaceChildren());
    const a = drawRow(false);
    const b = drawRow(true);
    const delta = a.finish - b.finish;
    const report = `通信起止　${a.begin}–${a.readable} → ${b.begin}–${b.readable} ms\n` +
      `整步　${a.finish} → ${b.finish} ms　·　节省 ${delta} ms。` +
      (b.readable < 9 ? "更新转为等待独立计算。" :
        delta === 0 ? "改动没有提前最后一项依赖。" : "更新仍在等归约结果。");
    panel.querySelector("output").textContent = report;
    panel.querySelector(".ct-chart").setAttribute("aria-label", report);
  }
  panel.addEventListener("change", draw);
  draw();
  panel.hidden = false;
})();
