(() => {
  // The original plate remains readable in the quick reader and without JavaScript.
  function choices(root, render) {
    const buttons = root.querySelectorAll("button");
    const [left, right] = root.querySelectorAll(".step-pair span");
    const bar = root.querySelector(".step-bar");
    function select(index) {
      buttons.forEach((button, i) => button.setAttribute("aria-pressed", String(i === index)));
      const { fraction, labels, note } = render(index);
      left.textContent = labels[0];
      right.textContent = labels[1];
      bar.classList.toggle("waiting", fraction === null);
      bar.firstElementChild.style.width = 100 * (fraction ?? 0) + "%";
      root.querySelector("output").textContent = note;
    }
    buttons.forEach((button, i) => button.addEventListener("click", () => select(i)));
    select(0);
  }

  function weightTrace(root) {
    const notes = [
      "两个候选的分数都为 0，各占一半。",
      "已经算出了梯度，权重还在 0。",
      "权重已写回，等待用新权重做前向。",
      "这次只测概率和损失，权重仍是 0.1。"
    ];
    const percent = p => (100 * p).toFixed(1) + "%";
    const [weight, grad, loss] = root.querySelectorAll("dd");
    choices(root, stage => {
      const w = stage < 2 ? 0 : 0.1;
      const waiting = stage === 2;
      const p = 1 / (1 + Math.exp(-w));
      weight.textContent = String(w);
      grad.textContent = stage === 1 || waiting ? "−0.5" : "—";
      loss.textContent = waiting ? "—" : (-Math.log(p)).toFixed(4);
      return {
        fraction: waiting ? null : p,
        labels: waiting ? ["等待重新计算概率", ""] : ["很　" + percent(p), "冷　" + percent(1 - p)],
        note: notes[stage]
      };
    });
  }

  function tokenMean(root) {
    choices(root, mode => {
      const fraction = mode === 0 ? 0.5 : 1536 / (1536 + 1024);
      const share = Math.round(100 * fraction);
      const mean = fraction * 1 + (1 - fraction) * 3;
      return {
        fraction,
        labels: ["卡 0　" + share + "%", "卡 1　" + (100 - share) + "%"],
        note: "平均损失　" + Number(mean.toFixed(1))
      };
    });
  }

  function memoryPeak(root) {
    const slider = root.querySelector("input");
    const [amount, result] = root.querySelectorAll("output");
    // Count hundredths of a GiB so the two maxima tie exactly at 0.75 GiB.
    const names = ["步开始", "第 1 批前向末", "第 1 批反向中", "第 2 批前向末", "第 2 批反向中", "优化器更新"];
    const baseline = [1304, 1679, 1697, 1865, 1940, 1615];
    const format = value => (value / 100).toFixed(2) + " GiB";
    const rows = names.map(name => {
      const row = document.createElement("div");
      const label = document.createElement("span");
      const bar = document.createElement("span");
      const fill = document.createElement("i");
      const value = document.createElement("span");
      label.textContent = name;
      bar.className = "step-bar";
      bar.setAttribute("aria-hidden", "true");
      bar.append(fill);
      row.append(label, bar, value);
      root.querySelector(".step-phases").append(row);
      return { row, fill, value };
    });
    function update() {
      const values = baseline.slice();
      values[4] -= slider.valueAsNumber;
      amount.textContent = format(slider.valueAsNumber);
      slider.setAttribute("aria-valuetext", amount.textContent);
      const peak = Math.max(...values);
      const highest = names.filter((_, i) => values[i] === peak);
      rows.forEach(({ row, fill, value }, i) => {
        row.classList.toggle("peak", values[i] === peak);
        fill.style.width = values[i] / 2000 * 100 + "%";
        value.textContent = format(values[i]);
      });
      result.textContent = highest.join("和") + (highest.length > 1 ? "并列最高" : "最高") +
        "，峰值 " + format(peak) + "，下降 " + format(Math.max(...baseline) - peak) + "。";
    }
    slider.addEventListener("input", update);
    update();
  }

  const demos = { "weight-trace": weightTrace, "token-avg": tokenMean, "peak-mem": memoryPeak };
  for (const template of document.querySelectorAll("template[data-step-figure]")) {
    const plate = document.getElementById(template.dataset.stepFigure);
    if (!plate) continue;
    const demo = template.content.querySelector(".step-demo");
    const details = template.content.querySelector("details");
    demos[demo.id](demo);
    details.open = plate.matches(":target") || !!plate.querySelector(":target");
    plate.before(template.content);
    details.append(plate);
  }
})();
