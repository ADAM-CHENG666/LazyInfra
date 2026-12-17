(() => {
  const lab = document.querySelector("#parallel-lab");
  const inputs = Array.from(lab.querySelectorAll(".pl-inputs select"));
  const group = lab.querySelector("#pl-group");
  const presets = {dense: [2, 2, 1, 1, 32, 1], a: [4, 2, 1, 1, 16, 1], b: [1, 2, 1, 4, 16, 1]};
  const buttons = lab.querySelectorAll("[data-layout]");
  const roles = {
    tp: "同一层的张量分片",
    pp: "按阶段传递激活与梯度",
    cp: "同一批序列的上下文分片",
    dp: "读不同输入的普通层副本",
    ep: "在同一专家组内派发 token"
  };
  let focusRank = 0;
  for (const input of inputs) {
    const values = input.name === "gbs" ? [8, 16, 32, 64] : [1, 2, 4, 8];
    for (const n of values) input.add(new Option(n, n));
  }

  // Consecutive time slots run one microbatch apart. The backward half is symmetric.
  function schedule(stages, microbatches) {
    const slots = microbatches + stages - 1;
    const chart = lab.querySelector("#pl-schedule");
    const idle = ((stages - 1) / slots * 100).toFixed(2);
    lab.querySelector("#pl-idle").textContent = `${slots} 时隙 · 空闲 ${idle}%`;
    chart.setAttribute("aria-label", `${stages} 段，${microbatches} 个微批，空闲 ${idle}%`);
    chart.replaceChildren();
    for (let stage = 0; stage < stages; stage++) {
      const label = document.createElement("span");
      label.textContent = "段 " + stage;
      const lane = document.createElement("div");
      lane.style.gridTemplateColumns = `repeat(${slots}, 1fr)`;
      for (let i = 0; i < microbatches; i++) {
        const cell = document.createElement("span");
        cell.style.gridColumn = stage + i + 1;
        cell.title = `段 ${stage} · 微批 ${i + 1} · 时隙 ${stage + i + 1}`;
        if (slots <= 8) cell.textContent = i + 1;
        lane.append(cell);
      }
      chart.append(label, lane);
    }
  }

  function draw() {
    const values = inputs.map(input => Number(input.value));
    const [tp, pp, cp, ep, gbs, mbs] = values;
    for (const button of buttons) {
      const active = presets[button.dataset.layout].every((v, i) => v === values[i]);
      button.setAttribute("aria-pressed", String(active));
    }
    const dp = 8 / (tp * cp * pp);
    const m = gbs / (dp * mbs);
    let warning = "";
    if (!Number.isInteger(dp)) warning = `一个副本需要 ${tp*cp*pp} 卡，超过 8 卡。请降低 TP、PP 或 CP。`;
    else if (cp > 1 && ep > 1) warning = "本例不模拟 CP 与 EP 同时大于 1，请将其中一项调回 1。";
    else if (dp % ep) warning = `此模型的 EP 需整除普通 DP（${dp}），请降低 EP。`;
    else if (!Number.isInteger(m)) warning = `DP × MBS = ${dp * mbs}，不能整分 GBS ${gbs}。固定 GBS 时请减小 MBS。`;

    const counts = lab.querySelector("#pl-counts");
    counts.textContent = warning || `普通 DP = ${dp}　·　每副本 ${m} 个微批　·　${dp} × ${mbs} × ${m} = ${gbs} 条`;
    lab.querySelector("#pl-valid").hidden = Boolean(warning);
    if (warning) return;
    const coords = Array.from({length: 8}, (_, r) => ({
      tp: r % tp,
      cp: Math.floor(r / tp) % cp,
      dp: Math.floor(r / (tp * cp)) % dp,
      pp: Math.floor(r / (tp * cp * dp))
    }));
    const ref = coords[focusRank];
    const axis = group.value;
    const members = [];
    coords.forEach((pos, r) => {
      // The simplified EP groups partition the DP axis into consecutive chunks.
      const shared = axis === "ep" ?
        pos.tp === ref.tp && pos.pp === ref.pp && pos.cp === ref.cp &&
          Math.floor(pos.dp / ep) === Math.floor(ref.dp / ep) :
        Object.keys(pos).every(key => key === axis || pos[key] === ref[key]);
      if (shared) members.push(r);
      const card = cards[r];
      card.classList.toggle("pl-peer", shared);
      card.setAttribute("aria-pressed", String(r === focusRank));
      card.lastChild.textContent = `P${pos.pp} D${pos.dp} T${pos.tp} C${pos.cp}`;
    });
    const role = members.length === 1 ? "本维度无跨卡交换" : roles[axis];
    lab.querySelector("#pl-members").textContent =
      `卡 ${focusRank} 的 ${axis.toUpperCase()} 组　{ ${members.join(", ")} }　·　${role}`;
    schedule(pp, m);
  }

  const cards = Array.from({length: 8}, (_, r) => {
    const card = document.createElement("button");
    card.type = "button";
    card.append("卡 " + r, document.createElement("small"));
    card.addEventListener("click", () => { focusRank = r; draw(); });
    lab.querySelector("#pl-cards").append(card);
    return card;
  });
  function applyPreset(key) {
    inputs.forEach((input, i) => { input.value = presets[key][i]; });
    group.value = key === "b" ? "ep" : "tp";
    focusRank = 0;
    draw();
  }
  buttons.forEach(button => button.addEventListener("click", () => applyPreset(button.dataset.layout)));
  lab.addEventListener("change", draw);
  applyPreset("dense");
  lab.hidden = false;
})();
