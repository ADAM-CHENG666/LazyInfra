// Each lane keeps its own bin edges. In E, rank 0 starts 124 µs after rank 1.
for (const [key, data] of Object.entries(h800Plots)) {
  const marker = document.getElementById('h800-plot-' + key.toLowerCase());
  if (!marker) continue;
  const host = key === 'C';
  const lanes = Object.entries(data);
  const end = Math.max(...lanes.map(([, rows]) => rows.at(-1)[1]));
  const scale = host ? 350 : 100;
  const unit = host ? '步时 / ms' : 'GPU busy / %';
  const chart = document.createElement('figure');
  chart.className = 'h800-plot';
  chart.setAttribute('aria-label', key + ' 题 ' + unit);
  chart.innerHTML = '<div class="h800-head"></div><div class="h800-grid"></div>' +
    '<input type="range" min="0"><output aria-live="polite"></output>';
  chart.querySelector('.h800-head').textContent = unit + '　纵轴 0–' + scale;
  const grid = chart.querySelector('.h800-grid');
  const slider = chart.querySelector('input');
  slider.setAttribute('aria-label', key + (host ? ' 题选择训练步' : ' 题选择采样时刻'));
  const output = chart.querySelector('output');
  const times = [...new Set(lanes.flatMap(([, rows]) => rows.map(r => r[0])))].sort((a,b) => a-b);
  slider.max = times.length - 1;
  slider.value = 0;
  const x = t => 1000 * t / end;
  for (const [name, rows] of lanes) {
    const label = document.createElement('span');
    label.textContent = name;
    const plot = document.createElement('div');
    plot.className = 'h800-lane';
    const bars = rows.map(([a,b,v]) => {
      const gap = host ? 5 : 0;
      return 'M' + (x(a)+gap) + ' 100V' + (100-v/scale*100) + 'H' + (x(b)-gap) + 'V100Z';
    }).join('');
    plot.innerHTML = '<svg viewBox="0 0 1000 100" preserveAspectRatio="none" aria-hidden="true">' +
      '<rect x="' + x(rows[0][0]) + '" width="' + (x(rows.at(-1)[1])-x(rows[0][0])) +
      '" height="100" fill="currentColor" opacity=".08"/><path d="' + bars + '"/></svg>';
    grid.append(label, plot);
  }
  const axis = document.createElement('div');
  axis.className = 'h800-axis';
  const ticks = host ? [1, 3, 6, 9, 12] : [0, end/4, end/2, 3*end/4, end];
  for (const tick of ticks) {
    const label = document.createElement('span');
    label.style.left = x(host ? tick - .5 : tick)/10 + '%';
    label.textContent = host ? tick : Number(tick.toFixed(2));
    axis.append(label);
  }
  const caption = document.createElement('span');
  caption.textContent = host ? '步号' : 'ms';
  grid.append(caption, axis);

  function show() {
    const t = times[slider.valueAsNumber];
    grid.style.setProperty('--cursor', x(host ? t + .5 : t)/10 + '%');
    const readings = lanes.map(([name, rows]) => {
      const row = rows.find(([a,b]) => a <= t && t < b);
      if (!row) return name + '　采样窗外';
      const [a,b,v,detail] = row;
      if (host) return name + '　第 ' + b + ' 步　' + v.toFixed(3) + ' ms，前向 ' + detail.toFixed(3) + ' ms';
      return name + '　' + a.toFixed(3) + '–' + b.toFixed(3) + ' ms　' + v.toFixed(1) + '%，启动 ' + detail + ' 个 kernel';
    });
    output.textContent = readings.join('\n');
    slider.setAttribute('aria-valuetext', readings.join('，'));
  }
  slider.addEventListener('input', show);
  function inspect(event) {
    const bounds = axis.getBoundingClientRect();
    const t = (event.clientX - bounds.left) / bounds.width * end;
    if (t < 0 || t > end) return;
    slider.value = times.findLastIndex(start => start <= t);
    show();
  }
  grid.addEventListener('pointerdown', inspect);
  grid.addEventListener('pointermove', inspect);
  marker.after(chart);
  show();
}
