// Lookup layout and interactions adapted from artifacts/training-infra-knowledge.html.
// Content is generated from the current book by quick_lookup.py.
const $ = selector => document.querySelector(selector);
const byName = new Intl.Collator('zh-Hans-CN-u-co-pinyin', {numeric:true, sensitivity:'base'});
const normalize = text => text.normalize('NFKC').toLowerCase().replace(/[\s_‐‑‒–—-]+/g, '');
function link(label, href) {
  const anchor = document.createElement('a');
  anchor.textContent = label;
  anchor.href = href;
  return anchor;
}
function initialOf(name) {
  const first = name.match(/[\p{Letter}\p{Number}]/u)?.[0] || '0';
  if (/^[a-z0-9]$/i.test(first)) return first.toUpperCase();
  const boundaries = [...'阿八嚓大额发噶哈机喀垃妈拿哦啪期然撒塌挖昔压匝'];
  const letters = [...'ABCDEFGHJKLMNOPQRSTWXYZ'];
  let initial = 'A';
  boundaries.forEach((boundary, i) => { if (byName.compare(first, boundary) >= 0) initial = letters[i]; });
  return initial;
}
const modelIndex = quickData.models;
const points = quickData.points.map(point => {
  const models = modelIndex.filter(group => group.ids.includes(point.id))
    .flatMap(group => [group.series, group.aliases, ...group.models]);
  return {...point, models, initial:initialOf(point.name),
    text:normalize([point.name, point.aliases, ...models, point.title, point.searchText].join(' '))};
});
const pointById = new Map(points.map(point => [point.id, point]));
const pointByUrl = new Map(points.map(point => [decodeURIComponent(point.url), point]));
const readingStorageKey = "atlas-last-reading:" + new URL(".", location.href).pathname;
try {
  const previous = new URLSearchParams(location.search).get('from') || sessionStorage.getItem(readingStorageKey);
  const chapters = new Set(['contents.html', 'faq.html', ...points.map(point => point.url.split('#')[0])]);
  if (previous && chapters.has(previous.split('#')[0])) $('#nav-study').href = previous;
} catch {}
const terms = quickData.terms.map(term => {
  const point = pointById.get(term.target);
  return {...point, ...term, text:normalize([term.name, term.aliases, term.summary].join(' '))};
});
const initials = ['0–C','D–F','G–I','J–L','M–O','P–R','S–U','V–Z'];
const indexOrder = [...points];
const dimensions = [
  {id:'topic', label:'专题', groups:[...new Set(indexOrder.map(item => item.topic))]},
  {id:'task', label:'用途', groups:[...new Set(indexOrder.map(item => item.task))]},
  {id:'name', label:'名称', groups:initials}
];
function groupFor(item, dimension) {
  if (dimension.id !== 'name') return item[dimension.id];
  return initials.find(range => item.initial <= range.at(-1));
}
const opReference = $('#op-reference');
const opPanels = [...opReference.querySelectorAll('[data-op-panel]')];
const opGroups = [...opReference.querySelectorAll('[data-op-group]')];
const flopGuide = {
  id:'flops-guide', name:'常见算子计算量', title:'如何查询各算子的前向与反向计算量？',
  aliases:'算子计算量 | FLOPs | 算子 FLOPs | 常见算子的计算量 | FLOP count | 计算量速查',
  summary:'按算子对照前向、反向、形状与计数边界。', href:'#quick/flops'
};
flopGuide.text = normalize([flopGuide.name, flopGuide.aliases, flopGuide.summary].join(' '));
const flopRows = opPanels.flatMap(panel => {
  const group = panel.dataset.opPanel;
  const headers = [...panel.querySelectorAll('thead th')];
  return [...panel.querySelectorAll('tbody tr')].map(row => {
    const [label, forward, backward, note] = row.cells;
    for (const cell of [forward, backward, note]) cell.dataset.label = headers[cell.cellIndex].textContent;
    const names = [label.textContent, ...label.textContent.split(/\s*[·/]\s*/), ...row.dataset.aliases.split(',')];
    const aliases = names.flatMap(name => [name, name + ' FLOPs', name + ' 计算量']).join(' | ');
    const name = label.textContent + ' · 计算量';
    return {id:row.id, name, aliases, title:name, summary:forward.textContent,
      href:'#quick/flops/' + group + '/' + row.id,
      text:normalize([name, aliases, '前向 反向 复杂度 开销', forward.textContent, backward.textContent, note.textContent].join(' '))};
  });
});
function renderFlopGuide() {
  const [, , requested, id] = location.hash.split('/');
  const group = opGroups.some(a => a.dataset.opGroup === requested) ? requested : opPanels[0].dataset.opPanel;
  for (const link of opGroups) {
    if (link.dataset.opGroup === group) link.setAttribute('aria-current', 'page');
    else link.removeAttribute('aria-current');
  }
  for (const panel of opPanels) panel.hidden = group !== 'all' && panel.dataset.opPanel !== group;
  opReference.querySelector('.op-hit')?.classList.remove('op-hit');
  const row = id && document.getElementById(id);
  if (row && row.closest('#op-reference [data-op-panel]:not([hidden])') && row.matches('tbody tr')) row.classList.add('op-hit');
  const visibleCount = opPanels.filter(panel => !panel.hidden).reduce((sum,panel) => sum + panel.querySelector('tbody').rows.length, 0);
  $('#quick-count').textContent = visibleCount + ' / ' + flopRows.length + ' 条算子公式';
}

const lookup = new Map([...points, ...terms, flopGuide, ...flopRows].map(item => [item.id, item]));
const domainTopics = quickData.domains;
const domainOf = new Map(Object.entries(domainTopics).flatMap(([domain, topics]) =>
  topics.map(topic => [topic, domain])
));
const viewButtons = [...document.querySelectorAll('#quick-views [data-view]')];
const viewNames = new Map(viewButtons.map(button => [button.dataset.view, button.textContent]));
let activeView = 'all';
let detailId = '';
let sorted = 0;
let searchPage = 0;
const pageSize = 24;
function viewHash(view) {
  return view === 'all' ? '#quick' : '#quick/' + view;
}
function itemHash(view, id) {
  return '#quick/' + view + '/' + id;
}
function resolveView(key) {
  if (viewNames.has(key)) return key;
  // Keep bookmarks from the individual topic, task and alphabetical filters usable.
  const legacy = /^(topic|task|name)-\d+$/.exec(key || '');
  return legacy ? legacy[1] : 'all';
}
$('#quick-views').addEventListener('click', event => {
  const button = event.target.closest('button[data-view]');
  if (!button) return;
  const view = button.dataset.view;
  $('#search').value = '';
  searchPage = 0;
  const hash = viewHash(view === activeView ? 'all' : view);
  if (location.hash === hash) route();
  else location.hash = hash;
});

const preview = $('#card-preview');
let previewTimer;
let dismissTimer;
let previewAnchor;
function dismissPreview() {
  clearTimeout(previewTimer);
  clearTimeout(dismissTimer);
  previewAnchor?.removeAttribute('aria-describedby');
  previewAnchor = null;
  preview.hidden = true;
}
function queuePreview(anchor) {
  clearTimeout(dismissTimer);
  if (anchor === previewAnchor) return;
  dismissPreview();
  previewAnchor = anchor;
  previewTimer = setTimeout(() => {
    const item = lookup.get(anchor.dataset.item);
    const heading = document.createElement('strong');
    heading.textContent = item.title;
    const answer = document.createElement('span');
    answer.textContent = item.summary;
    preview.replaceChildren(heading, answer);
    preview.hidden = false;
    const bounds = anchor.getBoundingClientRect();
    const {width, height} = preview.getBoundingClientRect();
    const x = Math.max(8, Math.min(bounds.left, document.documentElement.clientWidth - width - 8));
    const top = bounds.bottom + 4;
    const y = top + height <= innerHeight - 8 ? top : Math.max(8, bounds.top - height - 4);
    preview.style.left = x + 'px';
    preview.style.top = y + 'px';
    anchor.setAttribute('aria-describedby', preview.id);
  }, 500);
}
function leavePreview() {
  if (preview.hidden) dismissPreview();
  else dismissTimer = setTimeout(dismissPreview, 130);
}
preview.addEventListener('pointerenter', () => clearTimeout(dismissTimer));
preview.addEventListener('pointerleave', leavePreview);
window.addEventListener('scroll', dismissPreview, {passive:true, capture:true});
window.addEventListener('resize', dismissPreview);
document.addEventListener('keydown', event => { if (event.key === 'Escape') dismissPreview(); });

function resultCard(item, modelKey) {
  const anchor = link('', item.href || itemHash(activeView, item.id) + (modelKey ? '/' + encodeURIComponent(modelKey) : ''));
  anchor.className = 'result-item';
  anchor.dataset.item = item.id;
  if (item.id === detailId && (!modelKey || anchor.hash === location.hash)) anchor.setAttribute('aria-current', 'true');
  const title = document.createElement('strong');
  title.textContent = item.name;
  const summary = document.createElement('small');
  summary.textContent = item.brief || item.summary;
  anchor.append(title, summary);
  return anchor;
}
const results = $('#results');
results.addEventListener('pointerover', event => {
  const anchor = event.target.closest('.result-item');
  if (anchor && event.pointerType !== 'touch') queuePreview(anchor);
});
results.addEventListener('pointerout', event => {
  const anchor = event.target.closest('.result-item');
  if (anchor && !anchor.contains(event.relatedTarget)) leavePreview();
});
results.addEventListener('focusin', event => {
  if (event.target.matches('.result-item:focus-visible')) queuePreview(event.target);
});
results.addEventListener('focusout', dismissPreview);
results.addEventListener('click', dismissPreview);

function resultSection(name, items, searching, modelGroup) {
  const section = document.createElement('section');
  section.className = modelGroup ? 'model-row' : 'quick-section';
  const header = document.createElement('div');
  header.className = 'result-head';
  const heading = document.createElement(modelGroup ? 'h3' : 'h2');
  heading.textContent = name;
  header.append(heading);
  if (!searching) {
    const count = document.createElement('span');
    count.textContent = items.length + ' 项';
    header.append(count);
  }
  const grid = document.createElement('div');
  grid.className = 'card-grid';
  grid.append(...items.map(item => resultCard(item, modelGroup?.models[0])));
  section.append(header, grid);
  return section;
}
function browseGroups(view) {
  if (view === 'series') {
    return modelIndex.map(group => [group.models.join(' / '), group.ids.map(id => lookup.get(id)), group]);
  }
  if (view === 'common') {
    return Object.keys(domainTopics).map(domain =>
      [viewNames.get(domain), terms.filter(term => domainOf.get(term.topic) === domain)]);
  }
  const dimension = dimensions.find(item => item.id === view) || dimensions[0];
  const names = domainTopics[view] || dimension.groups;
  return names.map(name => [name, indexOrder.filter(item => groupFor(item, dimension) === name)]);
}
function searchItems(words, order) {
  const items = [...terms, ...points, flopGuide, ...flopRows].filter(item => words.every(word => item.text.includes(word)));
  const rank = item => {
    const names = [item.name, ...item.aliases.split(' | ')].map(normalize);
    const phrase = words.join('');
    if (names[0] === phrase || normalize(item.name.split(/\s+/)[0]) === phrase) return -1;
    if (names.includes(phrase)) return 0;
    if (names.some(name => words.every(word => name.includes(word)))) return 1;
    const models = (item.models || []).map(normalize);
    if (words.every(word => [...names, ...models].some(label => label.includes(word)))) {
      return words.some(word => names.includes(word)) ? 1 : 2;
    }
    return 3;
  };
  return items.sort((a,b) => rank(a) - rank(b) || order * byName.compare(a.name, b.name));
}
function renderDetail() {
  const detail = $('#quick-detail');
  const item = lookup.get(detailId);
  detail.replaceChildren();
  detail.hidden = !item;
  if (!item) return;
  const heading = document.createElement('div');
  heading.className = 'detail-heading';
  const title = document.createElement('h2');
  title.id = 'detail-name';
  title.tabIndex = -1;
  title.textContent = item.title;
  heading.append(title, link('返回卡片', viewHash(activeView)));
  detail.append(heading);
  if (item.id.startsWith('g')) {
    const definition = document.createElement('p');
    definition.className = 'definition';
    definition.textContent = [item.name, item.aliases, item.summary].filter(Boolean).join(' · ');
    detail.append(definition);
  }
  const body = document.createElement('div');
  body.className = 'body';
  body.innerHTML = item.html;
  for (const anchor of body.querySelectorAll('a[href]')) {
    if (anchor.hasAttribute('data-reader-link')) continue;
    let related = pointById.get(anchor.dataset.related);
    try { related ||= pointByUrl.get(decodeURIComponent(anchor.getAttribute('href'))); } catch {}
    if (!related) continue;
    let view = activeView === 'common' || domainTopics[activeView] ? domainOf.get(related.topic) : activeView;
    if (view === 'series' && !related.models.length) view = domainOf.get(related.topic);
    anchor.href = itemHash(view, related.id);
    if (view === 'series') {
      const groups = modelIndex.filter(group => group.ids.includes(related.id));
      const currentModel = decodeURIComponent(location.hash.split('/')[3] || '');
      const group = groups.find(group => group.models[0] === currentModel) || groups[0];
      anchor.href += '/' + encodeURIComponent(group.models[0]);
    }
  }
  const source = document.createElement('p');
  source.className = 'term-secondary';
  source.append(link('阅读完整章节 →', item.url));
  body.append(source);
  detail.append(body);
}
function renderQuick() {
  dismissPreview();
  for (const button of viewButtons) {
    button.setAttribute('aria-pressed', String(button.dataset.view === activeView));
  }
  const words = $('#search').value.trim().split(/\s+/).map(normalize).filter(Boolean);
  const showingFlops = activeView === 'flops';
  opReference.hidden = !showingFlops;
  results.hidden = showingFlops;
  $('#order').hidden = showingFlops;
  if (showingFlops) {
    $('#quick-detail').hidden = true;
    $('#search-pages').hidden = true;
    renderFlopGuide();
    return;
  }
  const searching = words.length > 0;
  const order = sorted || (activeView === 'name' ? 1 : 0);
  $('#order').textContent = order === 1 ? '名称 ↑' : order === -1 ? '名称 ↓' : '名称排序';
  let groups, count, pages = 1;
  if (searching) {
    const items = searchItems(words, order);
    count = items.length;
    pages = Math.max(1, Math.ceil(count / pageSize));
    searchPage = Math.min(searchPage, pages - 1);
    groups = [['搜索结果', items.slice(searchPage * pageSize, (searchPage + 1) * pageSize)]];
  } else {
    groups = browseGroups(activeView).filter(([,items]) => items.length);
    count = new Set(groups.flatMap(([,items]) => items.map(item => item.id))).size;
    if (order) {
      for (const [,items] of groups) items.sort((a,b) => order * byName.compare(a.name, b.name));
    }
  }
  const caption = searching ? '搜索结果' : activeView === 'all' ? '全部 · 按专题' : viewNames.get(activeView);
  $('#quick-count').textContent = caption + ' · ' + count + ' 项';
  $('#search-pages').hidden = pages === 1;
  $('#page-count').textContent = (searchPage + 1) + ' / ' + pages;
  $('#back-page').disabled = searchPage === 0;
  $('#next-page').disabled = searchPage === pages - 1;
  const content = document.createDocumentFragment();
  const seriesSections = new Map();
  for (const [name, items, modelGroup] of groups) {
    let parent = content;
    if (modelGroup) {
      if (!seriesSections.has(modelGroup.series)) {
        const section = document.createElement('section');
        section.className = 'model-series';
        const heading = document.createElement('h2');
        heading.textContent = modelGroup.series;
        section.append(heading);
        content.append(section);
        seriesSections.set(modelGroup.series, section);
      }
      parent = seriesSections.get(modelGroup.series);
    }
    parent.append(resultSection(name, items, searching, modelGroup));
  }
  results.replaceChildren(content);
  if (searching && !count) results.querySelector('.card-grid').textContent = '没有匹配结果';
  renderDetail();
}
$('#order').addEventListener('click', () => {
  const ascending = sorted === 1 || (!sorted && activeView === 'name');
  sorted = ascending ? -1 : 1;
  renderQuick();
});
$('#search').addEventListener('input', () => {
  if (activeView !== 'all' || detailId) history.replaceState(null, '', '#quick');
  activeView = 'all';
  detailId = '';
  searchPage = 0;
  renderQuick();
});
$('#search').addEventListener('keydown', event => {
  if (event.key === 'Enter' && !event.isComposing) $('#results a')?.click();
});
$('#back-page').addEventListener('click', () => { searchPage--; renderQuick(); });
$('#next-page').addEventListener('click', () => { searchPage++; renderQuick(); });


function route(scroll = true) {
  const [, key, requestedId] = location.hash.split('/');
  const id = quickData.redirects[requestedId] ?? requestedId;
  const previousDetail = !$('#quick-detail').hidden ? detailId : '';
  const previousView = activeView;
  const previousCard = previousDetail && results.querySelector('.result-item[aria-current]')?.hash;
  activeView = resolveView(key);
  if (activeView !== previousView) {
    $('#search').value = '';
    searchPage = 0;
  }
  detailId = activeView !== 'flops' && lookup.get(id)?.html ? id : '';
  renderQuick();
  if (activeView === 'flops' && opReference.querySelector('.op-hit')) {
    const row = opReference.querySelector('.op-hit');
    row.focus({preventScroll:true});
    row.scrollIntoView({block:'center'});
  } else if (detailId) {
    $('#detail-name').focus({preventScroll:true});
    $('#quick-detail').scrollIntoView({block:'start'});
  } else if (scroll) {
    const origin = previousDetail && previousView === activeView
      ? [...results.querySelectorAll('.result-item')].find(a => a.hash === previousCard)
        || results.querySelector('[data-item="' + previousDetail + '"]') : null;
    if (origin) {
      origin.scrollIntoView({block:'center'});
      origin.focus({preventScroll:true});
    } else window.scrollTo(0, 0);
  }
}
// Figure references scroll inside the current card without replacing its route.
$('#quick-detail').addEventListener('click', event => {
  const anchor = event.target.closest('a[href^="#"]');
  if (!anchor || anchor.hash.startsWith('#quick')) return;
  let id;
  try { id = decodeURIComponent(anchor.hash.slice(1)); } catch { return; }
  const target = document.getElementById(id);
  if (target && $('#quick-detail').contains(target)) {
    event.preventDefault();
    target.scrollIntoView({block:'start'});
  }
});
document.addEventListener('keydown', event => {
  if (event.key === '/' && !event.ctrlKey && !event.metaKey && !event.altKey &&
      !event.target.closest('input,textarea,select,[contenteditable="true"]')) {
    event.preventDefault();
    $('#search').focus();
  }
});
window.addEventListener('hashchange', () => route());
route(false);
