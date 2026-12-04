'use strict';

const assets = 'assets/';

function element(tag, attributes = {}, ...children) {
  const node = document.createElement(tag);
  for (const [name, value] of Object.entries(attributes)) {
    node.setAttribute(name, value);
  }
  node.append(...children);
  return node;
}

function selectControl(label, options, onChange) {
  const select = element('select', { 'aria-label': label });
  for (const [value, text] of options) {
    select.append(element('option', { value }, text));
  }
  select.addEventListener('change', () => onChange(select.value));
  return [element('label', { class: 'control-label' }, label, ' ', select), select];
}

function markerToggle(label, target) {
  const input = element('input', { type: 'checkbox', checked: '' });
  input.addEventListener('change', () => target.classList.toggle('hide-marks', !input.checked));
  return element('label', { class: 'check' }, input, label);
}

function makeTable(caption, headings, rows, className) {
  const columns = headings.map(text => element('th', { scope: 'col' }, text));
  const head = element('thead', { role: 'rowgroup' }, element('tr', { role: 'row' }, ...columns));
  const body = element('tbody', { role: 'rowgroup' });
  for (const row of rows) {
    const isSummary = row && typeof row === 'object' && !Array.isArray(row) && row.isSummary;
    const items = Array.isArray(row) ? row : row.cells;
    const [label, ...values] = items;
    const cells = values.map((value, index) => element('td', { role: 'cell', 'data-column': headings[index + 1] }, value));
    const tr = element('tr', isSummary ? { role: 'row', class: 'summary-row' } : { role: 'row' },
      element('th', { scope: 'row', role: 'rowheader' }, label), ...cells);
    body.append(tr);
  }
  const table = element('table', { class: className, role: 'table' }, element('caption', {}, caption), head, body);
  const wrapper = element('div', { class: 'table-scroll', role: 'region', 'aria-label': caption, tabindex: '0' }, table);
  return { wrapper, columns };
}

function makeScreen(frame, { predictions = [], points = [], stepLink } = {}) {
  const path = assets + frame.image;
  const img = element('img', { src: path, width: frame.width, height: frame.height, alt: frame.alt, loading: 'lazy' });
  const link = stepLink ? element('a', { href: stepLink }, img)
    : element('a', { href: path, target: '_blank', rel: 'noopener' }, img);
  const overlay = element('div', { class: 'overlay', 'aria-hidden': 'true' });
  for (const [regions, className] of [[frame.regions, 'box'], [predictions, 'box prediction']]) {
    for (const region of regions) {
      const [x1, y1, x2, y2] = region.box;
      const shape = element('span', { class: className });
      shape.style.cssText = `left:${x1 / 10}%;top:${y1 / 10}%;width:${(x2 - x1) / 10}%;height:${(y2 - y1) / 10}%`;
      overlay.append(shape);
    }
  }
  for (const { point: [x, y], accepted, sign } of points) {
    const shape = element('span', { class: accepted ? 'point accepted' : 'point' }, sign);
    shape.style.cssText = `left:${x / 10}%;top:${y / 10}%`;
    overlay.append(shape);
  }
  if (frame.regions.length) {
    const descriptions = frame.regions.map(region => region.translation || region.label);
    link.setAttribute('aria-label', `${frame.alt} Marked regions: ${descriptions.join(', ')}. ${stepLink ? 'Inspect recorded step.' : 'Open screenshot.'}`);
  }
  const screen = element('div', { class: 'screen' }, link, overlay);
  screen.style.setProperty('--aspect', frame.width / frame.height);
  return screen;
}

function originalGoal({ originalGoal: text, originalGoalEnglish: translation }) {
  return element('details', { class: 'details', open: '' },
    element('summary', {}, 'Task instruction'),
    element('p', { lang: 'zh-Hans', class: 'original-text' }, text),
    element('p', { lang: 'en', class: 'translation' }, translation));
}

function screenLabels(entries) {
  return element('dl', { class: 'screen-labels' }, ...entries.map(([text, translation]) =>
    element('div', {}, element('dt', { lang: 'zh-Hans' }, text),
      element('dd', { lang: 'en', class: 'translation' }, translation))));
}

function setCaseLink(id) {
  const hash = `#${id}`;
  if (location.hash !== hash) history.pushState(null, '', hash);
}

function scrollToCaseLink() {
  document.getElementById(location.hash.slice(1))?.scrollIntoView();
}

const previousCaseLinks = new Map([
  ['#cases', '#featured-case'],
  ['#case=product-binding', '#comparison-step-130'],
  ['#case=child-seat', '#dataset-V3TWOAPP_C2S1G4T5__C2S1G2T2-step-6']
]);
function restoreCaseLink() {
  const current = previousCaseLinks.get(location.hash);
  if (current) {
    history.replaceState(history.state, '', current);
    requestAnimationFrame(scrollToCaseLink);
  }
}
window.addEventListener('hashchange', restoreCaseLink);
restoreCaseLink();

function followCaseLinks(activate) {
  const follow = () => {
    if (activate(location.hash.slice(1))) requestAnimationFrame(scrollToCaseLink);
  };
  window.addEventListener('hashchange', follow);
  follow();
}

function featuredCase(target, comparison) {
  const figures = comparison.states.map(frame => {
    const href = `#comparison-step-${frame.step}`;
    const points = (frame.actions || []).map((action, index) => ({ ...action, sign: String(index + 1) }));
    return element('figure', {},
      element('div', { class: 'sample-image' }, makeScreen(frame, { points, predictions: frame.predictions, stepLink: href })),
      element('figcaption', {},
        element('strong', {}, element('a', { href }, `Step ${frame.step} · ${frame.title}`)), ' ', frame.preview));
  });
  target.append(element('div', { class: 'sample-grid featured-grid' }, ...figures));
}

function datasetExamples(target, datasets) {
  const panel = element('div');
  const [label, choice] = selectControl('Task', datasets.map(task => [task.id, task.title]), id => {
    render(datasets.find(task => task.id === id));
    setCaseLink(`dataset-${id}`);
  });
  target.append(element('div', { class: 'controls' }, label, markerToggle('Show evidence regions', panel)), panel);

  function render(task) {
    choice.value = task.id;
    panel.id = `dataset-${task.id}`;
    const figures = task.states.map(frame => {
      const id = `${panel.id}-step-${frame.step}`;
      return element('figure', { id }, element('div', { class: 'sample-image' }, makeScreen(frame)),
        element('figcaption', {}, element('strong', {}, element('a', { href: `#${id}` }, `Step ${frame.step} · ${frame.title}`)),
          element('p', {}, frame.detail), screenLabels(frame.screenLabels)));
    });
    const grid = element('div', { class: 'sample-grid' }, ...figures);
    grid.style.setProperty('--columns', figures.length);
    panel.replaceChildren(element('p', {}, task.goal),
      element('p', { class: 'source' }, 'Task ', element('a', { href: `#${panel.id}` }, element('code', {}, task.id)), ` · ${task.size} recorded steps`),
      grid, element('p', { class: 'note' }, task.note), originalGoal(task));
  }

  render(datasets[0]);
  followCaseLinks(id => {
    const task = datasets.find(item => id === `dataset-${item.id}` || item.states.some(frame => id === `dataset-${item.id}-step-${frame.step}`));
    if (task && task.id !== choice.value) render(task);
    return Boolean(task);
  });
}

function caseComparison(target, comparison) {
  const panel = element('div');
  const status = element('p', { class: 'sr-only', 'aria-live': 'polite' });
  const choices = comparison.states.map((frame, index) => {
    const button = element('button', { type: 'button', 'aria-pressed': 'false' }, `${frame.step} · ${frame.title}`);
    button.addEventListener('click', () => {
      render(index);
      setCaseLink(`comparison-step-${frame.step}`);
    });
    return button;
  });
  target.append(element('p', { class: 'source' }, 'Task ', element('code', {}, comparison.task), ' · Observed model trajectories'),
    element('div', { class: 'steps', role: 'group', 'aria-label': 'Recorded steps' }, ...choices),
    status, panel, originalGoal(comparison));

  function render(index) {
    choices.forEach((button, i) => button.setAttribute('aria-pressed', String(i === index)));
    const frame = comparison.states[index];
    panel.id = `comparison-step-${frame.step}`;
    const points = (frame.actions || []).map((action, i) => ({ ...action, sign: String(i + 1) }));
    const caption = element('figcaption', {}, 'JD · ', element('a', { href: `#${panel.id}` }, `Step ${frame.step}`), ' · Recorded screen crop');
    if (frame.predictions) {
      caption.append(element('p', { class: 'key' },
        element('span', {}, element('i', { 'aria-hidden': 'true' }), 'Product name'),
        element('span', { class: 'predicted' }, element('i', { 'aria-hidden': 'true' }), 'Predicted scent region')));
    }
    const figure = element('figure', { class: 'panel-figure' },
      makeScreen(frame, { points, predictions: frame.predictions }), caption);
    const observations = frame.records.map((items, i) => {
      const content = items.map(({ label, text, translation }) => {
        const observation = element('div', {}, element('p', {}, label));
        if (text) {
          observation.append(element('details', { open: '' }, element('summary', {}, 'Memory excerpt'),
            element('blockquote', {}, element('p', { lang: 'zh-Hans', class: 'original-text' }, text),
              element('p', { lang: 'en', class: 'translation' }, translation))));
        }
        return observation;
      });
      const card = element('article', { class: 'model-observation' }, element('h4', {}, comparison.models[i]));
      if (frame.actions) {
        const { accepted, label } = frame.actions[i];
        card.append(element('p', { class: accepted ? 'match' : 'miss' }, `${i + 1} · ${label} (${accepted ? 'accepted' : 'missed'})`));
      }
      card.append(...content);
      return card;
    });
    const title = element('h3', {}, frame.title);
    panel.replaceChildren(
      element('div', { class: 'case-layout' }, figure,
        element('div', { class: 'case-context' }, title, element('p', {}, frame.detail), screenLabels(frame.screenLabels))),
      element('div', { class: 'compared-models' }, ...observations));
    status.textContent = `Showing step ${frame.step}, ${frame.title}.`;
  }

  const swapRows = (comparison.attributeSwap || []).map(({ condition, facts, action, point }) => [condition, facts, action, point.join(', ')]);
  const { wrapper } = makeTable('Qwen3.8-27B at step 176 under counterfactual attribute reassignment', ['Memory input', 'Brand attribution', 'Predicted click', 'Point (0–1000)'], swapRows, 'step-table');
  target.append(element('details', { class: 'details', open: '' }, element('summary', {}, 'Counterfactual attribute reassignment at step 176'),
    element('p', {}, 'Holding the shopping goal, cart screenshot, and preceding actions fixed, exchanging which brand owns the unscented specification cleanly switches Qwen3.8-27B between the two cart checkboxes.'),
    wrapper, element('p', { class: 'note' }, 'Click coordinates are normalized to a 0–1000 full-screen scale.')));
  render(comparison.states.length - 1);
  followCaseLinks(id => {
    const index = comparison.states.findIndex(frame => id === `comparison-step-${frame.step}`);
    if (index >= 0 && panel.id !== id) render(index);
    return index >= 0;
  });
}

function warrantyCase(target, sample) {
  const figures = sample.states.map(frame => {
    const id = `warranty-step-${frame.step}`;
    return element('figure', { id }, element('div', { class: 'sample-image' }, makeScreen(frame)),
      element('figcaption', {},
        element('strong', {}, element('a', { href: `#${id}` }, `Step ${frame.step} · ${frame.title}`)),
        element('p', {}, frame.detail), screenLabels(frame.screenLabels),
        element('details', { class: 'details', open: '' }, element('summary', {}, frame.outputLabel),
          element('p', { lang: 'zh-Hans', class: 'original-text' }, frame.quote),
          element('p', { lang: 'en', class: 'translation' }, frame.translation))));
  });
  target.append(element('h3', {}, 'Long-horizon eviction: a recorded warranty disappears before checkout'),
    element('p', {}, 'Qwen3.8-27B accurately localizes and writes a five-year blanket warranty at step 12 on JD, but 186 steps across Douyin Mall and Pinduoduo evict that note from its 50-item memory buffer before step 198.'),
    element('p', { class: 'source' }, 'Task ', element('code', {}, sample.task), ` · ${sample.model} · Joint-output trajectory`),
    element('div', { class: 'sample-grid warranty-grid' }, ...figures), originalGoal(sample));
}

function candidates(model, referenceTranslations) {
  if (!model.candidates.length) return element('span', { class: 'note' });
  const items = model.candidates.map(({ text, translation, box, rawPoint }) => {
    const coordinates = box ? `[${box.join(', ')}]` : rawPoint ? `point [${rawPoint.join(', ')}] in processor pixels` : 'no region';
    const item = element('li', {}, element('span', { lang: translation ? 'zh-Hans' : 'en' }, text),
      ' ', element('code', { class: 'coordinates' }, coordinates));
    if (translation) item.append(element('span', { lang: 'en', class: 'translation' }, translation));
    return item;
  });
  const details = element('details', { open: '', class: 'evidence-output' },
    element('summary', {}, `Evidence output (${items.length})`), element('ul', {}, ...items));
  if (model.matchedFacts.length) {
    const matches = model.matchedFacts.map(fact => referenceTranslations.get(fact) || fact);
    details.append(element('p', { class: 'note' }, 'Matched references · ', matches.join(' · ')));
  }
  return details;
}

function screenFailureCases(target, failures) {
  const panel = element('div');
  const [label, choice] = selectControl('Screen', failures.map(sample => [sample.id, sample.title]), id => {
    render(failures.find(sample => sample.id === id));
    setCaseLink(`failure-${id}`);
  });
  target.append(element('div', { class: 'controls' }, label), panel);

  function render(sample) {
    choice.value = sample.id;
    panel.id = `failure-${sample.id}`;
    const visual = element('figure', { class: 'panel-figure' });
    const [overlayChoice] = selectControl('Screenshot overlay', [['reference', 'Reference only'],
      ...sample.models.map((model, index) => [index, model.name])], updateOverlay);
    const key = element('p', { class: 'key', 'aria-live': 'polite' });
    const referenceTranslations = new Map(sample.regions.map(region => [region.label, region.translation]));
    const { wrapper } = makeTable('Evidence matches are reported as matched references / annotated references on this step under unified point-and-box spatial matching.', ['Model', 'Action score', 'Evidence matches', 'Observation'],
      sample.models.map(model => [model.name,
        element('div', {}, element('span', { class: model.accepted ? 'match' : 'miss' }, model.accepted ? 'Accepted' : 'Missed'),
          element('div', { class: 'note' }, model.action)),
        `${model.matches} / ${sample.regions.length}`,
        element('div', {}, model.summary, candidates(model, referenceTranslations))]), 'failure-table');
    const notes = sample.note ? [element('p', { class: 'note' }, sample.note)] : [];
    panel.replaceChildren(element('p', {}, sample.intro),
      element('p', { class: 'source' }, 'Task ', element('code', {}, sample.task), ' · ', element('a', { href: `#${panel.id}` }, `Step ${sample.step}`)),
      element('div', { class: 'case-layout failure-layout' }, visual, element('div', { class: 'case-context' },
        element('p', {}, element('strong', {}, 'Reference action'), ` · ${sample.referenceAction}`),
        element('div', { class: 'controls' }, overlayChoice), key,
        screenLabels([...referenceTranslations, ...(sample.screenLabels || [])]), ...notes)), wrapper);
    updateOverlay('reference');

    function updateOverlay(value) {
      const model = value === 'reference' ? null : sample.models[Number(value)];
      const predictions = model ? model.candidates.filter(candidate => candidate.box) : [];
      const points = model?.point ? [{ point: model.point, accepted: model.accepted, sign: '•' }] : [];
      visual.replaceChildren(makeScreen(sample, { predictions, points }),
        element('figcaption', {}, `${sample.title} · Step ${sample.step}`));
      const legend = [element('span', {}, element('i', { 'aria-hidden': 'true' }), 'Reference region')];
      if (predictions.length) legend.push(element('span', { class: 'predicted' }, element('i', { 'aria-hidden': 'true' }), 'Predicted rectangle'));
      if (points.length) legend.push(element('span', { class: points[0].accepted ? 'click accepted' : 'click' }, element('i', { 'aria-hidden': 'true' }), 'Predicted click'));
      if (model && !predictions.length) {
        legend.push(element('span', {}, model.candidates.length ? 'Point or text-only evidence' : 'No evidence returned'));
      }
      key.replaceChildren(...legend);
    }
  }

  render(failures[0]);
  followCaseLinks(id => {
    const sample = failures.find(item => id === `failure-${item.id}`);
    if (sample && sample.id !== choice.value) render(sample);
    return Boolean(sample);
  });
}

function leaderboard(target, nativeTarget, data) {
  const body = element('div');
  const status = element('span', { class: 'note', 'aria-live': 'polite' });
  const [metricLabel, metric] = selectControl('Sort by', data.metrics.map(m => [m.key, m.label]), render);
  const families = [...new Set(data.models.map(m => m.family))].sort();
  const [familyLabel, family] = selectControl('Model family', [['all', 'All models'], ...families.map(name => [name, name])], render);
  target.append(element('h3', {}, 'Joint action, evidence grounding, and memory (14 models)'),
    element('div', { class: 'controls' }, metricLabel, familyLabel, status), body);

  function render() {
    const models = data.models.filter(m => family.value === 'all' || m.family === family.value)
      .sort((left, right) => right[metric.value] - left[metric.value] || left.name.localeCompare(right.name));
    const headings = ['Model', ...data.metrics.map(m => m.label)];
    const rows = models.map(m => [m.name, ...data.metrics.map(({ key }) => m[key].toFixed(2))]);
    const { wrapper, columns } = makeTable('Unified point-and-box joint evaluation across all 81 tasks (8,661 steps; percentages).', headings, rows, 'rank-table');
    const index = data.metrics.findIndex(m => m.key === metric.value) + 1;
    columns[index].classList.add('sorted');
    columns[index].setAttribute('aria-sort', 'descending');
    body.replaceChildren(wrapper);
    status.textContent = `${models.length} ${models.length === 1 ? 'checkpoint' : 'checkpoints'}`;
  }

  render();

  if (nativeTarget && data.nativeInterfaces) {
    const nativeRows = data.nativeInterfaces.map(item => [item.name, item.saa.toFixed(2), item.taa.toFixed(2), item.deltaSaa]);
    const { wrapper } = makeTable('Action-only native agent interfaces on the same 8,661 steps (Paper Table III right panel; percentages). ΔSAA compares native output against joint output on shared checkpoints.', ['Model and setting', 'SAA', 'TAA', 'ΔSAA (pp)'], nativeRows, 'rank-table compact-table');
    nativeTarget.append(element('details', { class: 'details', open: '' },
      element('summary', {}, 'Native action-only interfaces (Paper Table III)'), wrapper));
  }
}

function formatSigned(val) {
  return val > 0 ? `+${val.toFixed(1)}` : val < 0 ? `−${Math.abs(val).toFixed(1)}` : '0.0';
}

function memoryAndBindingTables(target, data) {
  const partARows = data.table5PartA.map((r, idx) => [
    r.policy,
    r.mar.toFixed(1),
    r.crr.toFixed(1),
    idx === 0 ? r.comp.toFixed(1) : `${r.comp.toFixed(1)} (${formatSigned(r.compDelta)})`,
    idx === 0 ? r.routine.toFixed(1) : `${r.routine.toFixed(1)} (${formatSigned(r.routineDelta)})`,
    r.terminal.toFixed(1),
    idx === 0 ? r.all.toFixed(1) : `${r.all.toFixed(1)} (${formatSigned(r.allDelta)})`
  ]);
  const { wrapper: partAWrapper } = makeTable(
    'Part A · End-to-end trajectory memory policies on Qwen3-VL-8B-Instruct across all 81 tasks (Paper Table V-A; %).',
    ['Policy', 'MAR', 'CRR', 'Comparative (71)', 'Routine UI (254)', 'Terminal (64)', 'All decisions (389)'],
    partARows,
    'rank-table'
  );

  const partBRows = data.table5PartB.map(r => ({
    isSummary: r.isSummary,
    cells: [
      r.model,
      ...r.comparative.map(v => v.toFixed(1)),
      ...r.routine.map(v => v.toFixed(1)),
      ...r.all.map(v => v.toFixed(1))
    ]
  }));
  const { wrapper: partBWrapper } = makeTable(
    'Part B · Multi-scale paired decision replay across 6 models and 9,336 step predictions (Paper Table V-B; %). Columns within each stratum compare Empty, Unfiltered self-notes, Top-3 retrieved self-notes, and Verified earlier facts.',
    [
      'Model',
      'Comp · Empty', 'Comp · Unfilt.', 'Comp · Top-3', 'Comp · Verified',
      'Routine · Empty', 'Routine · Unfilt.', 'Routine · Top-3', 'Routine · Verified',
      'All · Empty', 'All · Unfilt.', 'All · Top-3', 'All · Verified'
    ],
    partBRows,
    'rank-table wide-matrix'
  );

  const t7Rows = data.table7.map(r => ({
    isSummary: r.isSummary,
    cells: [
      r.model,
      r.choiceEmpty.toFixed(1),
      r.choiceSelf.toFixed(1),
      r.choiceFacts.toFixed(1),
      r.choiceSwapAlt.toFixed(1),
      r.ctrlEmpty.toFixed(1),
      r.ctrlSelf.toFixed(1),
      r.ctrlFacts.toFixed(1),
      `+${r.cardOnly.toFixed(1)}`
    ]
  }));
  const { wrapper: t7Wrapper } = makeTable(
    'Cross-page product selection (order-invariant across A/B and B/A) and UI control execution across 15 verified two-product choices spanning all four suites (Paper Table VII; %).',
    [
      'Model',
      'Choice · Empty', 'Choice · Self-Mem', 'Choice · Source Facts', 'Attr. Swap (→Alt.)',
      'Click · Empty', 'Click · Self-Mem', 'Click · Source Facts', 'Card Only'
    ],
    t7Rows,
    'rank-table wide-matrix'
  );

  target.append(
    element('h3', {}, 'Stratified 389-step decision evaluation (Paper Table V)'),
    partAWrapper,
    partBWrapper,
    element('h3', { class: 'subsection-heading' }, 'Cross-page attribute binding & UI execution across 15 two-product choices (Paper Table VII)'),
    t7Wrapper
  );
}

async function load(name) {
  const response = await fetch(assets + name);
  if (!response.ok) throw new Error(`HTTP ${response.status} for ${name}`);
  return response.json();
}

load('examples.json').then(data => {
  featuredCase(document.querySelector('#featured-steps'), data.comparison);
  datasetExamples(document.querySelector('#samples'), data.datasets);
  caseComparison(document.querySelector('#paired'), data.comparison);
  warrantyCase(document.querySelector('#memory-case'), data.memoryCase);
  screenFailureCases(document.querySelector('#screen-failures'), data.failures);
  if (location.hash.startsWith('#warranty-step-')) requestAnimationFrame(scrollToCaseLink);
}).catch(error => {
  console.error(error);
  for (const id of ['featured-steps', 'samples', 'paired', 'memory-case', 'screen-failures']) {
    document.getElementById(id)?.append(element('p', { class: 'error' }, 'The example viewer could not load. ',
      element('a', { href: 'assets/examples.json' }, 'Open the example records.')));
  }
});

load('leaderboard.json').then(data => {
  leaderboard(document.querySelector('#leaderboard'), document.querySelector('#native-leaderboard'), data);
}).catch(error => {
  console.error(error);
  document.querySelector('#leaderboard')?.append(element('p', { class: 'error' }, 'The results viewer could not load. ',
    element('a', { href: 'assets/core81-results.csv' }, 'Open the results CSV.')));
});

load('memory-and-binding.json').then(data => {
  memoryAndBindingTables(document.querySelector('#memory-tables'), data);
}).catch(error => {
  console.error(error);
  document.querySelector('#memory-tables')?.append(element('p', { class: 'error' }, 'The memory and selection tables could not load. ',
    element('a', { href: 'assets/stratified-memory-table5.csv' }, 'Open the Table V CSV.')));
});
