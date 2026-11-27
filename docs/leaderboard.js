'use strict';

const allDimensions = 'All dimensions';
const efficiency = 'Efficiency';
const ours = 'GenVidCritic-4B';
const controls = document.querySelector('#controls');
const dimensionButtons = document.querySelector('#dimensions');
const benchmarkSelect = document.querySelector('#benchmark');
const frame = document.querySelector('#table-frame');
const table = document.querySelector('#leaderboard');
const hint = document.querySelector('#table-hint');
const status = document.querySelector('#status');

// Preserve decimal precision and support quoted names and embedded commas in the CSV.
function parseCsv(raw) {
  const text = raw.replace(/^\uFEFF/, '');
  const records = [];
  let record = [];
  let field = '';
  let quoted = false;

  for (let index = 0; index < text.length; index += 1) {
    const character = text[index];
    if (character === '"') {
      if (quoted && text[index + 1] === '"') {
        field += '"';
        index += 1;
      } else {
        quoted = !quoted;
      }
    } else if (!quoted && character === ',') {
      record.push(field);
      field = '';
    } else if (!quoted && (character === '\n' || character === '\r')) {
      records.push([...record, field]);
      record = [];
      field = '';
      if (character === '\r' && text[index + 1] === '\n') index += 1;
    } else {
      field += character;
    }
  }
  if (quoted) throw new Error('Unclosed quoted field in leaderboard.csv');
  if (record.length || field) records.push([...record, field]);
  return records.filter(row => row.some(Boolean));
}

function readLeaderboard(text) {
  const [headers, ...rows] = parseCsv(text);
  if (!headers || headers[0] !== 'model' || headers[1] !== 'size' || !rows.length) {
    throw new Error('Missing leaderboard headers or results');
  }
  const columns = headers.slice(2).map((key, offset) => {
    const [first, second, metric] = key.split(' | ');
    return {
      index: offset + 2,
      dimension: metric ? first : efficiency,
      benchmark: metric ? second : first,
      metric: metric ?? 's/video',
      lowerIsBetter: !metric,
    };
  });
  if (rows.some(row => row.length !== headers.length || !row[0] ||
      row.slice(2).some(value => value !== '' && !Number.isFinite(Number(value))))) {
    throw new Error('Invalid leaderboard row');
  }
  return { columns, rows };
}

function groupsOf(columns, key) {
  const groups = [];
  for (const column of columns) {
    const label = column[key];
    if (groups.at(-1)?.label === label) groups.at(-1).columns.push(column);
    else groups.push({ label, columns: [column] });
  }
  return groups;
}

function header(row, label, className, scope = 'col') {
  const cell = document.createElement('th');
  cell.textContent = label;
  cell.className = className;
  cell.scope = scope;
  row.append(cell);
  return cell;
}

function refreshHint() {
  const scrolls = frame.scrollWidth > frame.clientWidth + 1;
  hint.textContent = scrolls ? 'Scroll for more columns · Select a metric to sort' : 'Select a metric to sort';
}

function showLeaderboard({ columns, rows }) {
  const dimensions = [...new Set(columns.map(column => column.dimension))].filter(name => name !== efficiency);
  let dimension = allDimensions;
  let sort = null;

  const leaders = new Map(columns.map(column => {
    const values = new Set(rows.map(row => row[column.index]).filter(Boolean).map(Number));
    const direction = column.lowerIsBetter ? 1 : -1;
    return [column.index, [...values].sort((a, b) => direction * (a - b)).slice(0, 2)];
  }));

  function dimensionColumns() {
    return columns.filter(column => dimension === allDimensions || column.dimension === dimension);
  }

  function updateBenchmarks() {
    const previous = benchmarkSelect.value;
    const benchmarks = [...new Set(dimensionColumns().map(column => column.benchmark))];
    benchmarkSelect.replaceChildren(new Option('All benchmarks', ''), ...benchmarks.map(name => new Option(name, name)));
    if (benchmarks.includes(previous)) benchmarkSelect.value = previous;
  }

  function orderedRows() {
    if (!sort) return rows;
    return [...rows].sort((a, b) => {
      const first = a[sort.index];
      const second = b[sort.index];
      if (first === '') return second === '' ? 0 : 1;
      if (second === '') return -1;
      return sort.direction * (Number(first) - Number(second));
    });
  }

  function render() {
    const benchmark = benchmarkSelect.value;
    const visible = dimensionColumns().filter(column => !benchmark || column.benchmark === benchmark);
    if (sort && !visible.some(column => column.index === sort.index)) sort = null;

    table.tHead.replaceChildren();
    const dimensionRow = table.tHead.insertRow();
    const benchmarkRow = table.tHead.insertRow();
    const metricRow = table.tHead.insertRow();
    header(dimensionRow, 'Model', 'model').rowSpan = 3;
    header(dimensionRow, 'Size', 'size').rowSpan = 3;

    const dividers = new Map();
    for (const group of groupsOf(visible, 'dimension')) {
      const groupHeader = header(dimensionRow, group.label, 'group group-start', 'colgroup');
      groupHeader.colSpan = group.columns.length;
      groupHeader.id = `dimension-${group.columns[0].index}`;
      for (const bench of groupsOf(group.columns, 'benchmark')) {
        const first = bench.columns[0].index;
        const divider = first === group.columns[0].index ? 'group-start' : 'bench-start';
        dividers.set(first, divider);
        const benchHeader = header(benchmarkRow, bench.label, `subgroup ${divider}`, 'colgroup');
        benchHeader.colSpan = bench.columns.length;
        benchHeader.id = `benchmark-${first}`;
        for (const column of bench.columns) {
          const cell = header(metricRow, '', `metric ${dividers.get(column.index) ?? ''}`);
          cell.id = `metric-${column.index}`;
          cell.setAttribute('headers', `${groupHeader.id} ${benchHeader.id}`);
          const active = sort?.index === column.index;
          if (active) cell.setAttribute('aria-sort', sort.direction === 1 ? 'ascending' : 'descending');
          const button = document.createElement('button');
          button.type = 'button';
          button.setAttribute('aria-label', `Sort by ${column.dimension}, ${column.benchmark}, ${column.metric}`);
          button.textContent = column.metric;
          const indicator = document.createElement('span');
          indicator.className = 'direction';
          indicator.setAttribute('aria-hidden', 'true');
          indicator.textContent = active ? (sort.direction === 1 ? '↑' : '↓') : '↕';
          button.append(indicator);
          button.addEventListener('click', () => {
            const direction = sort?.index === column.index ? -sort.direction : (column.lowerIsBetter ? 1 : -1);
            sort = { index: column.index, direction };
            render();
            document.querySelector(`#metric-${column.index} button`).focus({ preventScroll: true });
          });
          cell.append(button);
        }
      }
    }

    const body = table.tBodies[0];
    body.replaceChildren();
    for (const row of orderedRows()) {
      const tr = body.insertRow();
      if (row[0] === ours) tr.className = 'ours';
      header(tr, row[0], 'model', 'row');
      tr.insertCell().textContent = row[1];
      tr.cells[1].className = 'size';
      for (const column of visible) {
        const value = row[column.index];
        const cell = tr.insertCell();
        const divider = dividers.get(column.index);
        if (divider) cell.classList.add(divider);
        cell.setAttribute('headers', `metric-${column.index}`);
        if (value === '') {
          cell.classList.add('missing');
          cell.textContent = '—';
          cell.title = 'Unsupported dimension or unavailable classification mapping';
          continue;
        }
        const rank = leaders.get(column.index).indexOf(Number(value));
        if (rank === -1) cell.textContent = value;
        else {
          const mark = document.createElement(rank === 0 ? 'strong' : 'ins');
          mark.textContent = value;
          cell.append(mark);
        }
      }
    }

    const qualityCount = visible.filter(column => column.dimension !== efficiency).length;
    const benchmarkCount = new Set(visible.map(column => column.benchmark)).size;
    const summary = [`${rows.length} models`, `${benchmarkCount} ${benchmarkCount === 1 ? 'benchmark' : 'benchmarks'}`];
    if (qualityCount) summary.push(`${qualityCount} quality ${qualityCount === 1 ? 'metric' : 'metrics'}`);
    if (visible.some(column => column.lowerIsBetter)) summary.push('inference time');
    document.querySelector('#coverage').textContent = summary.join(' · ');
    refreshHint();
  }

  for (const name of [allDimensions, ...dimensions]) {
    const button = document.createElement('button');
    button.type = 'button';
    button.textContent = name;
    button.setAttribute('aria-pressed', String(name === dimension));
    button.addEventListener('click', () => {
      if (dimension === name) return;
      dimension = name;
      for (const candidate of dimensionButtons.children) {
        candidate.setAttribute('aria-pressed', String(candidate === button));
      }
      updateBenchmarks();
      render();
      frame.scrollLeft = 0;
    });
    dimensionButtons.append(button);
  }
  benchmarkSelect.addEventListener('change', () => {
    render();
    frame.scrollLeft = 0;
  });
  updateBenchmarks();
  controls.hidden = false;
  frame.hidden = false;
  document.querySelector('#table-footer').hidden = false;
  render();
  new ResizeObserver(refreshHint).observe(frame);
}

async function start() {
  status.hidden = false;
  status.textContent = 'Loading results…';
  try {
    const response = await fetch('leaderboard.csv');
    if (!response.ok) throw new Error(`Leaderboard data returned ${response.status}`);
    showLeaderboard(readLeaderboard(await response.text()));
    status.hidden = true;
  } catch (error) {
    status.textContent = 'Could not load the leaderboard. The full CSV is available above.';
    console.error(error);
  }
}

start();
