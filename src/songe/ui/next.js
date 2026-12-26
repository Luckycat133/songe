// Learning cycle page (draft): renders the `cycle` section of /api/state
// (docs/CONTRACTS.md §8, Learning cycle) with words from wording.json.
const $ = id => document.getElementById(id);
let W = null;
let busy = false;
const open = new Set();          // details the viewer opened, kept across renders
const fullRecords = new Map();   // cycle id → full record, once asked for
const loadingFull = new Map();   // cycle id → 'loading' | 'failed' while asked for

function el(tag, attrs = {}, ...children) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (v == null) continue;
    // Handlers and styles go through the DOM: the page's content security
    // policy blocks inline handler and style attributes.
    if (k === 'class') node.className = v;
    else if (typeof v === 'function' && k.startsWith('on')) node.addEventListener(k.slice(2), v);
    else if (k === 'style') node.style.cssText = v;
    else node.setAttribute(k, v);
  }
  for (const c of children.flat(Infinity)) if (c != null && c !== false) node.append(c instanceof Node ? c : String(c));
  return node;
}
const plural = (n, unit) => {
  const [one, many] = W.unit[unit] || [unit, unit + 's'];
  return `${n} ${n === 1 ? one : many}`;
};
const fill = (text, values) => text.replace(/\{(\w+)\}/g, (_, k) => values[k] ?? '');
function duration(s) {
  if (s == null) return '';
  s = Math.round(s);
  if (s < 60) return `${s}s`;
  // Round to minutes first: 7170 s is "2h 0m", not "1h 60m".
  const m = Math.round(s / 60);
  return m < 60 ? `${m}m` : `${Math.floor(m / 60)}h ${m % 60}m`;
}
function value(unit, v) {
  if (v == null) return '–';
  if (unit === 'accuracy' || unit === 'share') return `${Math.round(v * 100)}%`;
  return v.toFixed(3);
}
// Spaces that never break: "step 4 of 5" stays on one line at phone width.
const keep = text => String(text).replace(/ /g, ' ');
const left = s => keep(fill(W.left, {time: duration(s)}));
const countOf = (done, total, unit) => keep(fill(W.count_of, {done, total: plural(total, unit)}));
function short(text, n) {
  text = String(text || '').replace(/\s+/g, ' ').trim();
  return text.length > n ? text.slice(0, n - 1) + '…' : text;
}
// details that remember being opened across re-renders
function remembered(key, summary, body, initiallyOpen = false) {
  const node = el('details', {class: 'stage-wrap'}, el('summary', {}, summary), body);
  node.open = open.has(key) || (initiallyOpen && !open.has('closed:' + key));
  node.addEventListener('toggle', () => {
    if (node.open) { open.add(key); open.delete('closed:' + key); } else { open.delete(key); open.add('closed:' + key); }
  });
  return node;
}

// One line in the rail saying what a control did, or why it could not.
// What a control did, or why it could not: shown under the model's header,
// next to the control that was used. The page redraws every poll, so the
// notice lives here and each render draws it until it expires or is closed.
let notice = null;            // {text, failure, until}
let dreamMenu = null;         // model id whose Dream menu is open
document.addEventListener('click', e => {
  if (dreamMenu && !e.target.closest('.dream-wrap')) { dreamMenu = null; render(); }
});
document.addEventListener('keydown', e => {
  if (e.key !== 'Escape') return;
  if (openSources) { openSources = null; render(); return; }
  if (dreamMenu) { dreamMenu = null; render(); }
  else if (deepPanel && !editing) closeDeep();
});
let noticeTimer = null;
function say(text, failure = false, action = null) {
  notice = {text, failure, action, until: Date.now() + (failure ? 20000 : 15000)};
  clearTimeout(noticeTimer);
  noticeTimer = setTimeout(() => { notice = null; render(); }, failure ? 20000 : 15000);
  render();
}
function noticeView() {
  if (!notice || Date.now() > notice.until) return null;
  return el('div', {class: 'notice', role: 'status', 'data-failure': String(notice.failure)},
    el('p', {}, notice.text, notice.action ? [' · ', el('button', {type: 'button', class: 'notice-action',
      onclick: () => { const run = notice.action.run; notice = null; run(); }}, notice.action.label)] : null),
    el('button', {type: 'button', class: 'notice-close', 'aria-label': W.close,
      onclick: () => { notice = null; clearTimeout(noticeTimer); render(); }}, '×'));
}
const failed = r => fill(W.request_failed, {status: r.status});
// One control at a time, in order: a press made while another is still on
// its way waits for it instead of being dropped (a Start Deep Dream, or the
// countdown's own start, must never vanish; quick checkbox toggles keep
// their order).
let queue = Promise.resolve();
function control(action, payload) {
  const run = queue.then(() => send(action, payload));
  queue = run.catch(() => {});
  return run;
}
async function send(action, payload) {
  busy = true;
  try {
    const r = await fetch('/api/control', {method: 'POST', headers: {'content-type': 'application/json'}, body: JSON.stringify({action, ...payload})});
    const data = await r.json().catch(() => ({}));
    if (!r.ok) throw new Error(data.error || failed(r));
    if (action === 'undo') say(W.restored);
    else if (action === 'forget') say(W.forgotten);
    else if (action === 'pause' || action === 'resume') say(W.dream_notice[action]);
    else if (data.since) say(fill(W.quick_nothing, {when: when(data.since)}));  // nothing new since then
    else if (data.message) say(data.message);  // Dream: what started, or what it waits on
  } catch (e) {
    // No answer at all (a restarted or replaced server): not a Songe error.
    say(e instanceof TypeError ? W.control_unreachable : fill(W.control_failed, {error: e.message}), true);
  } finally { busy = false; refresh(); }
}

// What a Dream waits for, with its numbers when the service sends them
// ("Waits for free memory · 9.6 GB free · needs 13.2 GB").
function waitText(wait) {
  const words = W.wait[wait.code] || W.wait.error;
  return wait.have != null && wait.need != null ? `${words} · ${fill(W.wait.numbers, wait)}` : words;
}
// ---- before/after ----
// Long absolute paths say little; keep the last two parts.
// What the user would see of an answer: no private reasoning, no tool-call
// markup written as text (the call is shown parsed above it).
function visible(t) {
  let v = String(t || '').replace(/<think>[\s\S]*?<\/think>/g, '');
  if (v.includes('</think>')) v = v.slice(v.lastIndexOf('</think>') + 8);
  return v.split(/<tool_call>|<\|tool_call|<function=/)[0].trim();
}
const tidy = v => String(v).replace(/(?:\/[\w.@-]+){3,}/g, m => '…/' + m.split('/').slice(-2).join('/'));
function callText(answer) {
  const c = answer.tool_calls?.[0];
  if (!c) return '';
  const body = callBody(answer);
  const args = Object.values(c.arguments || {}).filter(v => v !== body)
    .map(v => short(tidy(typeof v === 'string' ? v : JSON.stringify(v)), 60));
  return `${c.name}(${args.join(', ')})`;
}
// What a call writes or runs (a file's content, a command): its longest text
// argument, shown in full below the call, since that is where a preference shows.
function callBody(answer) {
  const c = answer.tool_calls?.[0];
  const texts = Object.values(c?.arguments || {}).filter(v => typeof v === 'string' && v.length > 60);
  return texts.sort((a, b) => b.length - a.length)[0] || '';
}
// Word-level diff: which tokens of `a` are not in `b`'s longest common run.
function changedTokens(a, b) {
  const x = a.split(/(\s+)/), y = b.split(/(\s+)/);
  if (x.length * y.length > 400000) return x.map(t => [t, false]);
  const n = x.length, m = y.length, L = Array.from({length: n + 1}, () => new Uint16Array(m + 1));
  for (let i = n - 1; i >= 0; i--) for (let j = m - 1; j >= 0; j--)
    L[i][j] = x[i] === y[j] ? L[i + 1][j + 1] + 1 : Math.max(L[i + 1][j], L[i][j + 1]);
  const out = [];
  let i = 0, j = 0;
  while (i < n) {
    if (j < m && x[i] === y[j]) { out.push([x[i], false]); i++; j++; }
    else if (j < m && L[i][j + 1] >= L[i + 1][j]) j++;
    else { out.push([x[i], !/^\s+$/.test(x[i])]); i++; }
  }
  return out;
}
// Join changed words (and the spaces between them) into one mark per run.
function marked(text, other, kind) {
  const tokens = changedTokens(text, other), out = [];
  let run = null;
  tokens.forEach(([t, changed], i) => {
    const space = /^\s+$/.test(t);
    const bridges = space && run && tokens[i + 1]?.[1];
    if (changed || bridges) { if (!run) out.push(run = el('mark', {class: kind})); run.append(t); }
    else { run = null; out.push(t); }
  });
  return out;
}
function answerBox(kind, answer, other, key) {
  const text = tidy(visible(answer.text)), otherText = tidy(visible(other.text));
  const call = callText(answer), otherCall = callText(other);
  const body = callBody(answer), otherBody = callBody(other);
  const more = el('button', {type: 'button', class: 'more'}, open.has(key) ? W.view_less : W.show_all);
  const box = el('div', {class: `answer ${kind}`, 'data-open': String(open.has(key))},
    el('h4', {}, W[kind]),
    el('div', {class: call ? 'call' : 'call none'}, call ? marked(call, otherCall, kind) : W.no_tool_call),
    body ? el('pre', {class: 'call-body'}, marked(body, otherBody, kind)) : null,
    text ? el('div', {class: 'prose'}, marked(text, otherText, kind)) : null,
    text.length > 280 || body.split('\n').length > 8 ? more : null);
  more.onclick = () => {
    if (open.has(key)) open.delete(key); else open.add(key);
    box.dataset.open = String(open.has(key));
    more.textContent = open.has(key) ? W.view_less : W.show_all;
  };
  return box;
}
function example(e) {
  const from = e.source === 'original' ? W.example_source.original : W.example_source.practice;
  const said = e.signal.source === 'user' ? W.after_you_said : fill(W.after_signal, {signal: W.signal_type[e.signal.type]});
  return el('article', {class: 'example'},
    // What to look for first: the lesson this moment is about.
    e.lesson ? el('p', {class: 'example-lesson'}, el('span', {class: 'muted'}, `${W.example_lesson} · `), short(e.lesson, 160)) : null,
    el('div', {class: 'pair'},
      answerBox('before', e.before, e.after, `${e.id}:before`),
      answerBox('after', e.after, e.before, `${e.id}:after`)),
    el('p', {class: 'example-from'}, from,
      e.feedback ? [` · ${said} `, el('q', {}, short(e.feedback, 120))] : null),
    el('p', {class: 'example-task'}, short(tidy(e.context.request), 140)));
}
function when(sec) {
  if (sec == null) return '';
  const d = new Date(sec * 1000), today = new Date();
  // English like the rest of the page, whatever the browser's language.
  const time = d.toLocaleTimeString('en-US', {hour: '2-digit', minute: '2-digit', hourCycle: 'h23'});
  return d.toDateString() === today.toDateString() ? `today ${time}` : `${d.toLocaleDateString('en-US', {month: 'short', day: 'numeric'})} ${time}`;
}
// The result in words. After an undo, an adopted version was used then,
// not now.
function outcomeText(r) {
  const undone = r.outcome === 'adopted' && r.in_use === false;
  return fill(undone ? W.adopted_then : W.outcome[r.outcome], {version: r.version});
}
function finished(c, current) {
  const r = c.result;
  const done = r.outcome === 'adopted';
  const by = Object.fromEntries(c.stages.map(s => [s.key, s.progress]));
  const did = [
    by.read && fill(W.did.read, {conversations: plural(by.read.total, 'conversations')}),
    // Practice counts scenes written (no total): the same words as its row.
    c.practice?.written && fill(W.did.kept, {kept: c.practice.kept, scenes: plural(c.practice.written, 'scenes')}),
    c.train.total && fill(W.did.trained, {steps: plural(c.train.total, 'steps')}),
    by.check && fill(W.did.ran, {checks: plural(by.check.done, 'checks')}),
  ].filter(Boolean).join(' · ');
  return el('div', {class: `finished ${done ? 'adopted' : 'kept'}`},
    el('p', {class: 'finished-title'}, el('span', {class: 'tick'}, '✓'), ` ${W.dream_finished}`,
      el('span', {class: 'muted'}, ' · ', meta(when(c.ended_at), fill(W.took, {time: duration(c.ended_at - c.started_at)})))),
    // After an undo it was adopted then, and is not what runs now.
    el('p', {class: 'finished-outcome'}, outcomeText(r), el('span', {class: 'muted'}, ` · ${W.reason[r.reason]}`)),
    done && r.in_use === false ? el('p', {class: 'finished-outcome muted'}, fill(W.undone, {version: r.version, current: current?.label || W.original})) : null,
    el('p', {class: 'muted'}, did));
}
// Parts of a meta line, each kept whole when the line wraps.
const meta = (...parts) => parts.filter(Boolean).map(keep).join(' · ');
// The same spot as "Dream finished", while a Dream runs: which stage, how far.
function dreaming(c) {
  const i = c.stages.findIndex(s => s.key === c.stage);
  const stage = c.stages[i], p = stage.progress;
  const now = c.stage === 'measure' || p?.unit === 'calibration' ? fill(W.getting_ready_title, p || {done: 0, total: '?'})
    : [W.stage[c.stage], p && p.total && countOf(p.done, p.total, p.unit),
      stage.state === 'now' && stage.eta_seconds != null && left(stage.eta_seconds)].filter(Boolean).join(' · ');
  const steps = el('div', {class: 'steps', 'aria-hidden': 'true', style: `grid-template-columns:repeat(${c.stages.length},1fr)`}, c.stages.map(s => {
    const share = s.state === 'done' ? 1 : s.state === 'now' || s.state === 'waiting' ? (s.progress?.total ? s.progress.done / s.progress.total : 0) : 0;
    return el('span', {title: W.stage[s.key]}, el('i', {style: `width:${Math.round(share * 100)}%`}));
  }));
  return el('div', {class: `finished running${c.wait ? ' waiting' : ''}`},
    el('p', {class: 'finished-title'}, el('span', {class: 'tick'}, c.wait ? '‖' : '●'),
      // Paused is the viewer's own choice; any other wait is Songe's.
      ` ${c.wait ? (c.wait.code === 'paused' ? W.dreaming_paused : W.dreaming_waiting) : W.dreaming}`,
      el('span', {class: 'muted'}, ' · ', meta(fill(W.started, {when: when(c.started_at)}), fill(W.step_of, {step: i + 1, total: c.stages.length})))),
    el('p', {class: 'finished-outcome'}, c.wait ? waitText(c.wait) : now),
    steps,
    el('p', {class: 'muted'}, W.keeps_current),
    el('p', {class: 'dream-actions'},
      // Pause only suspends a Dream; Cancel throws this one away.
      el('button', {type: 'button', class: 'text-action', onclick: () => {
        if (window.confirm(W.cancel_confirm)) control('cancel', {model: c.model});
      }}, W.cancel_dream)));
}
// What a Deep Dream changed: its before/after examples, or what its checks
// decided on when no answer is clearly better.
// Judged gates (better / worse / same at each moment) or the older count.
function improvedText(i) {
  return i.worse != null ? fill(W.judged, i) : fill(W.improved, i);
}
function whatChanged(c) {
  const r = c.result;
  const section = el('section', {class: 'changed'},
    el('h3', {class: 'section-title'}, W.what_changed, r.improved?.count != null ? el('span', {class: 'muted'}, ` · ${improvedText(r.improved)}`) : null));
  if (!r.examples.length) {
    // Never judged (made before the check existed): say so, not "none improved".
    section.append(el('p', {class: 'empty'}, r.improved?.count == null && r.improved?.available ? W.examples_unchecked : W.nothing_improved));
    const h = r.held_out;
    if (h && h.change != null && h.margin != null) {
      const n = v => (v >= 0 ? '+' : '') + v.toFixed(3);
      section.append(el('p', {class: 'muted'}, fill(h.change > h.margin ? W.held_out_passed : W.held_out_failed,
        {change: n(h.change), margin: h.margin.toFixed(3)})));
    }
  } else section.append(el('div', {class: 'examples'}, r.examples.map(example)));
  return section;
}
// A Deep Dream's report: the outcome, what changed, how it went. The same
// report opens after the Dream (with Done) and from the Dream row.
function deepReport(c, current, done) {
  const r = c.result;
  return el('div', {class: 'report deep'},
    // The outcome is the heading (no "Dream finished" box).
    el('div', {class: 'report-head'},
      el('p', {class: 'report-title'}, outcomeText(r), el('span', {class: 'muted'}, ` · ${W.reason[r.reason]}`)),
      el('p', {class: 'muted'}, meta(W.dream_kinds.deep.title, when(c.ended_at), fill(W.took, {time: duration(c.ended_at - c.started_at)}))),
      r.outcome === 'adopted' && r.in_use === false
        ? el('p', {class: 'muted'}, fill(W.undone, {version: r.version, current: current?.label || W.original})) : null),
    whatChanged(c),
    cycleView(c, W.how_it_went),
    done ? el('p', {class: 'report-done'}, el('button', {type: 'button', class: 'done', onclick: done}, W.done)) : null);
}
// A Quick Dream's report: the preferences it learned. View all expands the
// card in place with everything in the prompt now (no side panel).
const expanded = new Set();   // 'quick:<dream id>' and 'now:<model id>' shown open
function toggle(key) { expanded.has(key) ? expanded.delete(key) : expanded.add(key); render(); }
// The preferences in the prompt; each can be reworded, turned off (back on
// later from the Deep Dream list) or removed (it does not come back).
function preferenceList(lessons, model) {
  return lessons.length
    ? el('ul', {class: 'lesson-list'}, lessons.map(l => editing === l.id && model ? lessonEditor(model, l)
      : el('li', {}, el('span', {class: 'text'}, l.text, l.edited ? el('span', {class: 'muted'}, ` · ${W.lesson_yours}`) : null),
      l.count > 1 ? el('span', {class: 'muted count'}, `×${l.count}`) : null,
      model ? [
        el('button', {type: 'button', class: 'outline-small', onclick: () => startEditing(l)}, W.lesson_edit),
        el('button', {type: 'button', class: 'outline-small', title: W.lesson_off_title,
          onclick: () => control('lesson_off', {model, id: l.id, off: true})}, W.lesson_off),
        el('button', {type: 'button', class: 'outline-small neutral remove-lesson', title: W.remove_lesson_title,
          onclick: () => { if (window.confirm(W.remove_lesson_confirm)) control('remove_lesson', {model, id: l.id}); }}, W.remove_lesson)] : null)))
    : el('p', {class: 'empty'}, W.preferences_empty);
}

// ---- Lessons: the user's wording, on and off ----
let editing = null;           // id of the lesson being reworded
let draft = '';               // its text as typed (kept across polls)
let focusEditor = false;      // focus the box once, when it opens
const LESSON_CHARS = 300;     // what a lesson in the prompt holds (lessons.TEXT)
function startEditing(l) { stopCountdown(); editing = l.id; draft = l.text.slice(0, LESSON_CHARS); focusEditor = true; render(); }
function lessonEditor(model, l) {
  const box = el('textarea', {class: 'lesson-edit', rows: '3', maxlength: String(LESSON_CHARS), 'aria-label': W.lesson_edit_label});
  box.value = draft;
  box.addEventListener('input', () => { draft = box.value; });
  // Only when it opens: a poll redraws the page, and focusing on every
  // redraw pulled the caret back from wherever the viewer had moved on.
  if (focusEditor) { focusEditor = false; setTimeout(() => box.focus(), 0); }
  const save = () => { const text = draft.trim(); editing = null; if (text && text !== l.text) control('edit_lesson', {model, id: l.id, text}); else render(); };
  return el('li', {class: 'lesson-editing'}, box, el('span', {class: 'edit-actions'},
    el('button', {type: 'button', class: 'small-primary', onclick: save}, W.lesson_save),
    el('button', {type: 'button', class: 'text-action', onclick: () => { editing = null; render(); }}, W.lesson_cancel)),
    el('p', {class: 'muted'}, fill(W.lesson_edit_about, {chars: LESSON_CHARS})));
}
const evidence = l => fill(W.lesson_evidence, {corrections: plural(l.corrections, 'corrections'), conversations: plural(l.conversations, 'conversations')});
// "2 days ago": when a correction was made.
function ago(sec) {
  if (sec == null) return '';
  const s = Math.max(0, Date.now() / 1000 - sec), A = W.ago;
  if (s < 3600) return s < 120 ? A.now : fill(A.minutes, {n: Math.round(s / 60)});
  if (s < 86400) return fill(s < 7200 ? A.hour : A.hours, {n: Math.round(s / 3600)});
  const d = Math.round(s / 86400);
  return fill(d === 1 ? A.day : A.days, {n: d});
}
// Where a lesson comes from: the evidence line opens a small popover on
// hover, keyboard focus or a tap. One row per correction, newest first: the
// conversation (its first request), when, and the user's own words (or what
// the work showed: a failing test, a tool error). Never a whole conversation.
let openSources = null;       // lesson id whose sources a tap opened
const SOURCE_ROWS = 4;
document.addEventListener('click', e => {
  if (openSources && !e.target.closest('.sources-wrap')) { openSources = null; render(); }
});
function placePopover(trigger, pop) {
  // Fixed, so a scrolling list does not clip it: under the line, or above
  // it when there is no room below; never past the viewport's sides.
  const r = trigger.getBoundingClientRect();
  pop.style.visibility = 'hidden'; pop.style.display = 'block';
  const h = pop.offsetHeight, w = pop.offsetWidth;
  const top = r.bottom + 6 + h > window.innerHeight ? Math.max(8, r.top - 6 - h) : r.bottom + 6;
  pop.style.top = `${top}px`;
  pop.style.left = `${Math.max(8, Math.min(r.left, window.innerWidth - w - 8))}px`;
  pop.style.visibility = '';
}
function sourcesView(l, text) {
  const list = l.sources || [];
  if (!list.length) return el('span', {class: 'muted evidence'}, text);
  const pid = `sources-${l.id}`;
  const rows = list.slice(0, SOURCE_ROWS).map(src => el('li', {},
    el('span', {class: 'source-conv'}, src.conversation || W.source_unnamed, el('span', {class: 'muted'}, ` · ${ago(src.at)}`)),
    el('span', {class: 'muted source-said'}, src.kind === 'said' && src.said ? `“${src.said}”` : W.source_kinds[src.kind] || W.source_kinds.tool)));
  const more = l.corrections - Math.min(list.length, SOURCE_ROWS);
  const pop = el('span', {class: 'sources-pop', role: 'tooltip', id: pid},
    el('ul', {}, rows), more > 0 ? el('span', {class: 'muted source-more'}, fill(W.sources_more, {n: more})) : null);
  const trigger = el('span', {class: 'muted evidence evidence-trigger', tabindex: '0', role: 'button',
    'aria-describedby': pid, 'aria-expanded': String(openSources === l.id)}, text);
  const show = () => placePopover(trigger, pop);
  const hide = () => { if (openSources !== l.id) pop.style.display = ''; };
  trigger.addEventListener('mouseenter', show);
  trigger.addEventListener('focus', show);
  trigger.addEventListener('mouseleave', hide);
  trigger.addEventListener('blur', hide);
  trigger.addEventListener('click', e => { e.stopPropagation(); openSources = openSources === l.id ? null : l.id; render(); });
  trigger.addEventListener('keydown', e => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); trigger.click(); } });
  if (openSources === l.id) setTimeout(show, 0);
  return el('span', {class: `sources-wrap${openSources === l.id ? ' open' : ''}`}, trigger, pop);
}
// A Deep Dream lesson: its label and evidence; with `pick`, a checkbox (off
// stays off for later Dreams) and its wording to edit.
function deepLessonItem(model, l, pick) {
  if (editing === l.id) return lessonEditor(model, l);
  // An imported lesson this model already follows is not trained: no box.
  const box = pick && !l.already ? el('input', {type: 'checkbox', 'aria-label': l.label, checked: l.off ? null : ''}) : null;
  if (box) box.addEventListener('change', () => control('lesson_off', {model, id: l.id, off: !box.checked}));
  // The whole lesson, clamped to three lines (all of it in the editor), its
  // evidence a muted line under it; the checkbox and Edit at the sides.
  // Already does this: how many practice scenes said so, and on a click the
  // scenes themselves (this model's answers without and with the lesson).
  const check = l.already && l.check, open = check && expanded.has(`check:${l.id}`);
  const already = l.already ? ` · ${check ? fill(W.lesson_already_n, check) : W.lesson_already}` : '';
  return el('li', {class: `lesson-row${l.off ? ' off' : ''}${l.already ? ' already' : ''}`}, box,
    el('div', {class: 'lesson-main'},
      el('span', {class: 'lesson-text', title: l.text}, l.text),
      el('span', {class: 'lesson-facts'},
        sourcesView(l, `${evidence(l)}${l.edited ? ` · ${W.lesson_yours}` : ''}${l.off ? ` · ${W.lesson_is_off}` : ''}${l.forgotten ? ` · ${W.lesson_forgotten}` : ''}${already}`),
        check?.examples?.length ? el('button', {type: 'button', class: 'text-action check-why', 'aria-expanded': String(Boolean(open)),
          onclick: e => { e.stopPropagation(); toggle(`check:${l.id}`); }}, open ? W.check_hide : W.check_why) : null),
      open ? checkEvidence(check) : null),
    pick ? el('button', {type: 'button', class: 'outline-small lesson-edit-link', onclick: () => startEditing(l)}, W.lesson_edit) : null);
}
// The scenes behind "already does this": the request, both answers, the judge.
function checkEvidence(check) {
  return el('div', {class: 'check-evidence'}, check.examples.map(e => el('div', {class: 'check-example'},
    e.request ? el('p', {class: 'check-request muted'}, fill(W.check_scene, {request: e.request})) : null,
    el('div', {class: 'check-pair'},
      el('div', {class: 'check-answer'}, el('h5', {}, W.check_without), el('pre', {}, e.without || '—')),
      el('div', {class: 'check-answer'}, el('h5', {}, W.check_with), el('pre', {}, e.with || '—'))),
    el('p', {class: 'check-judged'}, W.check_judged[e.judged] || W.check_judged.unsure))));
}

// ---- The Deep Dream panel: what it trains, before it starts ----
let deepPanel = null;         // model id whose Deep Dream panel is open
let deepPick = false;         // the panel shows checkboxes and wording
let countdown = null;         // {model, start, timer, lessons}: starting on its own
let panelShown = null;        // model id whose panel the last render drew
const COUNTDOWN_MS = 3000;
function stopCountdown() { if (countdown) { clearTimeout(countdown.timer); countdown = null; } }
function openDeep(id) {
  deepPanel = id; deepPick = false; editing = null; focusPanel = true; stopCountdown();
  if (last?.status?.settings?.deep_auto_start) {
    countdown = {model: id, start: Date.now(), lessons: last?.models?.[id]?.deep_lessons?.on, timer: setTimeout(() => {
      const model = countdown?.model;
      countdown = null;
      // Only what the viewer is looking at: the panel still drawn (no Quick
      // Dream, pause or other Dream took the button meanwhile).
      if (model && deepPanel === model && panelShown === model) startDeep(model);
    }, COUNTDOWN_MS)};
  }
  render();
}
// A countdown runs only while its panel is drawn and shows what it started
// with: a Dream starting, a pause, or the lessons changing stops it.
function keepCountdown(id, ml, mode) {
  if (countdown?.model !== id) return;
  if (mode !== 'dream' || deepPanel !== id || ml?.deep_lessons?.on !== countdown.lessons) stopCountdown();
}
let focusPanel = false;       // move focus into the dialog once, when it opens
// Focus goes back to the Dream button that opened the dialog.
const backToDream = () => setTimeout(() => document.querySelector('button.dream')?.focus(), 0);
function closeDeep() { stopCountdown(); deepPanel = null; editing = null; render(); backToDream(); }
// A started Deep Dream says what it does (or why it cannot) like a press did.
function startDeep(id) { stopCountdown(); deepPanel = null; editing = null; backToDream(); control('dream', {model: id, kind: 'deep'}); }
async function setAutoStart(on) {
  const r = await fetch('/api/settings', {method: 'PATCH', headers: {'content-type': 'application/json'}, body: JSON.stringify({deep_auto_start: on})});
  if (!r.ok) say(fill(W.control_failed, {error: (await r.json().catch(() => ({}))).error || failed(r)}), true);
  refresh();
}
// Lessons the user turned off (not those left out for another reason).
const offCount = d => d.lessons.filter(l => l.off).length;
// This model's own lessons, then each imported model's under its name.
function deepLessonGroups(id, lessons) {
  const own = lessons.filter(l => !l.from), from = [...new Set(lessons.filter(l => l.from).map(l => l.from))];
  return [own.map(l => deepLessonItem(id, l, deepPick)),
    from.map(name => [el('li', {class: 'deep-group'}, fill(W.deep_from, {model: name})),
      lessons.filter(l => l.from === name).map(l => deepLessonItem(id, l, true))])];
}
// Several GPUs: which ones this model's Deep Dreams may use (all by default),
// and how many it trains on (as few as hold the model).
function deepGpus(id, g, halt) {
  if (!g || !g.cards || g.cards.length < 2) return null;
  const chosen = g.chosen === 'all' ? g.cards.map(c => c.id) : g.chosen;
  const pick = (card, on) => {
    halt();
    const next = g.cards.map(c => c.id).filter(x => x === card ? on : chosen.includes(x));
    if (!next.length) { say(W.deep_gpus_keep_one, true); render(); return; }
    control('gpus', {model: id, gpus: next.length === g.cards.length ? 'all' : next});
  };
  const n = chosen.length, used = g.uses.length;
  return el('div', {class: 'deep-gpus'},
    el('p', {class: 'deep-gpus-title'}, W.deep_gpus_title),
    el('ul', {}, g.cards.map((c, i) => {
      const box = el('input', {type: 'checkbox', checked: chosen.includes(c.id) ? '' : null});
      box.addEventListener('change', e => { e.stopPropagation(); pick(c.id, box.checked); });
      return el('li', {}, el('label', {}, box, ' ',
        fill(W.deep_gpu, {n: i, name: c.name, free: c.free_gb ?? '?'})));
    })),
    el('p', {class: 'muted deep-gpus-use'}, !used ? W.deep_gpus_unknown
      : g.fits === false ? fill(W.deep_gpus_4bit, {uses: plural(used, 'gpus')})
      : n === 1 ? W.deep_gpus_only
      : used === 1 ? fill(W.deep_gpus_one, {chosen: plural(n, 'gpus')})
      : fill(W.deep_gpus_split, {uses: used, chosen: plural(n, 'gpus')})));
}
function deepPanelView(id, ml) {
  const d = ml?.deep_lessons || {lessons: [], on: 0, unread: 0};
  const halt = () => { if (countdown) { stopCountdown(); render(); } };
  const auto = el('input', {type: 'checkbox', checked: last?.status?.settings?.deep_auto_start ? '' : null});
  auto.addEventListener('change', () => setAutoStart(auto.checked));
  const counting = countdown?.model === id;
  const start = el('button', {type: 'button', class: 'deep-start', onclick: e => { e.stopPropagation(); startDeep(id); }},
    counting ? el('span', {class: 'deep-progress', 'aria-hidden': 'true',
      style: `animation-duration:${COUNTDOWN_MS}ms;animation-delay:-${Math.min(Date.now() - countdown.start, COUNTDOWN_MS)}ms`}) : null,
    el('span', {class: 'deep-start-label'}, d.on ? fill(W.deep_start, {lessons: plural(d.on, 'lessons')}) : W.deep_start_none));
  const dialog = el('div', {class: 'deep-panel', role: 'dialog', 'aria-modal': 'true', 'aria-label': W.dream_kinds.deep.title,
    tabindex: '-1', onclick: e => { e.stopPropagation(); halt(); }},
    el('div', {class: 'deep-head'},
      el('h3', {}, W.dream_kinds.deep.title, el('span', {class: 'kind-time'}, ` · ${W.dream_kinds.deep.time}`)),
      el('button', {type: 'button', class: 'notice-close', 'aria-label': W.close, onclick: e => { e.stopPropagation(); closeDeep(); }}, '×')),
    el('p', {class: 'muted deep-about'}, counting ? W.deep_starting : W.deep_about),
    d.unread ? el('p', {class: 'deep-unread'}, fill(W.deep_unread, {conversations: plural(d.unread, 'conversations')}), ' · ',
      el('button', {type: 'button', class: 'text-action', onclick: e => { e.stopPropagation(); stopCountdown(); control('read', {model: id}); }}, W.deep_read_first),
      el('span', {class: 'muted'}, ` ${W.deep_or_without}`)) : null,
    // Import Previous Lessons: only when the user's other models have
    // lessons this one lacks. Imported, they list under their model, ticked,
    // with the boxes shown so any can be unticked at once.
    d.importable?.lessons ? el('div', {class: 'deep-import'},
      el('p', {}, fill(W.deep_import_about, {lessons: plural(d.importable.lessons, 'lessons'),
        models: d.importable.models.map(m => m.name).join(', ')})),
      el('button', {type: 'button', class: 'deep-import-button',
        onclick: e => { e.stopPropagation(); stopCountdown(); control('import_lessons', {model: id}); }}, W.deep_import),
      el('button', {type: 'button', class: 'text-action deep-import-later',
        onclick: e => { e.stopPropagation(); stopCountdown(); control('dismiss_import', {model: id}); }}, W.deep_import_later)) : null,
    d.lessons.length
      ? el('ul', {class: `deep-lessons${deepPick ? ' picking' : ''}`}, deepLessonGroups(id, d.lessons))
      : el('p', {class: 'empty'}, W.deep_none),
    deepGpus(id, ml?.gpus, halt),
    start,
    el('div', {class: 'deep-foot'},
      el('button', {type: 'button', class: 'deep-edit', onclick: e => { e.stopPropagation(); stopCountdown(); deepPick = !deepPick; editing = null; render(); }},
        deepPick ? W.deep_pick_done : fill(W.deep_pick, {off: offCount(d) ? fill(W.deep_off_count, {n: offCount(d)}) : ''})),
      el('label', {class: 'deep-auto'}, auto, ` ${W.deep_auto_start}`)));
  if (focusPanel) { focusPanel = false; setTimeout(() => dialog.focus(), 0); }
  // A wide dialog over the page; a click on the backdrop closes it.
  return el('div', {class: 'deep-backdrop', onclick: e => { if (e.target === e.currentTarget) closeDeep(); }}, dialog);
}
function quickReport(entry, {card = false, done = null, lessons = [], model = null} = {}) {
  const added = entry.changes?.added || [];
  const key = `quick:${entry.id}`, open = expanded.has(key);
  return el('div', {class: `report quick${card ? ' card' : ''}`},
    el('p', {class: 'report-title'}, W.quick_report_title, el('span', {class: 'muted'}, ` · ${when(entry.at)}`)),
    // What it read and found; why it failed; or what it added.
    entry.error ? el('p', {class: 'bad'}, W.quick_failed_card[entry.error] || W.quick_failed_card.unreadable)
      : added.length ? el('p', {}, plural(added.length, 'new_preferences'), el('span', {class: 'muted'}, ` · ${plural(entry.lessons, 'preferences')}`))
      : el('p', {}, W.no_new_preferences, el('span', {class: 'muted'}, ` · ${plural(entry.lessons, 'preferences')}`)),
    entry.read != null && !entry.error ? el('p', {class: 'muted'}, fill(W.quick_read_found, {read: plural(entry.read, 'conversations'), found: plural(entry.found || 0, 'signals')})) : null,
    added.length ? el('ul', {class: 'changes'}, added.map(t => el('li', {class: 'added'},
      el('span', {class: 'sign'}, '+'), el('span', {class: 'text'}, t,
        quickExample(entry, t))))) : null,
    open ? el('div', {class: 'all-preferences'}, el('h4', {class: 'section-title'}, W.preferences_title), preferenceList(lessons, model)) : null,
    entry.undone ? el('p', {class: 'muted'}, fill(W.quick_undone, {when: when(entry.undone)})) : null,
    el('p', {class: 'report-actions'},
      // Undo what this Quick Dream added (the preferences leave new sessions).
      model && added.length && !entry.undone ? el('button', {type: 'button', class: 'text-action undo-quick',
        onclick: () => { if (window.confirm(W.undo_quick_confirm)) control('undo_quick', {model, id: entry.id}); }}, W.undo_quick) : null,
      el('button', {type: 'button', class: 'text-action', 'aria-expanded': String(open), onclick: () => toggle(key)},
        open ? W.view_less : W.view_all),
      done ? el('button', {type: 'button', class: 'done', onclick: done}, W.done) : null));
}
// What a new preference changes: the same request, before and after it was
// in the prompt, on the conversation it came from. Honest when nothing changed.
function quickExample(entry, lesson) {
  const e = (entry.examples || []).find(x => x.lesson === lesson);
  if (!e) return null;
  const key = `${entry.id}:${lesson}`;
  return el('div', {class: 'quick-example'},
    el('p', {class: 'example-where muted'}, W.quick_example_where),
    el('p', {class: 'example-task'}, fill(W.quick_example_asked, {asked: short(e.asked, 140)}),
      e.feedback ? el('span', {class: 'muted'}, ` · ${fill(e.said_by === 'tool' ? W.quick_example_tool : W.quick_example_said, {said: short(e.feedback, 100)})}`) : null),
    e.changed
      ? el('div', {class: 'pair'}, answerBox('before', e.before, e.after, `${key}:before`),
          answerBox('after', e.after, e.before, `${key}:after`))
      : el('p', {class: 'example-same muted'}, W.quick_example_same));
}
// The Dream row: newest first; unseen ones say "new".
const selectedDream = {};     // model id → dream id shown under the row
function dreamRow(id, dreams, chosen) {
  return el('div', {class: 'dream-row', role: 'tablist', 'aria-label': W.dreams_title}, dreams.map(d => el('button', {
    type: 'button', role: 'tab', class: `chip ${d.kind}${d.id === chosen ? ' chosen' : ''}`, 'aria-selected': String(d.id === chosen),
    onclick: () => { selectedDream[id] = d.id; if (!d.seen) control('seen', {model: id, id: d.id}); else render(); }},
    el('span', {class: 'chip-kind'}, d.kind === 'quick' ? W.chip_quick : W.chip_deep),
    el('span', {class: 'chip-what'}, d.kind === 'quick'
      ? (d.error ? W.chip_failed : d.changes.added.length ? `+${d.changes.added.length}`
        : d.changes.reworded.length ? W.chip_reworded : `${W.chip_no_change}${d.repeat > 1 ? ` ×${d.repeat}` : ''}`)
      : d.outcome === 'adopted' ? d.version || W.chip_adopted : d.outcome === 'kept' ? W.chip_not_used : W.chip_stopped),
    el('span', {class: 'chip-when'}, when(d.at)),
    d.seen ? null : el('span', {class: 'chip-new'}, W.chip_new))));
}
// The report of a Dream from the row: Deep reports load once in full.
function rowReport(id, ml, d) {
  const current = ml.versions?.find(v => v.current);
  if (d.kind === 'quick') return quickReport(d, {lessons: ml.lessons || [], model: id});
  const c = d.id === ml.last?.id ? ml.last : dreamRecords.get(d.id);
  if (!c) { loadDream(d.id); return el('p', {class: 'empty'}, W.loading_report); }
  // An older Dream's version: "Adopted v1", not "Now using v1", once v2 runs.
  const result = c.result && {...c.result, in_use: c.result.in_use ?? (current?.cycle === d.id)};
  return deepReport({...c, result}, current, null);
}
// Older Deep Dreams' records for the row, kept apart from the practice
// list's "Show all" (which drops its own copy on "Show fewer").
const dreamRecords = new Map(), dreamLoading = new Set();
async function loadDream(id) {
  if (dreamLoading.has(id)) return;
  dreamLoading.add(id);
  try {
    const r = await fetch(`/api/cycles/${encodeURIComponent(id)}`, {cache: 'no-store'});
    if (r.ok) dreamRecords.set(id, await r.json());
  } finally {
    dreamLoading.delete(id);
    render();
  }
}
function nowLine(id, ml) {
  const key = `now:${id}`, open = expanded.has(key);
  const waiting = ml?.waiting || {total: 0, lessons: []};
  const line = el('p', {class: 'now-line'},
    fill(W.now_line, {prefs: plural((ml?.lessons || []).length, 'preferences'), waiting: plural(waiting.total, 'skills')}),
    // A Quick Dream that found nothing new leaves no card: this line says it ran.
    ml?.quick_checked?.nothing_new ? el('span', {class: 'muted'}, ` · ${ml.quick_checked.read
      ? fill(W.quick_checked_read, {when: when(ml.quick_checked.at), read: plural(ml.quick_checked.read, 'conversations'), found: plural(ml.quick_checked.found || 0, 'signals')})
      : fill(W.quick_checked, {when: when(ml.quick_checked.at)})}`) : null,
    // A Quick Dream that could not read, or not start: said, not "nothing new".
    ml?.quick_checked?.error ? el('span', {class: 'bad'}, ` · ${fill(W.quick_failed[ml.quick_checked.error] || W.quick_failed.unreadable, {when: when(ml.quick_checked.at), count: ml.quick_checked.failed || ''})}`) : null,
    ' · ', el('button', {type: 'button', class: 'view-learned', 'aria-expanded': String(open), onclick: () => toggle(key)},
      open ? W.view_less : W.view));
  if (!open) return line;
  const waitingList = el('details', {class: 'waiting'},
    el('summary', {}, `${W.waiting_title} (${waiting.total})`),
    el('p', {class: 'muted'}, W.waiting_about),
    (ml?.deep_lessons?.lessons || []).length
      ? el('ul', {class: 'lesson-list deep-lessons picking'}, ml.deep_lessons.lessons.map(l => deepLessonItem(id, l, true)))
      : waiting.lessons.length ? preferenceList(waiting.lessons) : el('p', {class: 'empty'}, W.waiting_empty));
  waitingList.open = waitingOpen;
  waitingList.addEventListener('toggle', () => { waitingOpen = waitingList.open; });
  return el('div', {class: 'learned'}, line,
    el('section', {}, el('h4', {class: 'section-title'}, `${W.preferences_title} (${(ml?.lessons || []).length})`),
      el('p', {class: 'muted'}, W.preferences_about), preferenceList(ml?.lessons || [], id)),
    el('section', {}, waitingList));
}
let waitingOpen = false;      // the waiting list is expanded

// ---- the cycle ----
function lossChart(losses) {
  if (losses.length < 2) return null;
  const w = 240, h = 40, max = Math.max(...losses), min = Math.min(...losses);
  const points = losses.map((v, i) => `${(i / (losses.length - 1) * w).toFixed(1)},${(h - 2 - (v - min) / (max - min || 1) * (h - 4)).toFixed(1)}`).join(' ');
  const svg = document.createElementNS('http://www.w3.org/2000/svg', 'svg');
  svg.setAttribute('viewBox', `0 0 ${w} ${h}`); svg.setAttribute('width', w); svg.setAttribute('height', h);
  svg.setAttribute('class', 'loss'); svg.setAttribute('aria-label', W.loss_label);
  const line = document.createElementNS('http://www.w3.org/2000/svg', 'polyline');
  line.setAttribute('points', points);
  svg.append(line);
  return svg;
}
function bar(p) {
  if (!p || !p.total) return null;
  return el('div', {class: 'bar'}, el('span', {style: `width:${Math.min(100, p.done / p.total * 100)}%`}));
}
function practiceRows(lines) {
  return el('div', {class: 'rows'}, lines.map(l => el('div', {class: 'row', 'data-kept': String(l.kept)},
    el('span', {class: l.kept ? 'good' : 'muted'}, l.kept ? '✓' : '–'),
    el('span', {class: 'text'}, short(l.request, 110)),
    el('span', {class: 'why'}, l.kept ? '' : W.practice_drop[l.drop] || l.drop))));
}
function stageDetail(c, s) {
  const p = s.progress;
  switch (s.key) {
    case 'read': return p ? `${countOf(p.done, p.total, 'conversations')} · ${plural(c.read.signals.total, 'signals')}` : '';
    case 'practice': return c.practice.written ? fill(W.did.kept, {kept: c.practice.kept, scenes: plural(c.practice.written, 'scenes')}) : '';
    case 'train': return s.state === 'done' ? fill(W.train_samples, {steps: plural(c.train.total, 'steps'), practice: c.train.samples.practice, rehearsal: c.train.samples.rehearsal})
        + (c.train.samples.passes > 1 ? fill(W.train_passes, {passes: c.train.samples.passes}) : '')
      // Step 0 is a real position (the first step is running), not "nothing".
      : s.state !== 'ahead' && c.train.total ? meta(fill(W.step_of, {step: c.train.step || 0, total: c.train.total}), s.state === 'now' && s.eta_seconds != null && left(s.eta_seconds)) : '';
    case 'check': return p?.done ? countOf(p.done, p.total, p.unit || 'checks') : '';
    case 'result': return c.result ? `${outcomeText(c.result)} · ${W.reason[c.result.reason]}` : '';
  }
  return '';
}
function stageBody(c, s) {
  const body = el('div', {class: 'stage-body'}, bar(s.state === 'now' ? s.progress : null));
  if (s.key === 'read') {
    // One headline, then where the signals came from in plain words.
    const counts = c.read.signals.by_type, total = c.read.signals.total;
    const kinds = types => types.filter(t => counts[t]).map(t => {
      const [one, many] = W.signal_kind[t];
      return `${counts[t]} ${counts[t] === 1 ? one : many}`;
    }).join(', ');
    const groups = [['user', ['correction', 'retry', 'approval']], ['tool', ['tool_error', 'failed_result', 'outcome']]]
      .map(([source, types]) => [source, kinds(types)]).filter(([, text]) => text);
    body.append(...[
      total ? el('p', {class: 'read-headline'}, fill(W.read_headline, {
        signals: plural(total, 'signals'),
        conversations: plural(c.read.conversations.done, 'conversations'),
      })) : el('p', {}, W.no_signals),
      groups.length ? el('dl', {class: 'signal-groups'}, groups.map(([source, text]) => [
        el('dt', {}, W.signal_source[source]), el('dd', {}, text)])) : null,
      el('p', {class: 'muted'}, fill(W.successes_kept, {answers: plural(c.read.successes.confirmed, 'answers_right')})),
    ].filter(Boolean));
  } else if (s.key === 'practice') {
    const full = fullRecords.get(c.id);
    const lines = full ? full.practice.lines : c.practice.recent;
    // The list's toggle sits above it, in the same place open or closed,
    // so the long list never needs a scroll down to collapse.
    if (full && lines.length > 5) {
      body.append(el('button', {type: 'button', class: 'show-all', onclick: () => { fullRecords.delete(c.id); render(); }}, W.show_fewer));
    } else if (!full && c.practice.written > lines.length) {
      const state = loadingFull.get(c.id);
      body.append(state === 'loading'
        ? el('button', {type: 'button', class: 'show-all loading', disabled: true, 'aria-busy': 'true'},
            el('span', {class: 'spinner', 'aria-hidden': 'true'}), fill(W.loading_all, {count: c.practice.written}))
        : el('button', {type: 'button', class: 'show-all', onclick: () => loadFull(c.id)},
            state === 'failed' ? W.load_failed : fill(W.show_all_count, {count: c.practice.written})));
    }
    body.append(lines.length ? practiceRows(lines) : el('p', {class: 'muted'}, W.no_practice));
  } else if (s.key === 'measure') {
    // Its own step: sizes tried, the limit, no loss chart or step counter.
    body.append(el('p', {class: 'muted'}, W.measure_about),
      s.sizes?.length ? el('p', {}, fill(W.measure_fits, {sizes: s.sizes.join(' → ')}), ' ✓',
        s.limit ? el('span', {class: 'muted'}, ` · ${fill(W.measure_limit, {limit: s.limit})}`) : null) : null,
      s.progress?.total ? el('p', {class: 'muted'}, fill(s.progress.longer ? W.measure_longer : W.getting_ready, s.progress)) : null);
  } else if (s.key === 'train') {
    const losses = c.train.losses;
    // lossChart is null below two steps; append() would print "null".
    const step = c.train.step || 0, total = c.train.total;
    // Before the first loss: where training stands, not "Not started".
    // Measuring what fits before the first step: getting ready, not "Not started".
    const measuring = s.progress?.unit === 'calibration' && !losses.length;
    const T = W.train_state;
    const waiting = s.state === 'done' ? fill(T.done, {steps: plural(total || 0, 'steps')})
      : measuring ? fill(W.getting_ready, s.progress)
      : !total || s.state === 'ahead' ? T.ahead
      : fill(s.state === 'now' ? T.now : T.stopped, {step: s.state === 'now' ? step + 1 : step, total});
    body.append(...[lossChart(losses)].filter(Boolean), losses.length ? el('p', {class: 'muted'}, fill(W.loss_line, {first: losses[0].toFixed(3), last: losses.at(-1).toFixed(3), steps: plural(losses.length, 'steps')})) : el('p', {class: 'muted'}, waiting));
  } else if (s.key === 'check') {
    // A limit check reads as a share of what is allowed ("22% of limit");
    // the raw numbers stay in its tooltip.
    const limited = k => el('span', {title: fill(W.check_change_raw, {change: value(k.unit, k.after), limit: value(k.unit, k.limit)})},
      fill(W.check_change, {share: k.limit ? Math.round(k.after / k.limit * 100) : '–'}));
    body.append(el('div', {class: 'rows checks'}, ...c.checks.map(k => el('div', {class: 'row'},
      el('span', {}, W.check[k.key]),
      el('span', {},
        k.missing ? el('span', {class: 'muted'}, W.not_measured_run)
          : k.state !== 'done' ? el('span', {class: 'muted'}, k.state === 'now' ? W.checking : '')
          : k.unit === 'judged' ? improvedText(k.judged)
          : k.unit === 'health' ? (k.passed === false ? (W.health_fail[k.text] || k.text) : k.passed ? W.health_ok : k.text === 'not_reached' ? el('span', {class: 'muted'}, W.health_not_reached) : '')
          : k.limit != null ? (k.after != null ? limited(k) : el('span', {class: 'muted'}, W.check_not_measured))
          : `${value(k.unit, k.before)} → ${value(k.unit, k.after)}`,
        k.passed === true ? el('span', {class: 'good'}, ' ✓') : k.passed === false ? el('span', {class: 'bad'}, ' ✗')
          : k.state === 'done' ? el('span', {class: 'muted'}, ' –') : null))),
      // All of them must pass; said once, not as a tag on every row.
      c.checks.length ? el('p', {class: 'muted checks-rule'}, W.checks_rule) : null));
  } else if (s.key === 'result' && c.result) {
    if (c.result.improved?.count != null) body.append(el('p', {}, improvedText(c.result.improved)));
    if (c.result.report) body.append(dreamReport(c.result.report));
  }
  return body;
}
// What a Deep Dream changed, per habit, and why a strength was refused.
function dreamReport(rep) {
  const RP = W.report, none = RP.no_moment;
  const times = ['train', 'check'].filter(k => rep.times?.[k] != null).map(k => fill(RP[k], {time: duration(rep.times[k])}));
  const refused = x => fill(RP.refused[x.reason] || RP.refused.other, {...x,
    drift: x.drift != null ? x.drift.toFixed(3) : none, limit: x.limit ?? none, reason: W.reason[x.reason] || x.reason});
  return el('div', {class: 'rows report'},
    (rep.refused || []).map(x => el('p', {class: 'bad'}, refused(x))),
    rep.drift ? el('p', {class: 'muted'}, fill(RP.drift, {...rep.drift, drift: rep.drift.drift.toFixed(3)})) : null,
    times.length ? el('p', {class: 'muted'}, times.join(' · ')) : null,
    el('p', {class: 'muted'}, fill(RP.title, {basis: RP.basis[rep.basis] || rep.basis})),
    (rep.habits || []).map(h => el('div', {class: 'row'},
      el('span', {}, h.of ? fill(RP.habit, h) : none),
      el('span', {class: 'text'}, h.lesson || '',
        h.said ? el('span', {class: 'muted said'}, ` · ${fill(RP.said, {said: short(h.said, 80)})}`) : null),
      el('span', {class: 'why'}, h.retired ? RP.retired : ''))));
}
function cycleView(c, title) {
  const section = el('section', {class: 'cycle'}, el('h3', {class: 'section-title'}, title));
  const marks = {done: '✓', now: '●', waiting: '‖', skipped: '–', ahead: '·'};
  for (const s of c.stages) {
    const summary = [el('span', {class: 'mark'}, marks[s.state]), el('span', {class: 'stage-name'}, W.stage[s.key]), el('span', {class: 'detail'}, stageDetail(c, s))];
    const node = remembered(`${c.id}:${s.key}`, summary, stageBody(c, s), s.state === 'now');
    node.className = 'stage';
    node.dataset.state = s.state;
    section.append(node);
  }
  return section;
}
async function loadFull(id) {
  if (loadingFull.get(id) === 'loading') return;
  // The full record takes a second or two through a slow link: say so.
  loadingFull.set(id, 'loading');
  render();
  try {
    const r = await fetch(`/api/cycles/${encodeURIComponent(id)}`, {cache: 'no-store'});
    if (!r.ok) throw new Error(String(r.status));
    fullRecords.set(id, await r.json());
    loadingFull.delete(id);
  } catch {
    loadingFull.set(id, 'failed');
  }
  render();
}

// ---- a model ----
const learns = (ml, inv) => Boolean(ml?.current || ml?.last) || (inv && inv.learning_level !== 'off' && inv.support !== 'unsupported');
// 8192 -> "8k", 1536 -> "1.5k": token counts as people say them.
function tokens(n) {
  if (n < 1000) return String(n);
  const k = n / 1024;
  return `${Number.isInteger(k) ? k : k.toFixed(1)}k`;
}
function roughTime(seconds) {
  return seconds < 90 ? `${Math.max(1, Math.round(seconds))} s` : `${Math.round(seconds / 60)} min`;
}
// The machine line: the training device and the rough model size it trains.
function machineText(m) {
  if (!m) return '';
  if (m.trains_up_to_b == null) return fill(W.machine_cannot, {name: m.name});
  const which = m.gpus > 1 ? fill(W.machine_gpus, {index: m.gpu_index + 1, gpus: m.gpus}) : '';
  return which + fill(W.machine_line, {name: m.name, memory: m.memory_gb, size: m.trains_up_to_b});
}
// One line under a model's name: its measured training window, or when it
// will be measured. Measured numbers only, never a prediction.
function trainingLine(ml) {
  const t = ml?.training;
  if (!t) return el('p', {class: 'model-facts muted'}, W.training_unmeasured);
  const parts = [
    (t.served && t.served > t.window ? fill(W.training_served, {served: tokens(t.served)}) : '')
      + fill(W.training_window, {window: tokens(t.window)}),
    W.training_limit[t.limit],
    t.example_seconds ? fill(W.training_example, {time: roughTime(t.example_seconds)}) : null,
  ].filter(Boolean);
  const line = parts.join(' · ');
  return el('p', {class: 'model-facts muted'}, line[0].toUpperCase() + line.slice(1));
}
// How long it has been idle, when a Dream for this model starts on idle
// ("6m of 10m"); null when idle time is not what it waits on.
let activity = null;          // status.activity from the last poll
function idleFor(id) {
  const a = activity;
  if (!a || a.model !== id || !String(a.now || '').startsWith('waiting · proxy idle')) return null;
  if (a.idle_elapsed_seconds == null || !a.idle_threshold_seconds) return null;
  const limit = a.idle_threshold_seconds;
  return fill(W.idle_of, {elapsed: duration(Math.min(a.idle_elapsed_seconds, limit)), limit: duration(limit)});
}
function quiet(ml, inv, text) {
  return el('section', {class: 'changed'}, el('div', {class: 'finished kept'},
    el('p', {class: 'finished-title'}, text[0]), text[1] ? el('p', {class: 'finished-outcome muted'}, text[1]) : null));
}
function modelView(id, ml, inv, paused = false) {
  const level = inv?.learning_level || 'new';
  const unsupported = inv?.support === 'unsupported';
  // What it learns from is Songe's decision (new conversations, older
  // practice replayed); the viewer only chooses whether Dreams start alone.
  const auto = inv?.auto_dream ?? level !== 'off';
  const autoSwitch = el('button', {type: 'button', class: 'auto', role: 'switch', 'aria-checked': String(auto),
    title: [W.auto_dream_title, idleFor(id)].filter(Boolean).join(' · '), onclick: () => control('auto_dream', {model: id, on: !auto})},
    el('span', {class: 'track', 'aria-hidden': 'true'}, el('span', {class: 'knob'})), W.auto_dream);
  const current = ml?.versions?.find(v => v.current);
  // One button follows the Dream: start it, pause it, resume it. Pausing is
  // service-wide (every model's learning stops), as the rail's Paused line says.
  const mode = paused ? 'resume' : ml?.current ? 'pause' : 'dream';
  const dreamButton = el('button', {type: 'button', class: `dream ${mode}`, 'data-mode': mode,
    'aria-haspopup': mode === 'dream' ? 'menu' : null, 'aria-expanded': mode === 'dream' ? String(dreamMenu === id) : null},
    W.dream_button[mode]);
  // Dream asks which: Quick (lessons in the prompt) or Deep (training).
  dreamButton.onclick = mode === 'dream'
    ? () => { dreamMenu = dreamMenu === id ? null : id; render(); }
    : () => control(mode, {});
  dreamButton.disabled = mode === 'dream' && (level === 'off' || unsupported);
  const dream = el('span', {class: 'dream-wrap'}, dreamButton,
    mode === 'dream' && dreamMenu === id ? el('div', {class: 'dream-menu', role: 'menu'},
      ['quick', 'deep'].map(kind => el('button', {type: 'button', role: 'menuitem', class: `dream-kind ${kind}`,
        onclick: e => { e.stopPropagation(); dreamMenu = null; kind === 'deep' ? openDeep(id) : control('dream', {model: id, kind}); }},
        el('span', {class: 'kind-title'}, W.dream_kinds[kind].title, el('span', {class: 'kind-time'}, ` · ${W.dream_kinds[kind].time}`)),
        el('span', {class: 'kind-about'}, W.dream_kinds[kind].about)))) : null,
    mode === 'dream' && deepPanel === id ? deepPanelView(id, ml) : null);
  keepCountdown(id, ml, mode);
  if (panelShown === id && !(mode === 'dream' && deepPanel === id)) panelShown = null;
  if (mode === 'dream' && deepPanel === id) panelShown = id;
  const running = ml?.current ? 'deep' : ml?.quick_running ? 'quick' : null;
  if (!running && atDashboard.has(id)) { atDashboard.delete(id); rememberDashboard(); }
  const away = Boolean(running) && atDashboard.has(id);
  const node = el('section', {class: 'model'},
    el('div', {class: 'model-head'},
      el('h2', {class: 'model-name'}, inv?.name || id),
      // A model that cannot learn here has no versions to speak of.
      el('span', {class: 'version'}, current && !unsupported ? fill(W.label_in_use, {version: current.label}) : ''),
      el('span', {class: 'spacer'}), unsupported ? null : autoSwitch, unsupported ? null : dream),
    unsupported ? null : trainingLine(ml),
    noticeView(),
    // Measuring this machine (not a Dream), and how it ended.
    ml?.measuring_machine ? el('div', {class: 'notice', role: 'status', 'data-failure': 'false'},
      el('p', {}, fill(W.measuring_machine, {name: inv?.name || id}),
        ml.measuring_machine.total ? el('span', {class: 'muted'}, ` · ${fill(W.measuring_progress, ml.measuring_machine)}`) : null)) : null,
    !ml?.measuring_machine && ml?.machine_measured ? el('div', {class: 'notice', role: 'status', 'data-failure': String(ml.machine_measured.support === 'unsupported')},
      el('p', {}, fill(ml.machine_measured.support === 'unsupported' ? W.measured_cannot : W.measured_can,
        {name: inv?.name || id, reason: ml.machine_measured.reason || ''})),
      el('button', {type: 'button', class: 'notice-close', 'aria-label': W.close,
        onclick: () => control('seen', {model: id, id: 'measured'})}, '×')) : null,
    // A pressed Deep Dream that stopped before training says so until closed.
    ml?.stopped && !ml?.current ? stoppedNote(id, ml.stopped) : null,
    // A pressed Deep Dream between its runs: it keeps showing, with its step.
    ml?.deep_waiting ? el('div', {class: 'notice', role: 'status', 'data-failure': 'false'}, el('p', {}, ml.deep_waiting)) : null,
    // A Dream running: its progress view (with a way back to all Dreams),
    // or, once the viewer went back, a slim live card on top of the dashboard.
    away ? runningCard(id, ml, running) : null,
    running === 'quick' && !away ? [backLink(id), quickRunning(ml.quick_running)] : null);
  const dreams = ml?.dreams || [];
  const latest = dreams[0];
  const seen = d => () => control('seen', {model: id, id: d.id});
  if (unsupported) node.append(quiet(ml, inv, [W.wait.unsupported, inv.reason]));
  else if (running === 'deep' && !away) {
    // A Deep Dream running: the learning view.
    node.append(backLink(id), el('section', {class: 'changed'}, dreaming(ml.current)), cycleView(ml.current, W.this_dream));
  } else if (running === 'quick' && !away) {
    // A Quick Dream running: its view above is the page.
  } else if (latest && !latest.seen && latest.kind === 'deep' && ml.last?.id === latest.id) {
    // Just finished and not seen yet: its report, until Done.
    node.append(deepReport(ml.last, ml.versions?.find(v => v.current), seen(latest)));
  } else if (!dreams.length) {
    const E = W.empty;
    node.append(level === 'off'
      ? quiet(ml, inv, E.off)
      : !ml?.pending?.conversations
        // Nothing recorded yet: the agent is probably not on a songe/ model.
        ? quiet(ml, inv, E.none)
        : quiet(ml, inv, [E.pending[0], fill(E.pending[1], {conversations: plural(ml.pending.conversations, 'conversations'), next: !auto ? E.next_manual
          : idleFor(id) ? fill(E.next_idle, {idle: idleFor(id)}) : E.next_auto})]));
    if (level !== 'off') node.append(nowLine(id, ml));
  } else {
    // The dashboard: a new Quick Dream on top, the Dream row, the chosen
    // Dream's report, what it knows now.
    const card = latest && !latest.seen && latest.kind === 'quick';
    if (card) {
      node.append(quickReport(latest, {card: true, done: seen(latest), lessons: ml.lessons || [], model: id}));
    }
    // While the new Quick Dream is the card on top, the row opens on the
    // Dream before it, so its report is not shown twice.
    // When that card is the only Dream, the row has nothing else to open.
    const chosen = dreams.find(d => d.id === selectedDream[id]) || (card && dreams[1]) || dreams[0];
    const twice = card && chosen.id === latest.id;
    node.append(...[
      el('section', {class: 'dreams'}, el('h3', {class: 'section-title'}, W.dreams_title), dreamRow(id, dreams, chosen.id)),
      twice ? null : el('section', {class: 'chosen-report'}, rowReport(id, ml, chosen)),
      nowLine(id, ml)].filter(Boolean));
  }
  if (!unsupported && ml?.versions?.length) node.append(versionsView(id, ml.versions));
  return node;
}

// The worker's reason in the note's words ("Waiting for memory" → "waiting for memory").
function stoppedDetail(detail) {
  const known = Object.entries(W.dream_stopped_why).find(([k]) => String(detail || '').startsWith(k));
  if (known) return known[1];
  const d = String(detail || W.dream_stopped_early).replace(/\.$/, '');
  return d.charAt(0).toLowerCase() + d.slice(1);
}
function stoppedNote(id, stopped) {
  const text = [fill(W.dream_stopped[stopped.reason] || W.dream_stopped.reading, {detail: stoppedDetail(stopped.detail)}),
    stopped.kept ? fill(W.dream_stopped_kept, {scenes: plural(stopped.kept, 'scenes')}) : null].filter(Boolean).join(' · ');
  return el('div', {class: 'notice', role: 'status', 'data-failure': 'true'},
    el('p', {}, text, ' · ', el('span', {class: 'muted'}, when(stopped.at)), ' · ',
      el('button', {type: 'button', class: 'notice-action', title: stopped.detail || '',
        onclick: () => control('dream', {model: id, kind: 'deep'})}, W.dream_stopped_retry)),
    el('button', {type: 'button', class: 'notice-close', 'aria-label': W.close,
      onclick: () => control('seen', {model: id, id: 'stopped'})}, '×'));
}
// While a Dream runs the viewer may go back to all Dreams; remembered per
// model for this browser session, forgotten when the Dream ends.
const atDashboard = new Set((() => { try { return JSON.parse(sessionStorage.getItem('songe:atDashboard') || '[]'); } catch { return []; } })());
function rememberDashboard() {
  try { sessionStorage.setItem('songe:atDashboard', JSON.stringify([...atDashboard])); } catch { /* no storage: this page only */ }
}
function backLink(id) {
  return el('button', {type: 'button', class: 'back-link text-action', onclick: () => { atDashboard.add(id); rememberDashboard(); render(); }}, W.back_to_dreams);
}
// The running Dream as one live line on top of the dashboard.
function runningCard(id, ml, kind) {
  let text;
  if (kind === 'deep') {
    const c = ml.current, i = c.stages.findIndex(s => s.key === c.stage), stage = c.stages[i], p = stage.progress;
    const deep = W.dream_kinds.deep.title;
    text = !c.wait && p?.unit === 'calibration' ? `${deep} · ${fill(W.getting_ready_title, p)}` : [deep, c.wait ? waitText(c.wait) : W.stage[c.stage],
      !c.wait && p && p.total ? countOf(p.done, p.total, p.unit) : fill(W.step_of, {step: i + 1, total: c.stages.length}),
      !c.wait && stage.eta_seconds != null ? left(stage.eta_seconds) : null].filter(Boolean).join(' · ');
  } else {
    const q = ml.quick_running, reading = q.stage === 'read';
    text = [W.quick_title[q.kind] || W.quick_title.quick, reading ? W.quick_steps.read : W.quick_steps.prompt,
      reading && q.total ? countOf(q.done, q.total, 'conversations_read') : null,
      reading && q.eta_seconds != null ? left(q.eta_seconds) : null].filter(Boolean).join(' · ');
  }
  return el('div', {class: 'running-card', role: 'status'},
    el('span', {class: 'tick'}, '●'), el('span', {class: 'running-text'}, text),
    el('button', {type: 'button', class: 'text-action', onclick: () => { atDashboard.delete(id); rememberDashboard(); render(); }}, W.view_progress));
}
// A Quick Dream running: one line on top of the dashboard.
// A Quick Dream (or idle reading) under way: the Deep Dream view, shallower.
// Three steps; reading has a bar and a time left (it stops at its budget).
function quickRunning(q) {
  const reading = q.stage === 'read';
  const steps = ['read', 'pick', 'prompt'];
  const at = reading ? 0 : 2;
  const share = reading ? (q.total ? q.done / q.total : 0) : 1;
  const remaining = q.eta_seconds != null && reading ? left(q.eta_seconds) : null;
  const limit = q.budget && reading ? fill(W.quick_budget, {limit: duration(q.budget)}) : null;
  return el('div', {class: 'finished running quick-running'},
    el('p', {class: 'finished-title'}, el('span', {class: 'tick'}, '●'), ` ${W.quick_title[q.kind] || W.quick_title.quick}`,
      el('span', {class: 'muted'}, ' · ', meta(fill(W.started, {when: when(q.started_at)})))),
    el('p', {class: 'finished-outcome'}, [
      reading ? W.quick_steps.read : q.stage === 'compare' ? W.quick_steps.compare : W.quick_steps.prompt,
      reading && q.total ? countOf(q.done, q.total, 'conversations_read') : null,
      remaining, limit,
    ].filter(Boolean).join(' · ')),
    el('div', {class: 'steps', 'aria-hidden': 'true', style: 'grid-template-columns:repeat(3,1fr)'}, steps.map((key, i) =>
      el('span', {title: W.quick_steps[key]}, el('i', {style: `width:${i < at ? 100 : i === at ? Math.round(share * 100) : 0}%`})))),
    // A large backlog read in the background (a first run): say it is
    // catching up, so it is not taken for a slow Quick Dream.
    q.kind === 'read' && q.total >= 10 ? el('p', {class: 'quick-reading muted'}, W.catching_up) : null,
    // What it is doing: the conversation it reads, and what it found so far.
    q.reading ? el('p', {class: 'quick-reading'}, fill(W.quick_reading, {request: q.reading})) : null,
    el('p', {class: 'quick-found-title'}, q.found_count ? fill(W.quick_found, {signals: plural(q.found_count, 'signals')}) : W.quick_found_none),
    q.found?.length ? el('ul', {class: 'quick-found'}, q.found.slice().reverse().map(f => el('li', {},
      el('span', {class: 'found-kind'}, W.found_kind[f.type] || f.type),
      el('span', {class: 'found-text'}, f.text)))) : null);
}

// Versions: the one in use and the ones to go back to (rollback). Before any
// Deep Dream is used there is only the original; say where versions come from.
function versionsView(id, versions) {
  const list = versions.slice().reverse();  // newest first
  return el('section', {class: 'versions'},
    el('h3', {class: 'section-title'}, W.versions_title),
    list.length < 2 ? el('p', {class: 'muted'}, W.versions_only_original) : null,
    el('ul', {class: 'version-list'}, list.map(v => el('li', {},
      el('span', {class: 'version-label'}, v.label),
      v.created_at && v.kind !== 'base' ? el('span', {class: 'muted'}, ` · ${when(v.created_at)}`) : null,
      v.current ? el('span', {class: 'good'}, ` · ${W.version_in_use}`)
        : ' · ',
      v.current ? null : el('button', {type: 'button', class: 'text-action restore',
            onclick: () => { if (window.confirm(fill(W.restore_confirm, {version: v.label}))) control('undo', {model: id, version: v.id}); }},
          fill(W.restore, {version: v.label}))))));
}

// ---- the model list in the rail ----
let selected = null;          // model id the viewer picked
let showAll = false;          // the "more" list is open
let navOpen = false;          // phone: the list is open
function railState(ml, inv) {
  const R = W.rail;
  if (inv?.support === 'unsupported') return [R.unsupported, 'muted'];
  if (ml?.current) {
    const c = ml.current;
    return c.wait ? [fill(R.waiting, {wait: waitText(c.wait)}), 'warn'] : [fill(R.dreaming, {stage: W.stage[c.stage]}), 'live'];
  }
  if (ml?.last?.result) {
    const r = ml.last.result;
    return r.outcome === 'adopted' ? [r.in_use === false || r.improved?.count == null ? outcomeText(r)
      : fill(R.adopted, {version: r.version, moments: plural(r.improved.count, 'moments')}), ''] : [R.kept, ''];
  }
  if (inv?.learning_level === 'off') return [R.off, 'muted'];
  if (!ml?.pending?.conversations && !ml?.last) return [R.empty, 'muted'];
  return [fill(R.collecting, {conversations: plural(ml?.pending?.conversations || 0, 'conversations')}), ''];
}
function pickDefault(ids, models) {
  const dreaming = ids.find(id => models[id]?.current);
  if (dreaming) return dreaming;
  const done = ids.filter(id => models[id]?.last).sort((a, b) => (models[b].last.ended_at || 0) - (models[a].last.ended_at || 0));
  return done[0] || ids[0];
}
function railNav(ids, models, inventory, active, rest) {
  const item = id => {
    const [state, tone] = railState(models[id], inventory[id]);
    // Names only; a dot while it dreams (its state is on its page).
    const b = el('button', {type: 'button', class: 'nav-model', 'aria-current': id === active ? 'true' : null, 'data-tone': tone, title: state},
      el('span', {class: 'nav-name'}, inventory[id]?.name || id, tone === 'live' ? el('span', {class: 'nav-dot', 'aria-label': state}, ' ●') : null));
    b.onclick = () => { selected = id; navOpen = false; try { history.replaceState(null, '', `#${encodeURIComponent(id)}`); } catch (e) {} render(); };
    return b;
  };
  const toggle = el('button', {type: 'button', class: 'nav-toggle', 'aria-expanded': String(navOpen)},
    el('span', {class: 'nav-name'}, inventory[active]?.name || active));
  toggle.onclick = () => { navOpen = !navOpen; render(); };
  const more = rest.length ? el('button', {type: 'button', class: 'nav-more', 'aria-expanded': String(showAll)},
    showAll ? W.rail.fewer : fill(W.rail.more, {count: rest.length})) : null;
  if (more) more.onclick = () => { showAll = !showAll; render(); };
  return el('nav', {class: 'models-nav', 'aria-label': W.rail.label, 'data-open': String(navOpen)},
    el('p', {class: 'label'}, W.rail.label),
    toggle,
    el('div', {class: 'nav-list'}, ids.map(item), showAll ? rest.map(item) : null, more));
}

let last = null;
const OFFLINE = ['Songe not answering', 'Run songe serve'];
function pausedView(models) {
  const out = {};
  for (const [id, ml] of Object.entries(models || {})) {
    const c = ml?.current;
    out[id] = !c ? ml : {...ml, current: {...c,
      wait: c.wait || {code: 'paused', have: null, need: null, unit: null},
      stages: c.stages.map(s => s.state === 'now' ? {...s, state: 'waiting'} : s)}};
  }
  return out;
}
function render() {
  if (!last) return;
  // A poll must not redraw over a lesson being reworded (the box would lose
  // focus and the caret): the page catches up once the editor closes.
  if (editing && document.activeElement?.classList.contains('lesson-edit')) return;
  const {inventory, status} = last;
  // Paused is the service's own state and is known at once; the Dream's
  // record catches up a moment later. Show a running Dream as waiting on it.
  const models = status?.paused ? pausedView(last.models) : last.models;
  activity = status?.activity || null;
  const all = [...new Set([...Object.keys(inventory), ...Object.keys(models)])];
  const learning = all.filter(id => learns(models[id], inventory[id]));
  // When no model learns, they are all the list: nothing to fold away.
  const shown = learning.length ? learning : all;
  const rest = all.filter(id => !shown.includes(id))
    .sort((a, b) => (inventory[a]?.support === 'unsupported') - (inventory[b]?.support === 'unsupported'));
  if (!all.includes(selected)) {
    let fromHash = '';
    try {
      fromHash = decodeURIComponent(location.hash.slice(1));
    } catch {
      fromHash = '';
    }
    selected = all.includes(fromHash) ? fromHash : null;
  }
  const active = selected || pickDefault(shown, models);
  if (active && rest.includes(active)) showAll = true;
  // Now and Next as `songe status` words them (status.lines): one source.
  $('now').textContent = status?.lines?.now || '';
  $('next').textContent = status?.lines?.next || '';
  $('paused').textContent = status?.paused ? W.yes : W.no;
  // One line while a Dream trains or measures: how busy the GPU is.
  const gpu = status?.gpu;
  const machine = status?.machine;
  $('machine-line').hidden = !machine;
  if (machine) {
    $('machine').textContent = machineText(machine);
    $('machine-line').title = W.machine_title;
  }
  $('gpu-line').hidden = !gpu;
  if (gpu) $('gpu').textContent = fill(gpu.memory != null ? W.gpu_line : W.gpu_busy,
    {busy: gpu.busy, memory: `${(gpu.memory / 2 ** 30).toFixed(1)} GB`});
  renderCloud(status?.settings?.cloud);
  // Delete the recordings (and the preferences read from them); learned
  // versions stay. The other two ways back sit by what they undo.
  $('forget').textContent = W.forget;
  $('forget').title = W.forget_title;
  $('forget').onclick = () => { if (window.confirm(W.forget_confirm)) control('forget', {confirm: true}); };
  $('nav').replaceChildren(all.length ? railNav(shown, models, inventory, active, rest) : '');
  $('models').replaceChildren(active ? modelView(active, models[active], inventory[active], Boolean(status?.paused)) : el('p', {class: 'empty'}, W.no_models));
}
async function refresh() {
  let state;
  try {
    if (!W) W = await (await fetch('/assets/wording.json', {cache: 'no-store'})).json();
    state = await (await fetch('/api/state?view=cycle&revisions=%7B%7D', {cache: 'no-store'})).json();
  } catch (e) {
    // The one place words may come before wording.json: it did not load.
    [$('now').textContent, $('next').textContent] = W ? [W.lines.not_answering, W.lines.run_serve] : OFFLINE;
    return;
  }
  try {
    const sections = state.sections || {};
    last = {
      // A model whose record could not be built is null ("never hides the
      // rest"): it is left out here (live: LM Studio's embedding model
      // blanked the whole page).
      models: Object.fromEntries(Object.entries(sections.cycle?.models || {}).filter(([, m]) => m)),
      inventory: Object.fromEntries((sections.models?.models || []).map(m => [m.id, m])),
      status: sections.status,
    };
    render();
  } catch (e) {
    // Songe answered; the page itself failed. Say that, not "not answering".
    console.error(e);
    $('now').textContent = W.page_error;
    $('next').textContent = '';
  }
}
window.refresh = refresh;

// ---- Frontier distillation: Dreams learn with a cloud model (optional, off by default) ----
// One row in the rail: a switch, Configure, and "What's sent?". Turning it
// on: the disclaimer first, then setup if anything is missing, then the
// service's probe; it is on only if the probe passes. The key is write-only:
// the page only ever sees its last four characters.
let cloud = null;               // settings.cloud from the last poll
let cloudBusy = false;
const money = usd => usd == null ? W.cloud.cost_unknown : usd > 0 && usd < 0.01 ? '<$0.01' : `$${usd.toFixed(2)}`;
async function cloudDetails() {
  const r = await fetch('/api/cloud', {cache: 'no-store'});
  if (!r.ok) throw new Error(failed(r));
  return r.json();
}
async function cloudPatch(changes) {
  const r = await fetch('/api/settings', {method: 'PATCH', headers: {'content-type': 'application/json'}, body: JSON.stringify({cloud: changes})});
  const data = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(data.error || failed(r));
  return data;
}
function cloudConfigured(c) {
  if (c?.kind === 'agent') return c.provider !== 'codex' || Boolean(c.codex_files_accepted);  // the user's own CLI login
  return Boolean(c?.model && c?.key?.set && (c.provider !== 'custom' || c.base_url));
}
function renderCloud(c) {
  cloud = c || null;
  const C = W.cloud;
  const box = $('cloud-setting');
  if (!box || !c) return;
  const badge = $('cloud-badge');
  badge.hidden = !c.enabled;
  badge.textContent = C.badge;
  badge.title = fill(C.badge_title, {model: c.model, provider: c.provider_label});
  $('signature').textContent = c.enabled ? C.signature_on : C.signature_off;
  const toggle = el('button', {type: 'button', class: 'auto', role: 'switch', 'aria-checked': String(c.enabled), disabled: cloudBusy ? '' : null,
    onclick: () => c.enabled ? cloudOff() : cloudOn()},
    el('span', {class: 'track', 'aria-hidden': 'true'}, el('span', {class: 'knob'})), C.row);
  const tonight = c.tonight || {};
  const spent = tonight.cost_known === false ? C.cost_unknown
    : tonight.estimated ? fill(C.cost_estimated, {spent: money(tonight.usd || 0)}) : money(tonight.usd || 0);
  box.replaceChildren(...[
    toggle,
    el('p', {class: 'cloud-links'},
      el('button', {type: 'button', class: 'text-action', onclick: () => cloudSetup(false)}, C.configure), ' · ',
      el('button', {type: 'button', class: 'text-action', onclick: () => cloudDisclaimer(false)}, C.whats_sent)),
    c.enabled && c.limited ? el('p', {class: 'cloud-line bad'}, c.limited) : null,
    c.enabled && !c.limited ? el('p', {class: 'cloud-line muted'}, c.kind === 'agent'
      ? fill(C.on_line_agent, {provider: c.provider_label, used: tonight.calls_counted || 0, budget: c.budget_calls})
      : fill(C.on_line, {model: c.model, spent, budget: money(c.budget_usd)})) : null,
    !c.enabled && c.off_reason ? el('p', {class: 'cloud-line bad'}, c.off_reason) : null].filter(Boolean));
}
async function cloudOff() {
  cloudBusy = true;
  try { await cloudPatch({enabled: false}); say(W.cloud.turned_off); }
  catch (e) { say(fill(W.control_failed, {error: e.message}), true); }
  finally { cloudBusy = false; refresh(); }
}
async function cloudOn() {
  let details;
  try { details = await cloudDetails(); } catch (e) { say(fill(W.control_failed, {error: e.message}), true); return; }
  if (!await cloudDisclaimer(true, details)) return;
  if (!cloudConfigured(details.settings)) { cloudSetup(true, details); return; }
  cloudBusy = true; render();
  try {
    const s = await cloudPatch({accept_disclaimer: details.disclaimer.version, enabled: true});
    say(fill(W.cloud.turned_on, {message: s.cloud?.last_test?.message || ''}));
  } catch (e) {
    say(e.message, true, {label: W.cloud.configure, run: () => cloudSetup(true)});
  } finally { cloudBusy = false; refresh(); }
}
function modal(...children) {
  const dialog = el('dialog', {class: 'cloud-dialog'}, ...children);
  dialog.addEventListener('close', () => dialog.remove());
  document.body.append(dialog);
  dialog.showModal();
  return dialog;
}
function safeHttpUrl(raw) {
  if (typeof raw !== 'string' || !raw.trim()) return null;
  try {
    const parsed = new URL(raw, location.origin);
    return parsed.protocol === 'https:' || parsed.protocol === 'http:' ? parsed.href : null;
  } catch {
    return null;
  }
}
// The full disclaimer. accept: resolves true only when the viewer accepts.
async function cloudDisclaimer(accept, details = null) {
  const C = W.cloud;
  try { details = details || await cloudDetails(); } catch (e) { say(fill(W.control_failed, {error: e.message}), true); return false; }
  const d = details.disclaimer;
  const termsHref = safeHttpUrl(d.terms_url);
  return new Promise(resolve => {
    let answer = false;
    const dialog = modal(
      el('h2', {class: 'cloud-title'}, d.title),
      el('ul', {class: 'cloud-disclaimer'}, d.lines.map(line => el('li', {}, line))),
      termsHref ? el('p', {}, el('a', {href: termsHref, target: '_blank', rel: 'noopener noreferrer'}, C.terms)) : null,
      el('div', {class: 'cloud-actions'},
        accept ? el('button', {type: 'button', class: 'text-action', onclick: () => dialog.close()}, C.cancel) : null,
        el('button', {type: 'button', class: 'done', onclick: () => { answer = accept; dialog.close(); }}, accept ? C.accept : C.close)));
    dialog.addEventListener('close', () => resolve(answer));
  });
}
// Provider, model, key, budget, Test, and the latest night's calls.
async function cloudSetup(enabling, details = null) {
  const C = W.cloud;
  try { details = details || await cloudDetails(); } catch (e) { say(fill(W.control_failed, {error: e.message}), true); return; }
  const s = details.settings;
  const field = (label, control, hidden = false) => { const f = el('label', {class: 'cloud-field'}, el('span', {class: 'label'}, label), control); f.hidden = hidden; return f; };
  // Agent CLIs found on this machine run with the user's own login (no key).
  const agents = (details.agents || []).filter(a => a.found || a.id === s.provider);
  const isAgent = () => agents.some(a => a.id === provider.value);
  const provider = el('select', {}, el('option', {value: 'openrouter'}, C.provider_openrouter), el('option', {value: 'custom'}, C.provider_custom),
    agents.map(a => el('option', {value: a.id}, fill(a.id === 'codex' ? C.provider_agent_files : C.provider_agent, {name: a.label}))));
  provider.value = s.provider || 'openrouter';
  const codexOk = el('input', {type: 'checkbox'});
  codexOk.checked = Boolean(s.codex_files_accepted);
  const agentLines = el('ul', {class: 'cloud-disclaimer'});
  const codexBox = el('label', {class: 'cloud-warning'}, codexOk, ' ', el('span', {}, details.codex_warning || ''));
  const acceptNote = el('p', {class: 'muted'});
  const agentNote = el('div', {class: 'cloud-note'}, agentLines, acceptNote, codexBox);
  // An agent's lines are accepted here (Test or Save) when they were not yet
  // for it; the rest of the disclaimer must already be accepted, or this is turning on.
  const needsAccept = () => isAgent() && (enabling || s.disclaimer_seen)
    && (provider.value !== s.provider || !s.disclaimer_accepted);
  const baseUrl = el('input', {type: 'url', placeholder: 'https://…/v1', value: s.base_url || ''});
  const known = details.models.map(m => m.id);
  const pick = el('select', {}, details.models.map(m => el('option', {value: m.id}, m.label)), el('option', {value: ''}, C.model_other));
  const typed = el('input', {type: 'text', placeholder: 'provider/model-id', value: s.model || '', spellcheck: 'false'});
  pick.value = s.model && known.includes(s.model) ? s.model : s.model ? '' : details.recommended;
  const key = el('input', {type: 'password', autocomplete: 'off', placeholder: 'sk-…'});
  const keyNow = s.key.set ? el('span', {class: 'cloud-key'}, fill(s.key.source === 'environment' ? C.key_env : C.key_set, {tail: s.key.tail}), ' ',
    el('button', {type: 'button', class: 'text-action', onclick: () => { keyNow.hidden = true; key.hidden = false; key.focus(); }}, C.replace)) : null;
  key.hidden = Boolean(s.key.set);
  const budget = el('input', {type: 'number', min: '0.1', step: '0.5', value: String(s.budget_usd ?? 1)});
  const budgetCalls = el('input', {type: 'number', min: '1', step: '10', value: String(s.budget_calls ?? 200)});
  const resultLine = el('p', {class: 'cloud-result', role: 'status'}, s.last_test?.message ? `${s.last_test.ok ? '✓' : '✗'} ${s.last_test.message}` : '');
  const custom = field(C.base_url, baseUrl, provider.value !== 'custom');
  const typedField = field(C.model, typed, provider.value === 'openrouter' && pick.value !== '');
  const pickField = field(C.model, pick, provider.value !== 'openrouter');
  const keyField = el('div', {class: 'cloud-field'}, el('span', {class: 'label'}, C.key), keyNow, key);
  const budgetField = field(C.budget, budget), callsField = field(C.budget_calls, budgetCalls);
  let shown = provider.value;
  const sync = () => {
    const agent = isAgent(), chosen = agents.find(a => a.id === provider.value);
    if (provider.value !== shown) {
      // Another provider: the saved model and calls belong to the saved one
      // (an OpenRouter id given to claude --model fails).
      const saved = provider.value === s.provider;
      if (agent || s.kind === 'agent') typed.value = saved ? (s.model || '') : '';
      if (agent) budgetCalls.value = String(saved ? s.budget_calls : (chosen?.calls ?? 200));
      shown = provider.value;
      resultLine.textContent = saved && s.last_test?.message ? `${s.last_test.ok ? '✓' : '✗'} ${s.last_test.message}` : '';  // the last test was of another provider
    }
    acceptNote.textContent = needsAccept() ? fill(C.agent_accept, {name: chosen?.label || ''}) : '';
    acceptNote.hidden = !acceptNote.textContent;
    custom.hidden = provider.value !== 'custom'; pickField.hidden = provider.value !== 'openrouter';
    typedField.hidden = provider.value === 'openrouter' && pick.value !== '';
    typed.placeholder = agent ? C.model_agent_default : 'provider/model-id';
    keyField.hidden = agent; budgetField.hidden = agent; callsField.hidden = !agent; agentNote.hidden = !agent;
    agentLines.replaceChildren(...(chosen?.lines || []).map(line => el('li', {}, line)));
    codexBox.hidden = provider.value !== 'codex';
  };
  provider.addEventListener('change', sync);
  sync();
  pick.addEventListener('change', sync);
  const changes = () => {
    if (isAgent()) {
      const out = {provider: provider.value, model: typed.value.trim(), budget_calls: Math.round(Number(budgetCalls.value))};
      if (provider.value === 'codex') out.accept_codex_file_access = codexOk.checked;
      if (needsAccept()) out.accept_disclaimer = details.disclaimer.version;
      return out;
    }
    const out = {provider: provider.value, model: (provider.value === 'openrouter' && pick.value) || typed.value.trim(), budget_usd: Number(budget.value)};
    if (provider.value === 'custom') out.base_url = baseUrl.value.trim();
    if (!key.hidden && key.value.trim()) out.api_key = key.value.trim();
    return out;
  };
  const show = (ok, text) => { resultLine.textContent = `${ok ? '✓' : '✗'} ${text}`; resultLine.dataset.ok = String(ok); };
  let working = false;
  const run = async (button, job) => {
    if (working) return;
    working = true; button.disabled = true;
    const label = button.textContent; button.textContent = C.testing;
    try { await job(); } catch (e) { show(false, e.message); }
    finally { working = false; button.disabled = false; button.textContent = label; refresh(); }
  };
  const test = el('button', {type: 'button', class: 'text-action', onclick: () => run(test, async () => {
    await cloudPatch(changes());
    const r = await fetch('/api/cloud/test', {method: 'POST', headers: {'content-type': 'application/json'}, body: '{}'});
    const data = await r.json().catch(() => ({}));
    if (!r.ok) throw new Error(data.error || failed(r));
    show(data.ok, data.message);
  })}, C.test);
  const primary = el('button', {type: 'button', class: 'done', onclick: () => run(primary, async () => {
    const out = changes();
    if (enabling) { out.enabled = true; out.accept_disclaimer = details.disclaimer.version; }
    const saved = await cloudPatch(out);
    dialog.close();
    say(enabling ? fill(C.turned_on, {message: saved.cloud?.last_test?.message || ''}) : C.saved);
  })}, enabling ? C.turn_on : C.save);
  const night = details.night;
  const calls = details.calls || [];
  const dialog = modal(
    el('h2', {class: 'cloud-title'}, C.setup_title),
    field(C.provider, provider), agentNote, custom, pickField, typedField,
    keyField, budgetField, callsField,
    s.kind !== 'agent' && (s.cost_basis === 'list' || s.cost_basis === 'estimate')
      ? el('p', {class: 'muted cloud-note'}, s.cost_basis === 'list' ? C.budget_list : C.budget_estimate) : null,
    resultLine,
    el('div', {class: 'cloud-actions'},
      el('button', {type: 'button', class: 'text-action', onclick: () => dialog.close()}, C.cancel), test, primary),
    el('section', {class: 'cloud-calls'},
      el('p', {class: 'label'}, night ? fill(C.calls_title, {night: night.night}) : C.calls_none),
      night ? el('p', {class: 'muted'}, fill(C.calls_total, {calls: night.calls, spent: s.kind === 'agent' ? plural(night.tokens || 0, 'tokens') : !night.cost_known ? C.cost_unknown
        : night.estimated ? fill(C.cost_estimated, {spent: money(night.usd)}) : money(night.usd)})) : null,
      calls.length ? el('ul', {}, calls.map(call => el('li', {},
        el('span', {}, `${new Date(call.at * 1000).toLocaleTimeString('en-US', {hour: '2-digit', minute: '2-digit', hourCycle: 'h23'})} · ${call.purpose} · ${call.model}`),
        el('span', {class: 'muted'}, ` · ${plural(call.sent_chars, 'chars')} · ${!call.sent ? C.not_sent : call.cost_source === 'subscription' ? (!call.ok ? C.failed : plural((call.prompt_tokens || 0) + (call.completion_tokens || 0), 'tokens')) : (['list', 'estimate'].includes(call.cost_source) ? '≈ ' : '') + money(call.cost_usd)}${call.ok ? '' : call.cost_source === 'subscription' ? ` · ${call.error || ''}` : ` · ${call.error || C.failed}`}`),
        call.preview ? el('span', {class: 'cloud-preview'}, call.preview) : null))) : null));
}

// The site's paper: a one-time grayscale noise tile.
(() => {
  const paper = document.querySelector('.paper-grain'), tile = document.createElement('canvas'), side = 200;
  tile.width = tile.height = side;
  const ctx = tile.getContext('2d');
  if (!paper || !ctx) return;
  const grain = ctx.createImageData(side, side);
  let state = 846731;
  for (let i = 0; i < grain.data.length; i += 4) {
    state ^= state << 13; state ^= state >>> 17; state ^= state << 5;
    grain.data[i] = grain.data[i + 1] = grain.data[i + 2] = state & 255;
    grain.data[i + 3] = 255;
  }
  ctx.putImageData(grain, 0, 0);
  paper.style.backgroundImage = `url(${tile.toDataURL()})`;
})();
// Ask again 1.5 s after each answer, never while one is still coming: a
// slow answer must not pile requests up behind it.
async function poll() {
  await refresh();
  setTimeout(poll, 1500);
}
poll();
