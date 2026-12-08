/* Digital Image Processing Project - simple front-end (no external libraries) */
const $ = (s, r = document) => r.querySelector(s);
const $$ = (s, r = document) => [...r.querySelectorAll(s)];
const fmt = (v, nd = 2) => (v === null || v === undefined) ? '∞' : (typeof v === 'number' ? v.toFixed(nd) : v);
const S = { p: null, params: {}, meta: {}, token: 0 };

async function get(path, params = {}) {
  const qs = new URLSearchParams(Object.entries(params).filter(([, v]) => v !== undefined && v !== null)).toString();
  const r = await fetch(`/api/${path}?${qs}`);
  const j = await r.json();
  if (!r.ok || j.error) throw new Error(j.error || r.statusText);
  return j;
}
const pick = keys => Object.fromEntries(keys.filter(k => S.params[k] !== undefined).map(k => [k, S.params[k]]));

/* ---------- small HTML helpers ---------- */
const fig = (src, title, note = '', cls = '') =>
  `<figure class="fig ${cls}"><div class="imgwrap"><img src="${src}" alt="${title}"></div><figcaption><b>${title}</b><span>${note}</span></figcaption></figure>`;
const plot = src => `<div class="plot"><img src="${src}"></div>`;
const table = (head, rows) =>
  `<div class="tablewrap"><table><thead><tr>${head.map(h => `<th>${h}</th>`).join('')}</tr></thead><tbody>${
    rows.map(r => `<tr>${r.map(c => `<td>${c}</td>`).join('')}</tr>`).join('')}</tbody></table></div>`;
const stat = (v, l) => `<div class="stat"><b>${v}</b><span>${l}</span></div>`;
const sec = (title, body) => `<h3>${title}</h3>${body}`;
const note = t => `<p class="hint">${t}</p>`;
const holder = (id, text = 'Computing…') => `<div id="${id}" class="hint">${text}</div>`;
const list = items => `<div class="prose"><ul>${items.map(i => `<li>${i}</li>`).join('')}</ul></div>`;
const sub = t => `<h4 style="margin:16px 0 8px;color:var(--a)">${t}</h4>`;

document.addEventListener('click', e => {
  const img = e.target.closest('.fig img:not(.seedable), .plot img, .tile img');
  if (img) { const lb = $('#lightbox'); $('img', lb).src = img.src; lb.hidden = false; return; }
  if (e.target.closest('#lightbox')) $('#lightbox').hidden = true;
});
const loading = on => { $('#loader').hidden = !on; };

/* ---------- project definitions (controls only) ---------- */
const SEL = (id, label, options, value) => ({ id, type: 'select', label, options, value });
const RNG = (id, label, min, max, step, value) => ({ id, type: 'range', label, min, max, step, value });

const P = {
  1: { accent: ['#22d3ee', '#0891b2'], num: '01', title: 'Image Sharpening using the Laplacian',
    desc: 'Second-order derivative sharpening: enhanced = original − c × Laplacian response.',
    controls: m => [SEL('image', 'Test image', m.images.map(i => [i, i]), m.images[0]),
      SEL('kernel', 'Kernel size', Object.entries(m.kernels), 'lap4'),
      RNG('strength', 'Sharpening strength', 0, 3, 0.05, 0.5), RNG('gamma', 'Gamma value', 0.5, 2, 0.05, 1.0)] },
  2: { accent: ['#a78bfa', '#7c3aed'], num: '02', title: 'Morphological Closing',
    desc: 'Restoring small breaks and discontinuities in the characters of scanned documents.',
    controls: m => [SEL('image', 'Scanned document', m.images.map(i => [i, i]), m.images[0]),
      SEL('size', 'Structuring element size', m.sizes.map(s => [s, s + ' × ' + s]), 3)] },
  3: { accent: ['#fbbf24', '#f97316'], num: '03', title: 'Region Growing',
    desc: 'Seed-based segmentation of apples and oranges. Click on the fruit image to choose the seed pixel.',
    controls: m => [SEL('image', 'Fruit image', m.images.map(i => [i, i]), 'orange_real_commons'),
      SEL('criterion', 'Similarity criterion', Object.entries(m.criteria), 'lab'), RNG('tol', 'Similarity tolerance', 2, 100, 1, 34)] },
  4: { accent: ['#f472b6', '#db2777'], num: '04', title: 'Object Recognition using Moments',
    desc: 'Geometric moments, central moments and Hu invariants for five object categories.',
    controls: m => [SEL('cls', 'Object class', m.classes.map(c => [c, c]), 'leaf')] },
};

/* ---------- navigation ---------- */
function nav(n) {
  $$('#topnav button').forEach(b => b.classList.toggle('active', b.dataset.nav == n));
  if (n === 'home') { $('#home').hidden = false; $('#project').hidden = true; S.p = null; window.scrollTo(0, 0); return; }
  openProject(+n);
}
$('#topnav').addEventListener('click', e => { const b = e.target.closest('button'); if (b) nav(b.dataset.nav); });
$('#brand').addEventListener('click', e => { e.preventDefault(); nav('home'); });
$('#back').addEventListener('click', () => nav('home'));
$$('.card').forEach(c => c.addEventListener('click', () => nav(c.dataset.open)));

async function openProject(n) {
  S.p = n; S.params = {};
  const d = P[n];
  $('#home').hidden = true; $('#project').hidden = false;
  document.documentElement.style.setProperty('--a', d.accent[0]);
  $('#project').style.setProperty('--a', d.accent[0]); $('#project').style.setProperty('--a2', d.accent[1]);
  $('#pnum').textContent = d.num; $('#ptitle').textContent = d.title; $('#pdesc').textContent = d.desc;
  window.scrollTo(0, 0); loading(true);
  try { S.meta[n] = S.meta[n] || await get(`p${n}/meta`); }
  catch (e) { $('#content').innerHTML = `<div class="err">${e.message}</div>`; loading(false); return; }
  const defs = d.controls(S.meta[n]);
  defs.forEach(c => S.params[c.id] = c.value);
  $('#controls').innerHTML = defs.map(c => c.type === 'select'
    ? `<div class="ctl"><label>${c.label}</label><select data-id="${c.id}">${c.options.map(([v, t]) => `<option value="${v}" ${v == c.value ? 'selected' : ''}>${t}</option>`).join('')}</select></div>`
    : `<div class="ctl"><label>${c.label}<output>${c.value}</output></label><input type="range" data-id="${c.id}" min="${c.min}" max="${c.max}" step="${c.step}" value="${c.value}"></div>`).join('');
  let timer;
  $('#controls').oninput = e => {
    const id = e.target.dataset.id; if (!id) return;
    S.params[id] = e.target.value;
    if (e.target.type === 'range') $('output', e.target.closest('.ctl')).textContent = e.target.value;
    if (id === 'image') { delete S.params.fx; delete S.params.fy; }
    clearTimeout(timer); timer = setTimeout(render, e.target.type === 'range' ? 300 : 10);
  };
  render();
}

async function render() {
  const tok = ++S.token, box = $('#content');
  loading(true);
  try {
    await PAGES[S.p](box, () => tok === S.token);
  } catch (e) { if (tok === S.token) box.innerHTML = `<div class="err">Error: ${e.message}</div>`; }
  finally { if (tok === S.token) loading(false); }
}
/* run an async part and write the result into a placeholder (ignored if the page changed meanwhile) */
async function fill(id, ok, fn) {
  try { const html = await fn(); if (ok() && $('#' + id)) { $('#' + id).className = ''; $('#' + id).innerHTML = html; } }
  catch (e) { if (ok() && $('#' + id)) $('#' + id).innerHTML = `<div class="err">${e.message}</div>`; }
}

/* ================================================================== PROJECT 1 */
async function page1(box, ok) {
  const r = await get('p1/run', pick(['image', 'kernel', 'strength', 'gamma']));
  if (!ok()) return;
  const a = r.metrics.input, b = r.metrics.sharpened, im = r.images;
  box.innerHTML = `<div class="fade">
    <div class="verdict ${r.verdict.status}"><span>${r.verdict.status === 'good' ? '✅' : '⚠️'}</span><p>${r.verdict.text}</p></div>
    ${sec('1. Original and enhanced images', `<div class="grid g3">
      ${fig(im.original, 'Original image (colour)', `${r.size[0]}×${r.size[1]}`)}
      ${fig(im.gray, 'Grayscale image', 'used for processing')}
      ${fig(im.laplacian, 'Laplacian response', 'mid-gray = 0, edges = light/dark pairs')}
      ${fig(im.sharpened, 'Enhanced image (gray)', `original − ${S.params.strength} × Laplacian`)}
      ${fig(im.colour, 'Enhanced image (colour)', 'sharpened on the luminance channel')}</div>`)}
    ${sec('2. Histogram comparison', plot(r.hist) + note('Left: histograms of the original and the enhanced image. Right: histogram of the Laplacian response; almost all pixels are near 0 and only edges have large values.'))}
    ${sec('3. Experiments with different parameters', holder('p1exp'))}
    ${sec('4. Quantitative comparison (original vs enhanced)', table(['Measure', 'Value'], [
      ['MSE', fmt(b.mse)], ['PSNR (dB)', fmt(b.psnr)], ['SSIM', fmt(b.ssim, 4)],
      ['Sharpness (variance of Laplacian): original → enhanced', `${fmt(a.sharp, 1)} → ${fmt(b.sharp, 1)}`],
      ['Mean gradient magnitude: original → enhanced', `${fmt(a.grad)} → ${fmt(b.grad)}`]]) +
      note('MSE / PSNR / SSIM measure how much the enhanced image differs from the original (SSIM = 1 means identical). Sharpness and gradient measure how strong the edges became.'))}
    ${holder('p1sum', '')}
    ${sec('6. Why the technique improves — or fails to improve — the image', list([
      '<b>Improves:</b> the Laplacian (second derivative) is large only at edges and fine detail. Subtracting it makes the dark side of an edge darker and the bright side brighter, so edges look sharper. Sharpness and gradient values rise.',
      '<b>Fails when the strength is too high:</b> edges overshoot and form bright/dark halos; SSIM and PSNR fall quickly (see the strength experiment).',
      '<b>Fails on noisy images:</b> noise is also high-frequency, and a second derivative amplifies it. Larger kernels (5×5, 7×7) smooth first, so they react less to noise but sharpen less.',
      '<b>Gamma</b> changes brightness/contrast (it moves the histogram); it does not sharpen edges.',
      'An image that is already sharp gains little, and a too-strong Laplacian only exaggerates its noise.']))}
  </div>`;
  fill('p1exp', ok, async () => {
    const e = await get('p1/experiments', pick(['image', 'kernel', 'strength', 'gamma']));
    return e.groups.map(g => sub(g.title) + `<div class="grid g3">${g.items.map(x =>
      `<div class="tile"><img src="${x.image}"><h4>${x.label}</h4><div class="meta"><span>MSE</span><b>${fmt(x.mse)}</b><span>PSNR</span><b>${fmt(x.psnr)} dB</b><span>SSIM</span><b>${fmt(x.ssim, 3)}</b><span>Sharpness</span><b>${fmt(x.sharp, 0)}</b></div></div>`).join('')}</div>`).join('');
  });
  fill('p1sum', ok, async () => {
    const s = await get('p1/summary', pick(['kernel', 'strength', 'gamma']));
    return sec('5. All test images (current parameters)', table(['Image', 'MSE', 'PSNR (dB)', 'SSIM', 'Sharpness before → after'],
      s.rows.map(x => [`<img class="th" src="${x.thumb}">${x.image}`, fmt(x.mse), fmt(x.psnr), fmt(x.ssim, 3), `${fmt(x.sharp_in, 0)} → ${fmt(x.sharp_out, 0)}`])));
  });
}

/* ================================================================== PROJECT 2 */
async function page2(box, ok) {
  const r = await get('p2/run', pick(['image', 'size']));
  if (!ok()) return;
  const a = r.before, b = r.after, im = r.images;
  box.innerHTML = `<div class="fade">
    ${sec('1. Original, preprocessed and final output', `<div class="grid g3">
      ${fig(im.original, 'Original scanned image', `${r.size[0]}×${r.size[1]}`)}
      ${fig(im.gray, 'Preprocessed: grayscale')}
      ${fig(im.binary, 'Preprocessed: binary image with broken strokes', 'adaptive threshold + small gaps in the characters')}
      ${fig(im.closed, 'Final output after closing', `ellipse ${S.params.size}×${S.params.size} structuring element`)}
      </div>`)}
    ${sec('2. Experiments with structuring element sizes', `
      ${table(['Structuring element size (ellipse)', 'Object count', 'Foreground pixels', 'Small fragments', 'Holes'], r.sweep.map(x =>
        [`${x.size}×${x.size}`, x.comps, x.fg.toLocaleString(), x.fragments, x.holes]))}`)}
    ${sec('3. How the structuring element affects the result', list([
      '<b>Size:</b> the element must be larger than the gap to bridge it. A bigger element repairs more breaks, but it also fills the small holes inside letters (e, a, o) and joins neighbouring characters, so the object count drops too far.',
      'Closing = dilation followed by erosion, so strokes keep their original thickness after the gaps are filled.']))}
    ${sec('4. Comparison before and after closing', table(['Measure', 'Before', 'After'], [
      ['Object count (connected components)', a.comps, b.comps], ['Foreground pixel count', a.fg.toLocaleString(), b.fg.toLocaleString()],
      ['Connectivity: small broken fragments (< 30 px)', a.fragments, b.fragments], ['Connectivity: holes in characters', a.holes, b.holes]]) +
      note('Fewer objects and fragments mean the broken characters have been re-connected.'))}
    ${holder('p2sum', '')}
  </div>`;
  fill('p2sum', ok, async () => {
    const s = await get('p2/summary', pick(['size']));
    return sec('5. All test images', table(['Image', 'Objects before', 'Objects after', 'Foreground px before', 'Foreground px after', 'Fragments before', 'Fragments after'],
      s.rows.map(x => [`<img class="th" src="${x.thumb}">${x.image}`, x.before.comps, x.after.comps, x.before.fg.toLocaleString(), x.after.fg.toLocaleString(), x.before.fragments, x.after.fragments])));
  });
}

/* ================================================================== PROJECT 3 */
async function page3(box, ok) {
  const r = await get('p3/run', pick(['image', 'criterion', 'tol', 'fx', 'fy']));
  if (!ok()) return;
  const im = r.images, p = r.props, c = r.compare;
  box.innerHTML = `<div class="fade">
    ${sec('1. Segmented fruit and estimated pixel area', `
      <div class="stats">${stat(p.area.toLocaleString() + ' px', 'Estimated fruit area')}${stat(`${r.seed.x}, ${r.seed.y}`, 'Seed pixel (x, y)')}</div>
      <p class="hint" style="margin-top:14px">Click on the original image to place the seed (yellow marker). <button class="btn ghost" id="resetseed" style="padding:3px 12px;margin-left:8px">Reset seed</button></p>
      <div class="grid g3">${fig(im.original, 'Original image', 'click to select the seed', 'seedfig')}${fig(im.preprocessed, 'Preprocessed image', 'Gaussian smoothing')}
      ${fig(im.segmented, 'Segmented fruit')}</div>`)}
    ${c ? sec('2. Comparison with the manually annotated reference', `<div class="grid g2">${fig(im.error, 'Pixel comparison', 'green = correct, red = extra, blue = missed')}
      <div class="stats" style="align-content:start">${stat((c.iou * 100).toFixed(1) + '%', 'IoU')}${stat((c.dice * 100).toFixed(1) + '%', 'Dice')}${stat((c.precision * 100).toFixed(1) + '%', 'Precision')}${stat((c.recall * 100).toFixed(1) + '%', 'Recall')}${stat(c.gt_area.toLocaleString() + ' px', 'Reference area')}${stat((c.area_error > 0 ? '+' : '') + c.area_error + '%', 'Area error')}</div></div>`) : ''}
    ${sec('3. Experiments with different parameters', holder('p3exp'))}
    ${sec('4. All test images', holder('p3sum'))}
    ${sec('5. Limitations of the method', list([
      '<b>Lighting:</b> the tolerance is fixed, so dim light, over-exposure or an illumination gradient can move part of the fruit outside the accepted range and make the region incomplete.',
      '<b>Noise:</b> noisy pixels can create holes or small leaks. Gaussian smoothing can reduce some noise, but strong noise lowers accuracy.',
      '<b>Similar colours:</b> if the fruit colour is close to the background, a large tolerance can leak into the background.',
      '<b>Overlapping objects:</b> two touching fruits of the same colour can be segmented as one region, because no edge information is used .',
      '<b>Seed position:</b> a seed on a highlight, in a shadow or on the background gives a different or wrong region.']))}
  </div>`;
  const img = $('.seedfig img', box); img.classList.add('seedable');
  img.onclick = e => { const bb = img.getBoundingClientRect(); S.params.fx = ((e.clientX - bb.left) / bb.width).toFixed(4); S.params.fy = ((e.clientY - bb.top) / bb.height).toFixed(4); render(); };
  $('#resetseed').onclick = () => { delete S.params.fx; delete S.params.fy; render(); };

  const expPromise = get('p3/experiments', pick(['image', 'criterion', 'tol']));
  fill('p3exp', ok, async () => {
    const e = await expPromise;
    if (!e.available) return note('No reference annotation is available for this image.');
    return `${sub('Similarity tolerance and criterion')}
      ${table(['Criterion', 'Best tolerance', 'Best IoU'], e.criteria.map(x => [x.criterion, x.best_tol, fmt(x.best_iou, 3)]))}
      ${sub('Marker (seed) selection')}
      <div class="grid" style="grid-template-columns:minmax(240px,340px) 1fr;align-items:start">${fig(e.seed_map, 'Seed positions tested', 'numbers match the table')}
      ${table(['#', 'Seed position', 'IoU', 'Area (px)'], e.seeds.map((x, i) => [i + 1, x.seed, fmt(x.iou, 3), x.area.toLocaleString()]))}</div>`;
  });
  fill('p3sum', ok, async () => {
    const s = await get('p3/summary', pick(['criterion', 'tol']));
    return table(['Image', 'Area (px)', 'IoU', 'Dice'],
      s.rows.map(x => [`<img class="th" src="${x.thumb}" style="height:46px">${x.image}`, x.area.toLocaleString(), x.compare ? fmt(x.compare.iou, 3) : '–', x.compare ? fmt(x.compare.dice, 3) : '–'])) +
      note('Compare the real apple and orange examples; their light backgrounds make the effect of similarity tolerance easy to inspect.');
  });
}

/* ================================================================== PROJECT 4 */
async function page4(box, ok) {
  const r = await get('p4/inspect', pick(['cls']));
  if (!ok()) return;
  const im = r.images;
  box.innerHTML = `<div class="fade">
    ${sec(`2. Pipeline and extracted features — ${S.params.cls}`, `
      <div class="grid g5">${fig(im.original, 'Original image')}${fig(im.gray, 'Grayscale')}${fig(im.threshold, 'Thresholded', `Otsu T = ${r.otsu}`)}${fig(im.mask, 'Segmented object', 'after opening / closing')}${fig(im.features, 'Extracted features', 'segmented object contour')}</div>
      <div class="grid g2" style="margin-top:16px;align-items:start">
        <div>${table(['Moment', 'Value'], [['Area m00', r.area.toLocaleString()], ['Centroid (x, y)', r.centroid.join(', ')], ['mu20', r.central.mu20], ['mu02', r.central.mu02], ['mu11', r.central.mu11], ['eta20', r.normalised.nu20], ['eta02', r.normalised.nu02]])}</div>
        <div>${table(['Hu invariant', 'Value', 'log form'], r.hu.map((v, i) => [`h${i + 1}`, v.toExponential(3), fmt(r.hu_log[i], 3)]))}</div>
        </div>`)}
    ${sec('3. Comparison of descriptors for different objects', holder('p4desc'))}
    ${sec('4. Classification and evaluation', holder('p4cls'))}
    ${sec('5. Effect of translation, rotation and scaling', holder('p4inv'))}
  </div>`;
  fill('p4desc', ok, async () => {
    const d = await get('p4/descriptors');
    return table(['Object', ...[1, 2, 3, 4, 5, 6, 7].map(i => `h${i}`)], d.table.map(t => [t.cls, ...t.mean.map((m, i) => `${m} <span class="neu">±${t.std[i]}</span>`)])) +
      note('Mean ± standard deviation of the Hu invariants (log scale) over all samples of each class. Objects whose error bars do not overlap can be told apart.');
  });
  fill('p4cls', ok, async () => {
    const c = await get('p4/classify');
    return `<p>Matching mechanism: each test object is assigned the class of its nearest training object (1-nearest-neighbour) in the space of the first 5 Hu invariants (standardised).</p>
      <div class="stats">${stat((c.accuracy * 100).toFixed(1) + '%', 'Accuracy')}${stat((c.error * 100).toFixed(1) + '%', 'Classification error')}${stat((c.macro_precision * 100).toFixed(1) + '%', 'Precision (average)')}${stat((c.macro_recall * 100).toFixed(1) + '%', 'Recall (average)')}</div>
      ${table(['Class', 'Precision', 'Recall', 'Test images'], c.per_class.map(x => [x.cls, fmt(x.precision, 3), fmt(x.recall, 3), x.support]))}`;
  });
  fill('p4inv', ok, async () => {
    const v = await get('p4/invariance', pick(['cls']));
    const cell = (x, rel, i) => `${x}${i ? ` <span class="${rel < 5 ? 'up' : rel < 25 ? 'neu' : 'down'}">(${rel > 999 ? '>999' : rel}%)</span>` : ''}`;
    setTimeout(async () => {
      try {
        const b = await get('p4/robustness');
        if (ok() && $('#p4rob')) {
          $('#p4rob').className = '';
          $('#p4rob').innerHTML = plot(b.figure) + table(['Descriptor', ...b.tests], b.families.map(f => [f, ...b.tests.map(t => `${(b.acc[f][t] * 100).toFixed(0)}%`)])) +
            note('Only the Hu moment invariants stay accurate when objects are rotated, scaled and translated.');
        }
      } catch (e) { if ($('#p4rob')) $('#p4rob').innerHTML = `<div class="err">${e.message}</div>`; }
    }, 0);
    return `<div class="grid g5">${v.tiles.map((t, i) => fig(t, v.poses[i])).join('')}</div>
      ${sub(`Descriptor values for the same ${v.cls} in each pose (change relative to the reference in brackets)`)}
      ${table(['Descriptor', ...v.poses], v.rows.map(x => [x.name, ...x.values.map((val, i) => cell(val.toExponential(2), i ? x.rel[i - 1] : 0, i))]))}
      ${note('Raw moments change with translation and scale. Central moments ignore translation. Normalised central moments ignore translation and scale. Hu invariants h1, h2 stay almost constant under translation, rotation and scaling. (Choose leaf, banana or key: for a round orange h2 is almost 0.)')}
      ${sub('Recognition accuracy under transformation (trained on the normal pose only)')}<div id="p4rob" class="hint">Computing…</div>`;
  });
}

const PAGES = { 1: page1, 2: page2, 3: page3, 4: page4 };
