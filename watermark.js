// ClearCut — Watermark Remover
// Upload / paste / drag an image and click Remove Watermark: the image is
// scanned, watermarks are detected automatically, and the marked area is
// rebuilt from the
// surrounding pixels with a multi-scale "smart fill" (pyramid inpainting):
// the image is repeatedly halved so colour information from around the
// watermark can flow into it, then each level is refined back up to full
// resolution with diffusion sweeps. Everything runs locally in the browser;
// no image is uploaded anywhere.
//
// The pure inpainting functions are exported for Node so they can be tested
// outside the browser (see the bottom of this file).

'use strict';

// ---------------------------------------------------------------------------
// Smart-fill inpainting (pure, no DOM)
// ---------------------------------------------------------------------------

// Grow the mask by `radius` pixels so the semi-transparent halo that usually
// surrounds a watermark is removed too. Separable box dilation.
function dilateMask(mask, width, height, radius) {
  if (radius <= 0) return mask.slice();
  const tmp = new Uint8Array(width * height);
  const out = new Uint8Array(width * height);
  for (let y = 0; y < height; y++) {
    const row = y * width;
    let count = 0;
    for (let x = -radius; x <= radius; x++) {
      if (x >= 0 && x < width && mask[row + x]) count++;
    }
    for (let x = 0; x < width; x++) {
      tmp[row + x] = count > 0 ? 1 : 0;
      const leave = x - radius;
      const enter = x + radius + 1;
      if (leave >= 0 && mask[row + leave]) count--;
      if (enter < width && mask[row + enter]) count++;
    }
  }
  for (let x = 0; x < width; x++) {
    let count = 0;
    for (let y = -radius; y <= radius; y++) {
      if (y >= 0 && y < height && tmp[y * width + x]) count++;
    }
    for (let y = 0; y < height; y++) {
      out[y * width + x] = count > 0 ? 1 : 0;
      const leave = y - radius;
      const enter = y + radius + 1;
      if (leave >= 0 && tmp[leave * width + x]) count--;
      if (enter < height && tmp[enter * width + x]) count++;
    }
  }
  return out;
}

// Diffusion sweeps: every unknown pixel moves toward the average of its
// four neighbours. Alternating sweep direction (Gauss-Seidel) converges
// much faster than plain Jacobi iteration.
function diffuse(level, sweeps) {
  const { width, height, rgb, known, unknown } = level;
  for (let sweep = 0; sweep < sweeps; sweep++) {
    const forward = sweep % 2 === 0;
    for (let n = 0; n < unknown.length; n++) {
      const idx = forward ? unknown[n] : unknown[unknown.length - 1 - n];
      const x = idx % width;
      const y = (idx - x) / width;
      let r = 0, g = 0, b = 0, count = 0;
      if (x > 0) { const j = (idx - 1) * 3; r += rgb[j]; g += rgb[j + 1]; b += rgb[j + 2]; count++; }
      if (x < width - 1) { const j = (idx + 1) * 3; r += rgb[j]; g += rgb[j + 1]; b += rgb[j + 2]; count++; }
      if (y > 0) { const j = (idx - width) * 3; r += rgb[j]; g += rgb[j + 1]; b += rgb[j + 2]; count++; }
      if (y < height - 1) { const j = (idx + width) * 3; r += rgb[j]; g += rgb[j + 1]; b += rgb[j + 2]; count++; }
      if (count > 0) {
        const j = idx * 3;
        rgb[j] = r / count; rgb[j + 1] = g / count; rgb[j + 2] = b / count;
      }
    }
    void known;
  }
}

// Fill every masked pixel of `data` (RGBA, modified in place) from the
// unmasked surroundings. Unmasked pixels are left exactly as they were.
// Returns the number of pixels filled.
function inpaintImageData(data, width, height, maskInput) {
  const mask = dilateMask(maskInput, width, height, 2);

  // Build the pyramid. Each level keeps the average colour of the known
  // pixels below it; a pixel is "known" if any child was known.
  const levels = [];
  {
    const rgb = new Float32Array(width * height * 3);
    const known = new Uint8Array(width * height);
    const unknown = [];
    for (let i = 0; i < width * height; i++) {
      rgb[i * 3] = data[i * 4];
      rgb[i * 3 + 1] = data[i * 4 + 1];
      rgb[i * 3 + 2] = data[i * 4 + 2];
      known[i] = mask[i] ? 0 : 1;
      if (!known[i]) unknown.push(i);
    }
    levels.push({ width, height, rgb, known, unknown });
  }
  if (levels[0].unknown.length === 0) return 0;

  while (levels.length < 14) {
    const prev = levels[levels.length - 1];
    if (prev.width <= 2 && prev.height <= 2) break;
    const w = Math.max(1, Math.ceil(prev.width / 2));
    const h = Math.max(1, Math.ceil(prev.height / 2));
    const rgb = new Float32Array(w * h * 3);
    const known = new Uint8Array(w * h);
    const unknown = [];
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        let r = 0, g = 0, b = 0, count = 0;
        for (let dy = 0; dy < 2; dy++) {
          for (let dx = 0; dx < 2; dx++) {
            const px = x * 2 + dx;
            const py = y * 2 + dy;
            if (px >= prev.width || py >= prev.height) continue;
            const pi = py * prev.width + px;
            if (!prev.known[pi]) continue;
            r += prev.rgb[pi * 3]; g += prev.rgb[pi * 3 + 1]; b += prev.rgb[pi * 3 + 2];
            count++;
          }
        }
        const i = y * w + x;
        if (count > 0) {
          rgb[i * 3] = r / count; rgb[i * 3 + 1] = g / count; rgb[i * 3 + 2] = b / count;
          known[i] = 1;
        } else {
          unknown.push(i);
        }
      }
    }
    levels.push({ width: w, height: h, rgb, known, unknown });
  }

  // Seed the coarsest level: unknown pixels start from the average known
  // colour, then diffusion spreads the surroundings into them.
  const coarse = levels[levels.length - 1];
  {
    let r = 0, g = 0, b = 0, count = 0;
    for (let i = 0; i < coarse.width * coarse.height; i++) {
      if (!coarse.known[i]) continue;
      r += coarse.rgb[i * 3]; g += coarse.rgb[i * 3 + 1]; b += coarse.rgb[i * 3 + 2];
      count++;
    }
    if (count === 0) { r = g = b = 128; count = 1; }
    for (const idx of coarse.unknown) {
      coarse.rgb[idx * 3] = r / count;
      coarse.rgb[idx * 3 + 1] = g / count;
      coarse.rgb[idx * 3 + 2] = b / count;
    }
    diffuse(coarse, 80);
  }

  // Walk back up: initialise each level's unknown pixels from the filled
  // level above (bilinear), then refine with diffusion at this resolution.
  for (let l = levels.length - 2; l >= 0; l--) {
    const level = levels[l];
    const above = levels[l + 1];
    for (const idx of level.unknown) {
      const x = idx % level.width;
      const y = (idx - x) / level.width;
      const fx = Math.min(above.width - 1, Math.max(0, ((x + 0.5) * above.width) / level.width - 0.5));
      const fy = Math.min(above.height - 1, Math.max(0, ((y + 0.5) * above.height) / level.height - 0.5));
      const x0 = Math.floor(fx), y0 = Math.floor(fy);
      const x1 = Math.min(above.width - 1, x0 + 1);
      const y1 = Math.min(above.height - 1, y0 + 1);
      const tx = fx - x0, ty = fy - y0;
      for (let c = 0; c < 3; c++) {
        const top = above.rgb[(y0 * above.width + x0) * 3 + c] * (1 - tx) +
                    above.rgb[(y0 * above.width + x1) * 3 + c] * tx;
        const bottom = above.rgb[(y1 * above.width + x0) * 3 + c] * (1 - tx) +
                       above.rgb[(y1 * above.width + x1) * 3 + c] * tx;
        level.rgb[idx * 3 + c] = top * (1 - ty) + bottom * ty;
      }
    }
    diffuse(level, l === 0 ? 50 : 30);
  }

  const full = levels[0];
  for (const idx of full.unknown) {
    data[idx * 4] = Math.round(Math.min(255, Math.max(0, full.rgb[idx * 3])));
    data[idx * 4 + 1] = Math.round(Math.min(255, Math.max(0, full.rgb[idx * 3 + 1])));
    data[idx * 4 + 2] = Math.round(Math.min(255, Math.max(0, full.rgb[idx * 3 + 2])));
    data[idx * 4 + 3] = 255;
  }
  return full.unknown.length;
}


// ---------------------------------------------------------------------------
// Automatic watermark detection (pure, no DOM)
// Watermarks are usually a semi-transparent white/black/grey overlay, so
// their pixels are (a) fairly neutral in colour, (b) clearly brighter or
// darker than their local surroundings, and (c) form text/logo-shaped
// clusters. We flag candidate pixels by local contrast, group them into
// components, keep the components that look like text or a logo, and — when
// several kept components line up like a line of text — extend along that
// line with a lower threshold to catch faint letters at the ends.
// Returns { mask, regions, coverage }.
// ---------------------------------------------------------------------------

function boxBlurGray(src, width, height, radius) {
  const integ = new Float64Array((width + 1) * (height + 1));
  for (let y = 0; y < height; y++) {
    let row = 0;
    for (let x = 0; x < width; x++) {
      row += src[y * width + x];
      integ[(y + 1) * (width + 1) + x + 1] = integ[y * (width + 1) + x + 1] + row;
    }
  }
  const out = new Float32Array(width * height);
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      const x0 = Math.max(0, x - radius), x1 = Math.min(width, x + radius + 1);
      const y0 = Math.max(0, y - radius), y1 = Math.min(height, y + radius + 1);
      const sum = integ[y1 * (width + 1) + x1] - integ[y0 * (width + 1) + x1] -
                  integ[y1 * (width + 1) + x0] + integ[y0 * (width + 1) + x0];
      out[y * width + x] = sum / ((x1 - x0) * (y1 - y0));
    }
  }
  return out;
}

function detectWithParams(data, width, height, p) {
  const total = width * height;
  const gray = new Float32Array(total);
  const spread = new Float32Array(total);
  for (let i = 0; i < total; i++) {
    const r = data[i * 4], g = data[i * 4 + 1], b = data[i * 4 + 2];
    gray[i] = 0.299 * r + 0.587 * g + 0.114 * b;
    spread[i] = Math.max(r, g, b) - Math.min(r, g, b);
  }
  const blurRadius = Math.max(8, Math.min(20, Math.round(width / 100)));
  const blur = boxBlurGray(gray, width, height, blurRadius);
  const isOverlayPixel = (i) =>
    (gray[i] >= p.brightMin || gray[i] <= p.darkMax) && spread[i] <= p.spreadMax;

  const cand = new Uint8Array(total);
  for (let i = 0; i < total; i++) {
    if (Math.abs(gray[i] - blur[i]) >= p.diff && isOverlayPixel(i)) cand[i] = 1;
  }

  const groupRadius = Math.max(2, Math.round(width / 400));
  const grouped = dilateMask(cand, width, height, groupRadius);
  const seen = new Uint8Array(total);
  const kept = [];
  const minCand = Math.max(40, Math.round(total * 0.00012));
  const minHeight = Math.max(11, Math.round(height * p.minHeightRatio));

  for (let s = 0; s < total; s++) {
    if (!grouped[s] || seen[s]) continue;
    const stack = [s];
    seen[s] = 1;
    const pixels = [];
    let candCount = 0, spreadSum = 0, diffSum = 0, graySum = 0;
    let minX = width, maxX = 0, minY = height, maxY = 0;
    while (stack.length) {
      const idx = stack.pop();
      pixels.push(idx);
      const x = idx % width;
      const y = (idx - x) / width;
      if (x < minX) minX = x;
      if (x > maxX) maxX = x;
      if (y < minY) minY = y;
      if (y > maxY) maxY = y;
      if (cand[idx]) {
        candCount++;
        spreadSum += spread[idx];
        graySum += gray[idx];
        diffSum += Math.abs(gray[idx] - blur[idx]);
      }
      for (let dy = -1; dy <= 1; dy++) {
        for (let dx = -1; dx <= 1; dx++) {
          const nx = x + dx, ny = y + dy;
          if (nx < 0 || ny < 0 || nx >= width || ny >= height) continue;
          const ni = ny * width + nx;
          if (grouped[ni] && !seen[ni]) { seen[ni] = 1; stack.push(ni); }
        }
      }
    }
    const bw = maxX - minX + 1;
    const bh = maxY - minY + 1;
    const fill = candCount / (bw * bh);
    const meanSpread = candCount ? spreadSum / candCount : 99;
    const meanDiff = candCount ? diffSum / candCount : 0;
    const keep =
      candCount >= minCand &&
      bw <= width * 0.55 &&
      bh >= minHeight && bh <= height * 0.17 &&
      fill >= p.fillMin &&
      (meanSpread <= p.meanSpreadMax ||
        (bh >= height * 0.06 && meanSpread <= p.meanSpreadMax + 8)) &&
      meanDiff >= p.meanDiffMin;
    if (keep) {
      kept.push({
        cx: (minX + maxX) / 2, cy: (minY + maxY) / 2, bw, bh,
        candCount, meanGray: candCount ? graySum / candCount : 0, meanDiff, meanSpread, pixels,
      });
    }
  }

  // Coherence: how much of the found area shares a similar height/colour,
  // like pieces of one watermark. Used to judge the relaxed passes.
  let coherence = 1;
  if (kept.length > 3) {
    const totalCand = kept.reduce((a, c) => a + c.candCount, 0);
    let bestArea = 0;
    for (const seed of kept) {
      const area = kept
        .filter((c) => c.bh >= seed.bh * 0.55 && c.bh <= seed.bh * 1.8 &&
                       Math.abs(c.meanGray - seed.meanGray) <= 50)
        .reduce((a, c) => a + c.candCount, 0);
      if (area > bestArea) bestArea = area;
    }
    coherence = totalCand ? bestArea / totalCand : 0;
  }
  const chosen = kept;

  const mask = new Uint8Array(total);
  for (const c of chosen) for (const px of c.pixels) mask[px] = 1;

  // Text-line extension: if chosen regions line up, sweep a band along the
  // line with a lower threshold to catch faint letters the first pass missed.
  if (chosen.length >= 3) {
    const mx = chosen.reduce((a, c) => a + c.cx, 0) / chosen.length;
    const my = chosen.reduce((a, c) => a + c.cy, 0) / chosen.length;
    let sxx = 0, syy = 0, sxy = 0;
    for (const c of chosen) {
      sxx += (c.cx - mx) ** 2;
      syy += (c.cy - my) ** 2;
      sxy += (c.cx - mx) * (c.cy - my);
    }
    const theta = 0.5 * Math.atan2(2 * sxy, sxx - syy);
    let ux = Math.cos(theta), uy = Math.sin(theta);
    const varU = sxx * ux * ux + 2 * sxy * ux * uy + syy * uy * uy;
    const varV = sxx * uy * uy - 2 * sxy * ux * uy + syy * ux * ux;
    if (varV > varU) { const t = ux; ux = -uy; uy = t; }
    const ts = chosen.map((c) => (c.cx - mx) * ux + (c.cy - my) * uy);
    const vs = chosen.map((c) => -(c.cx - mx) * uy + (c.cy - my) * ux);
    const resid = Math.sqrt(vs.reduce((a, v) => a + v * v, 0) / vs.length);
    const extent = Math.max(...ts) - Math.min(...ts);
    const halfThick = Math.max(...chosen.map((c) => c.bh)) * 0.85;
    if (resid < halfThick && extent > width * 0.07) {
      const tMin = Math.min(...ts) - extent * 0.55;
      const tMax = Math.max(...ts) + extent * 0.55;
      for (let y = 0; y < height; y++) {
        for (let x = 0; x < width; x++) {
          const t = (x - mx) * ux + (y - my) * uy;
          const v = -(x - mx) * uy + (y - my) * ux;
          if (t < tMin || t > tMax || Math.abs(v) > halfThick) continue;
          const i = y * width + x;
          if (Math.abs(gray[i] - blur[i]) >= p.diff * 0.5 && isOverlayPixel(i)) mask[i] = 1;
        }
      }
    }
  }

  const finalMask = dilateMask(mask, width, height, 2);
  let covered = 0;
  for (let i = 0; i < total; i++) if (finalMask[i]) covered++;
  const candTotal = chosen.reduce((a, c) => a + c.candCount, 0);
  return {
    mask: finalMask, regions: chosen.length, coverage: covered / total, coherence,
    meanDiff: candTotal ? chosen.reduce((a, c) => a + c.meanDiff * c.candCount, 0) / candTotal : 0,
    meanSpread: candTotal ? chosen.reduce((a, c) => a + c.meanSpread * c.candCount, 0) / candTotal : 99,
  };
}

// Try several sensitivity settings in order: standard first, then a strict
// pass for strong watermarks on busy photos, a relaxed pass for faint ones,
// and a pass that allows coloured logos. First sane result wins.
function detectWatermarkMask(data, width, height) {
  const passes = [
    { diff: 18, spreadMax: 42, brightMin: 160, darkMax: 115, fillMin: 0.15, meanSpreadMax: 26, meanDiffMin: 23, minHeightRatio: 0.021 },
    { diff: 30, spreadMax: 34, brightMin: 170, darkMax: 100, fillMin: 0.18, meanSpreadMax: 22, meanDiffMin: 34, minHeightRatio: 0.018 },
    { diff: 12, spreadMax: 58, brightMin: 145, darkMax: 132, fillMin: 0.12, meanSpreadMax: 40, meanDiffMin: 16, minHeightRatio: 0.016 },
    { diff: 30, spreadMax: 95, brightMin: 0, darkMax: 255, fillMin: 0.18, meanSpreadMax: 60, meanDiffMin: 36, minHeightRatio: 0.018 },
  ];
  const sane = (r) => r.regions > 0 && r.coverage >= 0.0005 && r.coverage <= 0.28;
  const standard = detectWithParams(data, width, height, passes[0]);
  const strict = detectWithParams(data, width, height, passes[1]);
  // The strict pass sometimes finds much more (e.g. outline-only text);
  // prefer it only when it clearly beats the standard pass.
  let best = standard;
  if (sane(strict) && (!sane(standard) ||
      (strict.regions >= 2 && strict.coverage >= standard.coverage * 2.5))) {
    best = strict;
  }
  if (sane(best)) return best;
  // Faint watermarks: relaxed pass, with a coverage cap against texture.
  const relaxed = detectWithParams(data, width, height, passes[2]);
  if (sane(relaxed) && relaxed.coverage <= 0.12) return relaxed;
  // Coloured logos: only when nothing else found anything, tightly capped.
  const coloured = detectWithParams(data, width, height, passes[3]);
  if (sane(coloured) && coloured.coverage <= 0.06 && coloured.regions <= 30) {
    return coloured;
  }
  return standard;
}

// ---------------------------------------------------------------------------
// Page behaviour (browser only)
// ---------------------------------------------------------------------------

function initWatermarkPage() {
  const $ = (id) => document.getElementById(id);
  const dropZone = $('dropZone');
  const fileInput = $('fileInput');
  const sampleBtn = $('sampleBtn');
  const statusEl = $('status');
  const stage = $('stage');
  const placeholder = $('stagePlaceholder');
  const imageCanvas = $('imageCanvas');
  const maskCanvas = $('maskCanvas');
  const brushTool = $('brushTool');
  const rectTool = $('rectTool');
  const eraserTool = $('eraserTool');
  const brushSize = $('brushSize');
  const brushSizeValue = $('brushSizeValue');
  const undoBtn = $('undoBtn');
  const clearMaskBtn = $('clearMaskBtn');
  const removeBtn = $('removeBtn');
  const manualRemoveBtn = $('manualRemoveBtn');
  const manualToggle = $('manualToggle');
  const manualPanel = $('manualPanel');
  const scanOverlay = $('scanOverlay');
  const compareBtn = $('compareBtn');
  const downloadBtn = $('downloadBtn');
  const presetBtns = Array.from(document.querySelectorAll('.preset-btn'));
  const themeToggle = $('themeToggle');

  const imageCtx = imageCanvas.getContext('2d', { willReadFrequently: true });
  const maskCtx = maskCanvas.getContext('2d', { willReadFrequently: true });

  const MAX_SIDE = 2048;
  let tool = 'brush';
  let hasImage = false;
  let hasSelection = false;
  let hasResult = false;
  let busy = false;
  let baseName = 'image';
  let originalCanvas = null; // first loaded image, for compare
  const undoStack = [];

  // --- Dark / light theme (shared with the background remover page) -------
  function applyTheme(theme) {
    document.documentElement.dataset.theme = theme;
    themeToggle.textContent = theme === 'dark' ? '☀️' : '🌙';
    try { localStorage.setItem('clearcut-theme', theme); } catch (e) { /* storage may be blocked */ }
  }
  let savedTheme = null;
  try { savedTheme = localStorage.getItem('clearcut-theme'); } catch (e) { /* ignore */ }
  applyTheme(savedTheme || (window.matchMedia('(prefers-color-scheme: dark)').matches ? 'dark' : 'light'));
  themeToggle.addEventListener('click', () => {
    applyTheme(document.documentElement.dataset.theme === 'dark' ? 'light' : 'dark');
  });

  function setStatus(message, isError) {
    statusEl.textContent = message;
    statusEl.classList.toggle('error', Boolean(isError));
  }

  function refreshButtons() {
    const tools = [brushTool, rectTool, eraserTool, brushSize, clearMaskBtn, ...presetBtns];
    tools.forEach((el) => { el.disabled = !hasImage || busy; });
    removeBtn.disabled = !hasImage || busy;
    manualRemoveBtn.disabled = !(hasImage && hasSelection) || busy;
    downloadBtn.disabled = !hasResult;
    compareBtn.disabled = !hasResult;
    undoBtn.disabled = undoStack.length === 0;
  }

  function copyCanvas(source) {
    const copy = document.createElement('canvas');
    copy.width = source.width;
    copy.height = source.height;
    copy.getContext('2d').drawImage(source, 0, 0);
    return copy;
  }

  // Remember the state before a change so Undo can restore it. Painting
  // only needs the mask; removing also needs the image.
  function pushUndo(includeImage) {
    undoStack.push({
      mask: copyCanvas(maskCanvas),
      image: includeImage ? copyCanvas(imageCanvas) : null,
      hasResult,
    });
    if (undoStack.length > 20) undoStack.shift();
    refreshButtons();
  }

  function selectionExists() {
    if (!hasImage) return false;
    const data = maskCtx.getImageData(0, 0, maskCanvas.width, maskCanvas.height).data;
    for (let i = 3; i < data.length; i += 16) {
      if (data[i] > 10) return true;
    }
    return false;
  }

  // --- Loading an image ----------------------------------------------------
  function showImage(img, name, note) {
    const scale = Math.min(1, MAX_SIDE / Math.max(img.naturalWidth, img.naturalHeight));
    const width = Math.max(1, Math.round(img.naturalWidth * scale));
    const height = Math.max(1, Math.round(img.naturalHeight * scale));
    imageCanvas.width = width;
    imageCanvas.height = height;
    maskCanvas.width = width;
    maskCanvas.height = height;
    imageCtx.drawImage(img, 0, 0, width, height);
    maskCtx.clearRect(0, 0, width, height);
    originalCanvas = copyCanvas(imageCanvas);
    placeholder.classList.add('hidden');
    imageCanvas.classList.remove('hidden');
    maskCanvas.classList.remove('hidden');
    hasImage = true;
    hasSelection = false;
    hasResult = false;
    undoStack.length = 0;
    baseName = (name || 'image').replace(/\.[^.]+$/, '') || 'image';
    refreshButtons();
    setStatus(
      'Loaded "' + name + '" (' + width + '×' + height + '). ' +
      'Now click "Remove Watermark" — it will scan and remove watermarks automatically.' +
      (note ? ' ' + note : '')
    );
  }

  function loadFile(file) {
    if (!file || !file.type.startsWith('image/')) {
      setStatus('Please choose an image file (PNG, JPG or WebP).', true);
      return;
    }
    if (file.size > 20 * 1024 * 1024) {
      setStatus('That image is larger than 20 MB. Please choose a smaller one.', true);
      return;
    }
    const url = URL.createObjectURL(file);
    const img = new Image();
    img.onload = () => { showImage(img, file.name); URL.revokeObjectURL(url); };
    img.onerror = () => { setStatus('Could not read that image.', true); URL.revokeObjectURL(url); };
    img.src = url;
  }

  dropZone.addEventListener('click', () => fileInput.click());
  dropZone.addEventListener('keydown', (e) => {
    if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); fileInput.click(); }
  });
  fileInput.addEventListener('change', () => loadFile(fileInput.files[0]));

  [dropZone, stage].forEach((zone) => {
    ['dragenter', 'dragover'].forEach((eventName) =>
      zone.addEventListener(eventName, (e) => { e.preventDefault(); zone.classList.add('dragging'); })
    );
    ['dragleave', 'drop'].forEach((eventName) =>
      zone.addEventListener(eventName, (e) => { e.preventDefault(); zone.classList.remove('dragging'); })
    );
    zone.addEventListener('drop', (e) => loadFile(e.dataTransfer.files[0]));
  });

  // Paste an image straight from the clipboard (Ctrl+V anywhere).
  document.addEventListener('paste', (e) => {
    const item = Array.from(e.clipboardData.items).find((i) => i.type.startsWith('image/'));
    if (item) loadFile(item.getAsFile());
  });

  // A generated demo picture with a corner watermark, so the tool can be
  // tried (and tested) without hunting for an image first.
  sampleBtn.addEventListener('click', () => {
    const canvas = document.createElement('canvas');
    canvas.width = 1200;
    canvas.height = 800;
    const ctx = canvas.getContext('2d');
    const sky = ctx.createLinearGradient(0, 0, 0, 800);
    sky.addColorStop(0, '#7dd3fc');
    sky.addColorStop(0.62, '#e0f2fe');
    sky.addColorStop(0.63, '#4ade80');
    sky.addColorStop(1, '#16a34a');
    ctx.fillStyle = sky;
    ctx.fillRect(0, 0, 1200, 800);
    ctx.fillStyle = '#fde047';
    ctx.beginPath(); ctx.arc(980, 150, 80, 0, Math.PI * 2); ctx.fill();
    ctx.fillStyle = '#ffffff';
    [[260, 150, 90], [360, 130, 70], [700, 110, 60]].forEach(([x, y, r]) => {
      ctx.beginPath(); ctx.arc(x, y, r, 0, Math.PI * 2); ctx.fill();
    });
    ctx.fillStyle = '#15803d';
    ctx.beginPath(); ctx.moveTo(0, 800); ctx.lineTo(420, 470); ctx.lineTo(820, 800); ctx.closePath(); ctx.fill();
    ctx.fillStyle = 'rgba(255,255,255,0.88)';
    ctx.font = 'bold 46px Arial, sans-serif';
    ctx.textAlign = 'right';
    ctx.fillText('© WATERMARK', 1160, 752);
    const img = new Image();
    img.onload = () => showImage(img, 'sample-image.png', 'Click "Remove Watermark" and watch it scan.');
    img.src = canvas.toDataURL('image/png');
  });

  // --- Tools ---------------------------------------------------------------
  function setTool(next) {
    tool = next;
    brushTool.classList.toggle('active', tool === 'brush');
    rectTool.classList.toggle('active', tool === 'rect');
    eraserTool.classList.toggle('active', tool === 'eraser');
  }
  brushTool.addEventListener('click', () => setTool('brush'));
  rectTool.addEventListener('click', () => setTool('rect'));
  eraserTool.addEventListener('click', () => setTool('eraser'));
  brushSize.addEventListener('input', () => { brushSizeValue.textContent = brushSize.value; });

  function pointerPos(e) {
    const rect = maskCanvas.getBoundingClientRect();
    return {
      x: ((e.clientX - rect.left) / rect.width) * maskCanvas.width,
      y: ((e.clientY - rect.top) / rect.height) * maskCanvas.height,
      scale: maskCanvas.width / rect.width,
    };
  }

  let drawing = false;
  let lastPos = null;
  let rectStart = null;
  let rectSnapshot = null;

  function paintDot(pos) {
    const radius = (Number(brushSize.value) / 2) * pos.scale;
    maskCtx.globalCompositeOperation = tool === 'eraser' ? 'destination-out' : 'source-over';
    maskCtx.fillStyle = 'rgba(239, 68, 68, 0.62)';
    maskCtx.beginPath();
    maskCtx.arc(pos.x, pos.y, radius, 0, Math.PI * 2);
    maskCtx.fill();
  }

  function paintLine(from, to) {
    maskCtx.globalCompositeOperation = tool === 'eraser' ? 'destination-out' : 'source-over';
    maskCtx.strokeStyle = 'rgba(239, 68, 68, 0.62)';
    maskCtx.lineWidth = Number(brushSize.value) * to.scale;
    maskCtx.lineCap = 'round';
    maskCtx.lineJoin = 'round';
    maskCtx.beginPath();
    maskCtx.moveTo(from.x, from.y);
    maskCtx.lineTo(to.x, to.y);
    maskCtx.stroke();
  }

  maskCanvas.addEventListener('pointerdown', (e) => {
    if (!hasImage || busy || manualPanel.classList.contains('hidden')) return;
    e.preventDefault();
    maskCanvas.setPointerCapture(e.pointerId);
    pushUndo(false);
    drawing = true;
    lastPos = pointerPos(e);
    if (tool === 'rect') {
      rectStart = lastPos;
      rectSnapshot = copyCanvas(maskCanvas);
    } else {
      paintDot(lastPos);
    }
  });

  maskCanvas.addEventListener('pointermove', (e) => {
    if (!drawing || !hasImage) return;
    const pos = pointerPos(e);
    if (tool === 'rect' && rectStart && rectSnapshot) {
      maskCtx.globalCompositeOperation = 'source-over';
      maskCtx.clearRect(0, 0, maskCanvas.width, maskCanvas.height);
      maskCtx.drawImage(rectSnapshot, 0, 0);
      maskCtx.fillStyle = 'rgba(239, 68, 68, 0.62)';
      maskCtx.fillRect(
        Math.min(rectStart.x, pos.x), Math.min(rectStart.y, pos.y),
        Math.abs(pos.x - rectStart.x), Math.abs(pos.y - rectStart.y)
      );
    } else {
      paintLine(lastPos, pos);
    }
    lastPos = pos;
  });

  function endStroke() {
    if (!drawing) return;
    drawing = false;
    rectStart = null;
    rectSnapshot = null;
    hasSelection = selectionExists();
    refreshButtons();
    if (hasSelection) setStatus('Selection ready. Click "Remove selected area" — or keep painting to cover the whole watermark.');
  }
  maskCanvas.addEventListener('pointerup', endStroke);
  maskCanvas.addEventListener('pointercancel', endStroke);

  presetBtns.forEach((btn) => {
    btn.addEventListener('click', () => {
      if (!hasImage) return;
      pushUndo(false);
      const w = maskCanvas.width;
      const h = maskCanvas.height;
      const boxW = w * 0.38;
      const boxH = h * 0.17;
      const marginX = w * 0.015;
      const marginY = h * 0.015;
      const preset = btn.dataset.preset;
      const x = preset.endsWith('right') ? w - marginX - boxW : marginX;
      const y = preset.startsWith('bottom') ? h - marginY - boxH : marginY;
      maskCtx.globalCompositeOperation = 'source-over';
      maskCtx.fillStyle = 'rgba(239, 68, 68, 0.62)';
      maskCtx.fillRect(x, y, boxW, boxH);
      maskCtx.strokeStyle = 'rgba(220, 38, 38, 0.95)';
      maskCtx.lineWidth = Math.max(2, w / 400);
      maskCtx.strokeRect(x, y, boxW, boxH);
      hasSelection = true;
      refreshButtons();
      setStatus('Corner selected. Adjust with the brush/eraser if needed, then click "Remove selected area".');
    });
  });

  clearMaskBtn.addEventListener('click', () => {
    if (!hasImage) return;
    pushUndo(false);
    maskCtx.clearRect(0, 0, maskCanvas.width, maskCanvas.height);
    hasSelection = false;
    refreshButtons();
    setStatus('Selection cleared. Paint over the watermark again.');
  });

  undoBtn.addEventListener('click', () => {
    const entry = undoStack.pop();
    if (!entry) return;
    maskCtx.globalCompositeOperation = 'source-over';
    maskCtx.clearRect(0, 0, maskCanvas.width, maskCanvas.height);
    maskCtx.drawImage(entry.mask, 0, 0);
    if (entry.image) {
      imageCtx.clearRect(0, 0, imageCanvas.width, imageCanvas.height);
      imageCtx.drawImage(entry.image, 0, 0);
      hasResult = entry.hasResult;
    }
    hasSelection = selectionExists();
    refreshButtons();
    setStatus('Undone.');
  });

  // --- Manual remove ---------------------------------------------------------
  manualToggle.addEventListener('click', () => {
    const opening = manualPanel.classList.contains('hidden');
    manualPanel.classList.toggle('hidden', !opening);
    manualToggle.setAttribute('aria-expanded', String(opening));
  });

  manualRemoveBtn.addEventListener('click', () => {
    if (!hasImage || !hasSelection) return;
    const width = imageCanvas.width;
    const height = imageCanvas.height;
    const maskData = maskCtx.getImageData(0, 0, width, height).data;
    const mask = new Uint8Array(width * height);
    let masked = 0;
    for (let i = 0; i < width * height; i++) {
      if (maskData[i * 4 + 3] > 10) { mask[i] = 1; masked++; }
    }
    if (masked === 0) {
      setStatus('Paint over the watermark first, then click Remove.', true);
      return;
    }
    if (masked > width * height * 0.65) {
      setStatus('That selection covers most of the image. Select only the watermark area for a good result.', true);
      return;
    }
    pushUndo(true);
    manualRemoveBtn.disabled = true;
    setStatus('Removing selected area…');
    // Let the status paint before the (synchronous) fill runs.
    setTimeout(() => {
      try {
        const imageData = imageCtx.getImageData(0, 0, width, height);
        inpaintImageData(imageData.data, width, height, mask);
        imageCtx.putImageData(imageData, 0, 0);
        maskCtx.clearRect(0, 0, width, height);
        hasSelection = false;
        hasResult = true;
        setStatus('Done. Download the cleaned PNG — or paint over another spot and remove again.');
      } catch (err) {
        console.error(err);
        setStatus('Something went wrong: ' + err.message, true);
      } finally {
        refreshButtons();
      }
    }, 30);
  });

  // --- Automatic remove: scan animation -> detect -> fill -> result --------
  const wait = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

  removeBtn.addEventListener('click', async () => {
    if (!hasImage || busy) return;
    busy = true;
    refreshButtons();
    maskCtx.clearRect(0, 0, maskCanvas.width, maskCanvas.height);
    hasSelection = false;
    scanOverlay.classList.remove('hidden');
    setStatus('Scanning image for watermarks…');
    const started = Date.now();
    try {
      await wait(80); // let the scan animation start before the heavy work
      const width = imageCanvas.width;
      const height = imageCanvas.height;
      // Detect on a downscaled copy so scanning stays fast on big images.
      const scale = Math.min(1, 1024 / Math.max(width, height));
      const aw = Math.max(1, Math.round(width * scale));
      const ah = Math.max(1, Math.round(height * scale));
      const analysis = document.createElement('canvas');
      analysis.width = aw;
      analysis.height = ah;
      const actx = analysis.getContext('2d', { willReadFrequently: true });
      actx.drawImage(imageCanvas, 0, 0, aw, ah);
      const detected = detectWatermarkMask(
        actx.getImageData(0, 0, aw, ah).data, aw, ah
      );
      // Keep the scan visible long enough to read as a scan.
      await wait(Math.max(0, 1800 - (Date.now() - started)));

      if (detected.regions === 0 || detected.coverage < 0.0005) {
        scanOverlay.classList.add('hidden');
        manualPanel.classList.remove('hidden');
        manualToggle.setAttribute('aria-expanded', 'true');
        setStatus('No watermark detected automatically. Paint over it with the brush below, then click "Remove selected area".', true);
        return;
      }
      if (detected.coverage > 0.4) {
        scanOverlay.classList.add('hidden');
        manualPanel.classList.remove('hidden');
        manualToggle.setAttribute('aria-expanded', 'true');
        setStatus('That looks like too much of the image to remove automatically. Paint over the watermark with the brush below instead.', true);
        return;
      }

      setStatus(
        'Found ' + detected.regions + ' watermark area' +
        (detected.regions === 1 ? '' : 's') + '. Removing…'
      );
      // Flash the detected areas in red so the user sees what was found.
      const flash = document.createElement('canvas');
      flash.width = aw;
      flash.height = ah;
      const fctx = flash.getContext('2d');
      const flashData = fctx.createImageData(aw, ah);
      for (let i = 0; i < aw * ah; i++) {
        if (!detected.mask[i]) continue;
        flashData.data[i * 4] = 239;
        flashData.data[i * 4 + 1] = 68;
        flashData.data[i * 4 + 2] = 68;
        flashData.data[i * 4 + 3] = 175;
      }
      fctx.putImageData(flashData, 0, 0);
      maskCtx.imageSmoothingEnabled = false;
      maskCtx.drawImage(flash, 0, 0, width, height);
      await wait(750);

      // Full-resolution mask from the flash canvas.
      const fullMaskData = maskCtx.getImageData(0, 0, width, height).data;
      const mask = new Uint8Array(width * height);
      for (let i = 0; i < width * height; i++) {
        if (fullMaskData[i * 4 + 3] > 10) mask[i] = 1;
      }
      pushUndo(true);
      const imageData = imageCtx.getImageData(0, 0, width, height);
      inpaintImageData(imageData.data, width, height, mask);
      imageCtx.putImageData(imageData, 0, 0);
      maskCtx.clearRect(0, 0, width, height);
      hasResult = true;
      scanOverlay.classList.add('hidden');
      setStatus('Done. Watermark removed automatically — download the cleaned PNG, or hold Compare to see the original.');
    } catch (err) {
      console.error(err);
      scanOverlay.classList.add('hidden');
      setStatus('Something went wrong: ' + err.message, true);
    } finally {
      busy = false;
      refreshButtons();
    }
  });

  // Hold to compare with the original image.
  let compareBackup = null;
  function compareStart(e) {
    if (!hasResult || !originalCanvas) return;
    e.preventDefault();
    compareBackup = copyCanvas(imageCanvas);
    imageCtx.drawImage(originalCanvas, 0, 0);
  }
  function compareEnd() {
    if (!compareBackup) return;
    imageCtx.drawImage(compareBackup, 0, 0);
    compareBackup = null;
  }
  compareBtn.addEventListener('pointerdown', compareStart);
  compareBtn.addEventListener('pointerup', compareEnd);
  compareBtn.addEventListener('pointerleave', compareEnd);
  compareBtn.addEventListener('pointercancel', compareEnd);

  downloadBtn.addEventListener('click', () => {
    if (!hasResult) return;
    imageCanvas.toBlob((blob) => {
      if (!blob) { setStatus('Could not create the download.', true); return; }
      const a = document.createElement('a');
      a.href = URL.createObjectURL(blob);
      a.download = baseName + '-clean.png';
      a.click();
      setTimeout(() => URL.revokeObjectURL(a.href), 4000);
    }, 'image/png');
  });

  refreshButtons();
}

if (typeof document !== 'undefined') {
  initWatermarkPage();
}

if (typeof module !== 'undefined' && module.exports) {
  module.exports = { inpaintImageData, dilateMask, detectWatermarkMask, detectWithParams };
}
