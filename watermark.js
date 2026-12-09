// ClearCut — Watermark Remover
// Upload / paste / drag an image, paint over the watermark (brush, rectangle
// or a quick corner preset), and the marked area is rebuilt from the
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
    tools.forEach((el) => { el.disabled = !hasImage; });
    removeBtn.disabled = !(hasImage && hasSelection);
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
      'Now paint over the watermark, or use a quick-select corner button.' +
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
    img.onload = () => showImage(img, 'sample-image.png', 'The watermark is in the bottom-right corner — try Quick select → Bottom-right.');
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
    if (!hasImage) return;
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
    if (hasSelection) setStatus('Selection ready. Click "Remove Watermark" — or keep painting to cover the whole watermark.');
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
      setStatus('Corner selected. Adjust with the brush/eraser if needed, then click "Remove Watermark".');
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

  // --- Remove + download ----------------------------------------------------
  removeBtn.addEventListener('click', () => {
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
    removeBtn.disabled = true;
    setStatus('Removing watermark…');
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
  module.exports = { inpaintImageData, dilateMask };
}
