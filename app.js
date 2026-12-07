// ClearCut — Image Background Remover
// Two modes:
//  1. AI mode     -> @imgly/background-removal runs an ONNX model in the browser.
//                    The model downloads once (first run) and is then cached.
//  2. Manual mode -> flood-fill from the image edges, removing pixels whose
//                    colour is close to the background colour sampled from
//                    the corners. Works offline, best for solid backgrounds.

const dropZone = document.getElementById('dropZone');
const fileInput = document.getElementById('fileInput');
const modeSelect = document.getElementById('modeSelect');
const toleranceWrap = document.getElementById('toleranceWrap');
const tolerance = document.getElementById('tolerance');
const toleranceValue = document.getElementById('toleranceValue');
const removeBtn = document.getElementById('removeBtn');
const downloadBtn = document.getElementById('downloadBtn');
const statusEl = document.getElementById('status');
const progressWrap = document.getElementById('progressWrap');
const progressBar = document.getElementById('progressBar');
const originalImg = document.getElementById('originalImg');
const resultImg = document.getElementById('resultImg');
const resultBox = document.getElementById('resultBox');
const themeToggle = document.getElementById('themeToggle');
const editBgBtn = document.getElementById('editBgBtn');
const bgPanel = document.getElementById('bgPanel');
const bgColor = document.getElementById('bgColor');
const transparentBgBtn = document.getElementById('transparentBgBtn');

let currentFile = null;
let resultBlobUrl = null;
let downloadBg = null; // null = transparent, otherwise a CSS colour

// --- Dark / light theme ----------------------------------------------------
function applyTheme(theme) {
  document.documentElement.dataset.theme = theme;
  themeToggle.textContent = theme === 'dark' ? '☀️' : '🌙';
  try { localStorage.setItem('clearcut-theme', theme); } catch (e) { /* file:// may block storage */ }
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

function setProgress(ratio) {
  if (ratio === null) {
    progressWrap.classList.add('hidden');
    progressBar.style.width = '0';
  } else {
    progressWrap.classList.remove('hidden');
    progressBar.style.width = Math.round(ratio * 100) + '%';
  }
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
  currentFile = file;
  originalImg.src = URL.createObjectURL(file);
  resultImg.removeAttribute('src');
  removeBtn.disabled = false;
  downloadBtn.disabled = true;
  setStatus('Loaded "' + file.name + '". Now click "Remove BG".');
}

// --- Upload handling -------------------------------------------------------
dropZone.addEventListener('click', () => fileInput.click());
dropZone.addEventListener('keydown', (e) => {
  if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); fileInput.click(); }
});
fileInput.addEventListener('change', () => loadFile(fileInput.files[0]));

['dragenter', 'dragover'].forEach((eventName) =>
  dropZone.addEventListener(eventName, (e) => {
    e.preventDefault();
    dropZone.classList.add('dragging');
  })
);
['dragleave', 'drop'].forEach((eventName) =>
  dropZone.addEventListener(eventName, (e) => {
    e.preventDefault();
    dropZone.classList.remove('dragging');
  })
);
dropZone.addEventListener('drop', (e) => loadFile(e.dataTransfer.files[0]));

// Paste an image straight from the clipboard (Ctrl+V anywhere on the page).
document.addEventListener('paste', (e) => {
  const item = Array.from(e.clipboardData.items).find((i) => i.type.startsWith('image/'));
  if (item) loadFile(item.getAsFile());
});

// --- Controls --------------------------------------------------------------
modeSelect.addEventListener('change', () => {
  toleranceWrap.classList.toggle('hidden', modeSelect.value !== 'manual');
});
tolerance.addEventListener('input', () => {
  toleranceValue.textContent = tolerance.value;
});

// --- AI mode ---------------------------------------------------------------
async function removeWithAI(file) {
  setStatus('Loading AI model... (first run downloads the model, then it is cached)');
  const mod = await import('https://esm.sh/@imgly/background-removal@1.7.0');
  const removeBackground = mod.removeBackground || mod.default;
  if (typeof removeBackground !== 'function') {
    throw new Error('AI library did not load correctly.');
  }
  return removeBackground(file, {
    progress: (key, current, total) => {
      if (total > 0) {
        setProgress(current / total);
        setStatus('Working... ' + key + ' (' + Math.round((current / total) * 100) + '%)');
      }
    },
    output: { format: 'image/png', quality: 1 },
  });
}

// --- Manual colour mode ----------------------------------------------------
function removeWithColour(file, toleranceValueNum) {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.onload = () => {
      try {
        const canvas = document.createElement('canvas');
        canvas.width = img.naturalWidth;
        canvas.height = img.naturalHeight;
        const ctx = canvas.getContext('2d', { willReadFrequently: true });
        ctx.drawImage(img, 0, 0);

        const width = canvas.width;
        const height = canvas.height;
        const imageData = ctx.getImageData(0, 0, width, height);
        const data = imageData.data;

        const corners = [0, width - 1, (height - 1) * width, height * width - 1];
        let bgR = 0, bgG = 0, bgB = 0;
        for (const idx of corners) {
          bgR += data[idx * 4]; bgG += data[idx * 4 + 1]; bgB += data[idx * 4 + 2];
        }
        bgR /= 4; bgG /= 4; bgB /= 4;

        const colourDistance = (idx) => {
          const dr = data[idx * 4] - bgR;
          const dg = data[idx * 4 + 1] - bgG;
          const db = data[idx * 4 + 2] - bgB;
          return Math.sqrt(dr * dr + dg * dg + db * db);
        };

        const visited = new Uint8Array(width * height);
        const queue = [];
        const pushIfBackground = (idx) => {
          if (!visited[idx] && colourDistance(idx) <= toleranceValueNum) {
            visited[idx] = 1;
            queue.push(idx);
          }
        };

        for (let x = 0; x < width; x++) { pushIfBackground(x); pushIfBackground((height - 1) * width + x); }
        for (let y = 0; y < height; y++) { pushIfBackground(y * width); pushIfBackground(y * width + width - 1); }

        while (queue.length) {
          const idx = queue.pop();
          const dist = colourDistance(idx);
          const feather = Math.max(0, Math.min(1, (toleranceValueNum - dist) / (toleranceValueNum * 0.4)));
          data[idx * 4 + 3] = Math.round(data[idx * 4 + 3] * (1 - feather));

          const x = idx % width;
          const y = (idx - x) / width;
          if (x > 0) pushIfBackground(idx - 1);
          if (x < width - 1) pushIfBackground(idx + 1);
          if (y > 0) pushIfBackground(idx - width);
          if (y < height - 1) pushIfBackground(idx + width);
        }

        ctx.putImageData(imageData, 0, 0);
        canvas.toBlob((blob) => (blob ? resolve(blob) : reject(new Error('Could not create the result image.'))), 'image/png');
      } catch (err) {
        reject(err);
      }
    };
    img.onerror = () => reject(new Error('Could not read that image.'));
    img.src = URL.createObjectURL(file);
  });
}

// --- Main actions ----------------------------------------------------------
removeBtn.addEventListener('click', async () => {
  if (!currentFile) return;
  removeBtn.disabled = true;
  downloadBtn.disabled = true;
  setProgress(0);
  try {
    const blob = modeSelect.value === 'ai'
      ? await removeWithAI(currentFile)
      : await removeWithColour(currentFile, Number(tolerance.value));

    if (resultBlobUrl) URL.revokeObjectURL(resultBlobUrl);
    resultBlobUrl = URL.createObjectURL(blob);
    resultImg.src = resultBlobUrl;
    downloadBtn.disabled = false;
    setStatus('Done. Your transparent PNG is ready to download.');
  } catch (err) {
    console.error(err);
    setStatus(
      modeSelect.value === 'ai'
        ? 'AI mode failed (model could not load). Check your internet connection, or try Manual colour mode.'
        : 'Something went wrong: ' + err.message,
      true
    );
  } finally {
    removeBtn.disabled = false;
    setProgress(null);
  }
});

// --- Edit background colour -------------------------------------------------
editBgBtn.addEventListener('click', () => bgPanel.classList.toggle('hidden'));
bgColor.addEventListener('input', () => {
  downloadBg = bgColor.value;
  resultBox.classList.remove('checkerboard');
  resultBox.style.background = downloadBg;
});
transparentBgBtn.addEventListener('click', () => {
  downloadBg = null;
  resultBox.style.background = '';
  resultBox.classList.add('checkerboard');
});

downloadBtn.addEventListener('click', async () => {
  if (!resultBlobUrl) return;
  const baseName = (currentFile && currentFile.name ? currentFile.name : 'image').replace(/\.[^.]+$/, '');
  let href = resultBlobUrl;
  if (downloadBg) {
    const img = new Image();
    await new Promise((resolve, reject) => { img.onload = resolve; img.onerror = reject; img.src = resultBlobUrl; });
    const canvas = document.createElement('canvas');
    canvas.width = img.naturalWidth;
    canvas.height = img.naturalHeight;
    const ctx = canvas.getContext('2d');
    ctx.fillStyle = downloadBg;
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    ctx.drawImage(img, 0, 0);
    href = canvas.toDataURL('image/png');
  }
  const a = document.createElement('a');
  a.href = href;
  a.download = baseName + '-no-bg.png';
  a.click();
});
