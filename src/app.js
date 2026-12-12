import * as faceapi from '@vladmandic/face-api/dist/face-api.esm.js';
import { ml_kem768 } from '@noble/post-quantum/ml-kem.js';

const $ = (id) => document.getElementById(id);
const video = $('video'), overlay = $('overlay'), stage = document.querySelector('.stage');
const status = (t) => { $('status').textContent = t; };
const fmt = (n) => n.toLocaleString('en-US');
const hex = (bytes) => Array.from(bytes, (b) => b.toString(16).padStart(2, '0')).join('');
const group3 = (s) => s.replace(/\B(?=(\d{3})+(?!\d))/g, ' ');
const ms = (t) => (t < 0.1 ? '<0.1' : t < 10 ? t.toFixed(1) : Math.round(t)) + ' ms';
const median = (a) => a.slice().sort((x, y) => x - y)[a.length >> 1];
async function bench(fn, n = 15) { await fn(); const t = []; for (let i = 0; i < n; i++) { const s = performance.now(); await fn(); t.push(performance.now() - s); } return median(t); }
const sleep = (t) => new Promise((r) => setTimeout(r, t));

let modelsReady = null;
let stream = null, looping = false, lastBox = null, mirrored = true;
let first = null; // { descriptor, hashBytes, bigDec }

// ---------- name field ----------
const nameEl = $('name');
const fitName = () => { nameEl.style.width = Math.max(2.5, (nameEl.value || nameEl.placeholder).length + 0.6) + 'ch'; };
nameEl.addEventListener('input', () => { fitName(); $('iam-name').textContent = nameEl.value.trim() || 'you'; });
fitName();

// ---------- models ----------
function loadModels() {
  if (!modelsReady) {
    modelsReady = (async () => {
      await faceapi.tf.ready();
      const url = './models';
      await Promise.all([
        faceapi.nets.tinyFaceDetector.loadFromUri(url),
        faceapi.nets.faceLandmark68TinyNet.loadFromUri(url),
        faceapi.nets.faceRecognitionNet.loadFromUri(url),
      ]);
    })();
  }
  return modelsReady;
}
const detOpts = () => new faceapi.TinyFaceDetectorOptions({ inputSize: 320, scoreThreshold: 0.45 });

// ---------- camera ----------
$('start').addEventListener('click', async () => {
  $('start').disabled = true;
  status('Starting camera and loading the face model (about 7 MB, once)…');
  try {
    const camP = navigator.mediaDevices.getUserMedia({ video: { facingMode: 'user', width: { ideal: 1280 }, height: { ideal: 960 } }, audio: false });
    const [s] = await Promise.all([camP, loadModels()]);
    stream = s;
    video.srcObject = stream;
    await video.play();
    status('');
    mirrored = true; stage.classList.remove('still', 'nomirror');
    show('s-cam');
    $('s-cam').scrollIntoView({ behavior: 'smooth', block: 'start' });
    loop();
  } catch (e) {
    console.error(e);
    status(e.name === 'NotAllowedError' ? 'Camera blocked. Allow it in your browser settings, or use a photo instead.' : 'Could not start the camera: ' + e.message);
    $('start').disabled = false;
  }
});

async function loop() {
  if (looping) return; looping = true;
  const ctx = overlay.getContext('2d');
  while (stream && looping) {
    if (video.readyState >= 2) {
      if (overlay.width !== video.videoWidth || overlay.height !== video.videoHeight) { overlay.width = video.videoWidth; overlay.height = video.videoHeight; }
      const det = await faceapi.detectSingleFace(video, detOpts());
      ctx.clearRect(0, 0, overlay.width, overlay.height);
      if (det) { lastBox = det.box; drawBox(ctx, det.box); $('hint').textContent = 'Face found. Hit Snap.'; $('snap').disabled = false; }
      else { lastBox = null; $('hint').textContent = 'Looking for a face…'; $('snap').disabled = true; }
    }
    await sleep(60);
  }
}

function drawBox(ctx, b) {
  const L = Math.min(b.width, b.height) * 0.22;
  ctx.strokeStyle = '#f5a524'; ctx.lineWidth = Math.max(3, b.width / 60); ctx.lineCap = 'round';
  const c = [[b.x, b.y, 1, 1], [b.x + b.width, b.y, -1, 1], [b.x, b.y + b.height, 1, -1], [b.x + b.width, b.y + b.height, -1, -1]];
  ctx.beginPath();
  for (const [x, y, dx, dy] of c) { ctx.moveTo(x + dx * L, y); ctx.lineTo(x, y); ctx.lineTo(x, y + dy * L); }
  ctx.stroke();
}

function grabFrame() {
  const c = document.createElement('canvas');
  c.width = video.videoWidth; c.height = video.videoHeight;
  c.getContext('2d').drawImage(video, 0, 0);
  return c;
}

let frozen = false;
$('snap').addEventListener('click', async () => {
  if (frozen) { retake(); return; }
  await process(grabFrame(), 1);
});
$('snap2').addEventListener('click', async () => {
  if (!stream) { $('file').click(); return; }
  await process(grabFrame(), 2);
});

// ---------- photo upload ----------
$('file').addEventListener('change', async (ev) => {
  const f = ev.target.files[0]; if (!f) return;
  status('Loading the face model (about 7 MB, once)…');
  await loadModels();
  status('');
  const img = new Image();
  img.src = URL.createObjectURL(f);
  await img.decode();
  const c = document.createElement('canvas');
  const scale = Math.min(1, 1280 / Math.max(img.width, img.height));
  c.width = Math.round(img.width * scale); c.height = Math.round(img.height * scale);
  c.getContext('2d').drawImage(img, 0, 0, c.width, c.height);
  URL.revokeObjectURL(img.src);
  ev.target.value = '';
  const which = first ? 2 : 1;
  if (which === 1) {
    show('s-cam'); stage.classList.add('still', 'nomirror'); $('snap').classList.add('hidden');
    overlay.width = c.width; overlay.height = c.height;
    overlay.getContext('2d').drawImage(c, 0, 0);
  }
  await process(c, which);
});

// ---------- the pipeline ----------
async function process(canvas, which) {
  const btn = which === 1 ? $('snap') : $('snap2');
  btn.disabled = true; const label = btn.textContent; btn.textContent = 'Reading face…';
  try {
    let res = await faceapi.detectSingleFace(canvas, detOpts()).withFaceLandmarks(true).withFaceDescriptor();
    // camera frames: if this exact frame missed (blink, motion blur), try a couple more
    for (let i = 0; !res && stream && !stage.classList.contains('nomirror') && i < 3; i++) {
      await sleep(120);
      canvas = grabFrame();
      res = await faceapi.detectSingleFace(canvas, detOpts()).withFaceLandmarks(true).withFaceDescriptor();
    }
    if (!res) { alertHint('No face found. Face the camera with good light and try again.'); return; }
    const descriptor = res.descriptor;
    const hashBytes = new Uint8Array(await crypto.subtle.digest('SHA-256', descriptor.buffer.slice(0)));
    const bigDec = BigInt('0x' + hex(hashBytes)).toString();
    if (which === 1) {
      if (stream && !stage.classList.contains('nomirror')) freezeStage(canvas, res.detection.box);
      first = { descriptor, hashBytes, bigDec };
      renderPixels(canvas, res.detection.box);
      show('s-pixels'); $('s-pixels').scrollIntoView({ behavior: 'smooth', block: 'start' });
      renderEmbedding(descriptor);
      renderHash(bigDec, hashBytes);
      show('s-embed'); show('s-hash'); show('s-lock'); show('s-end');
      runLocks(bigDec);
    } else {
      compare(descriptor, hashBytes, bigDec);
    }
  } catch (e) {
    console.error(e); alertHint('Something went wrong: ' + e.message);
  } finally {
    btn.disabled = false; btn.textContent = which === 1 ? (frozen ? 'Retake' : label) : 'Snap again';
  }
}

function alertHint(t) { $('hint').textContent = t; status(t); }

function freezeStage(canvas, box) {
  looping = false;
  stage.classList.add('still');
  overlay.width = canvas.width; overlay.height = canvas.height;
  const ctx = overlay.getContext('2d');
  ctx.drawImage(canvas, 0, 0);
  drawBox(ctx, box);
  $('hint').textContent = 'Got you.';
  frozen = true;
}

function retake() {
  stage.classList.remove('still');
  frozen = false; $('snap').textContent = 'Snap';
  loop();
}

function show(id) { $(id).classList.remove('hidden'); }

// ---------- 01 pixels ----------
function renderPixels(canvas, box) {
  $('px-count').textContent = fmt(canvas.width * canvas.height * 3);
  const pad = 0.3;
  const side = Math.min(canvas.width, canvas.height, Math.max(box.width, box.height) * (1 + pad));
  const cx = box.x + box.width / 2, cy = box.y + box.height / 2;
  const clamp = (v, lo, hi) => Math.min(hi, Math.max(lo, v));
  const sx = clamp(cx - side / 2, 0, canvas.width - side), sy = clamp(cy - side / 2, 0, canvas.height - side);
  const N = 32;
  const small = document.createElement('canvas'); small.width = small.height = N;
  const sctx = small.getContext('2d', { willReadFrequently: true });
  if (mirrored && !stage.classList.contains('nomirror')) { sctx.translate(N, 0); sctx.scale(-1, 1); }
  sctx.drawImage(canvas, sx, sy, side, side, 0, 0, N, N);
  const data = sctx.getImageData(0, 0, N, N).data;
  const m = $('mosaic'), mctx = m.getContext('2d');
  const cell = m.width / N;
  mctx.clearRect(0, 0, m.width, m.height);
  // reveal the grid row by row
  let row = 0;
  const step = () => {
    for (let x = 0; x < N; x++) {
      const i = (row * N + x) * 4;
      mctx.fillStyle = `rgb(${data[i]},${data[i + 1]},${data[i + 2]})`;
      mctx.fillRect(x * cell, row * cell, cell - 1, cell - 1);
    }
    if (++row < N) requestAnimationFrame(step);
  };
  step();
  // the raw numbers stream
  const nums = [];
  for (let i = 0; i < data.length && nums.length < 900; i += 4) nums.push(data[i], data[i + 1], data[i + 2]);
  const target = nums.join(' ');
  const pre = $('stream'); let k = 0;
  const type = () => { k = Math.min(target.length, k + 24); pre.textContent = target.slice(0, k); if (k < target.length) requestAnimationFrame(type); };
  type();
  const pick = (ev) => {
    const r = m.getBoundingClientRect();
    const x = Math.floor(((ev.clientX - r.left) / r.width) * N), y = Math.floor(((ev.clientY - r.top) / r.height) * N);
    if (x < 0 || y < 0 || x >= N || y >= N) return;
    const i = (y * N + x) * 4;
    setSwatch(data[i], data[i + 1], data[i + 2]);
    redraw(); mctx.strokeStyle = '#fff'; mctx.lineWidth = 2; mctx.strokeRect(x * cell, y * cell, cell - 1, cell - 1);
  };
  const redraw = () => { for (let y = 0; y < N; y++) for (let x = 0; x < N; x++) { const i = (y * N + x) * 4; mctx.fillStyle = `rgb(${data[i]},${data[i + 1]},${data[i + 2]})`; mctx.fillRect(x * cell, y * cell, cell - 1, cell - 1); } };
  m.onclick = pick; m.onmousemove = (ev) => { if (ev.buttons === 0) pick(ev); };
  const mid = ((N / 2) * N + N / 2) * 4;
  setSwatch(data[mid], data[mid + 1], data[mid + 2]);
}
function setSwatch(r, g, b) {
  $('swatch').style.background = `rgb(${r},${g},${b})`;
  $('rgb').textContent = `R ${r} · G ${g} · B ${b}`;
}

// ---------- 02 embedding ----------
function renderEmbedding(d) {
  const bars = $('bars');
  bars.innerHTML = '';
  const max = Math.max(...Array.from(d, Math.abs)) || 1;
  d.forEach((v, i) => {
    const b = document.createElement('div'); b.className = 'bar';
    const fill = document.createElement('i');
    const h = (Math.abs(v) / max) * 50;
    fill.style.background = v >= 0 ? 'var(--amber)' : 'var(--blue)';
    fill.style.height = '0%'; fill.style.top = '50%';
    b.appendChild(fill); bars.appendChild(b);
    setTimeout(() => { fill.style.height = h + '%'; fill.style.top = v >= 0 ? 50 - h + '%' : '50%'; }, 300 + i * 6);
  });
  $('vec').textContent = Array.from(d, (v) => (v >= 0 ? ' ' : '') + v.toFixed(4)).join('  ');
}

function compare(d2, hash2, big2) {
  const dist = faceapi.euclideanDistance(first.descriptor, d2);
  show('dist');
  const fill = $('meter-fill');
  fill.style.background = dist < 0.6 ? 'var(--green)' : 'var(--red)';
  requestAnimationFrame(() => { fill.style.width = Math.min(100, (dist / 1.0) * 100) + '%'; });
  $('dist-text').innerHTML = dist < 0.6
    ? `Distance <b class="mono">${dist.toFixed(2)}</b>. Different photo, different pixels, but the 128 numbers barely moved. The model still says <b>same person</b>.`
    : `Distance <b class="mono">${dist.toFixed(2)}</b>. That's over 0.6, so the model thinks this is <b>someone else</b>. (Or the angle was really extreme.)`;
  // hash comparison
  let bits = 0;
  for (let i = 0; i < 32; i++) { let x = first.hashBytes[i] ^ hash2[i]; while (x) { bits += x & 1; x >>= 1; } }
  let same = 0; const a = first.bigDec, b = big2;
  const marked = Array.from(b, (ch, i) => (a[i] === ch ? (same++, `<span class="same">${ch}</span>`) : ch)).join('');
  $('bignum2').innerHTML = marked;
  $('bitdiff').innerHTML = `${bits} of 256 bits flipped. The digits in green happen to match by pure chance (${same} of ${b.length}). Close faces, completely unrelated numbers. That's the whole point of a hash.`;
  show('twohash');
}

// ---------- 03 hash ----------
function renderHash(bigDec, hashBytes) {
  $('iam-name').textContent = nameEl.value.trim() || 'you';
  const el = $('bignum');
  const finalTxt = group3(bigDec);
  let t = 0;
  const roll = () => {
    t++;
    const reveal = Math.floor((t / 40) * finalTxt.length);
    el.textContent = finalTxt.slice(0, reveal) + finalTxt.slice(reveal).replace(/\d/g, () => Math.floor(Math.random() * 10));
    if (reveal < finalTxt.length) requestAnimationFrame(roll); else el.textContent = finalTxt;
  };
  setTimeout(roll, 400);
  $('hex').textContent = 'SHA-256: ' + hex(hashBytes);
  $('copy').onclick = async () => {
    const who = nameEl.value.trim();
    const txt = `Hi, I'm ${who || 'me'}. I am ${bigDec}. (what's your number? number.mridulmerges.ca)`;
    try { await navigator.clipboard.writeText(txt); $('copy').textContent = 'Copied'; } catch { $('copy').textContent = 'Copy failed'; }
    setTimeout(() => ($('copy').textContent = 'Copy my number'), 1500);
  };
}

// ---------- 04 locks ----------
function b64uToBytes(s) {
  s = s.replace(/-/g, '+').replace(/_/g, '/'); while (s.length % 4) s += '=';
  return Uint8Array.from(atob(s), (c) => c.charCodeAt(0));
}

async function runLocks(bigDec) {
  const msg = new TextEncoder().encode(bigDec);
  ['rsa-n', 'rsa-ct', 'kem-pk', 'kem-ct'].forEach((id) => ($(id).textContent = '…'));
  $('rsa-stat').textContent = 'Making a fresh 2048-bit RSA key…';
  $('kem-stat').textContent = '';
  await sleep(50);

  // RSA-OAEP, real, via the browser's Web Crypto
  let t0 = performance.now();
  const rsa = await crypto.subtle.generateKey({ name: 'RSA-OAEP', modulusLength: 2048, publicExponent: new Uint8Array([1, 0, 1]), hash: 'SHA-256' }, true, ['encrypt', 'decrypt']);
  const rsaGen = performance.now() - t0;
  const jwk = await crypto.subtle.exportKey('jwk', rsa.publicKey);
  const nDec = BigInt('0x' + hex(b64uToBytes(jwk.n))).toString();
  $('rsa-digits').textContent = nDec.length;
  const rsaCt = new Uint8Array(await crypto.subtle.encrypt({ name: 'RSA-OAEP' }, rsa.publicKey, msg));
  const rsaEnc = await bench(() => crypto.subtle.encrypt({ name: 'RSA-OAEP' }, rsa.publicKey, msg));
  const rsaBack = new TextDecoder().decode(await crypto.subtle.decrypt({ name: 'RSA-OAEP' }, rsa.privateKey, rsaCt));
  $('rsa-n').textContent = nDec;
  $('rsa-ct').textContent = hex(rsaCt);
  $('rsa-stat').textContent = `key made in ${ms(rsaGen)} · locked in ${ms(rsaEnc)} · ${rsaCt.length} bytes · friend unlocks it: ${rsaBack === bigDec ? '✓ matches' : '✗'}`;

  // ML-KEM-768 (FIPS 203) to agree on a key, then AES-GCM to lock the number
  $('kem-stat').textContent = 'Making a fresh ML-KEM-768 key…';
  await sleep(50);
  ml_kem768.keygen(); // warm up the JIT so the timing is fair
  t0 = performance.now();
  const kp = ml_kem768.keygen();
  const kemGen = performance.now() - t0;
  const lock = async () => {
    const { cipherText, sharedSecret } = ml_kem768.encapsulate(kp.publicKey);
    const aesKey = await crypto.subtle.importKey('raw', sharedSecret, 'AES-GCM', false, ['encrypt', 'decrypt']);
    const iv = crypto.getRandomValues(new Uint8Array(12));
    const box = new Uint8Array(await crypto.subtle.encrypt({ name: 'AES-GCM', iv }, aesKey, msg));
    return { cipherText, iv, box };
  };
  const { cipherText, iv, box } = await lock();
  const kemEnc = await bench(lock);
  const friendSecret = ml_kem768.decapsulate(cipherText, kp.secretKey);
  const friendKey = await crypto.subtle.importKey('raw', friendSecret, 'AES-GCM', false, ['decrypt']);
  const kemBack = new TextDecoder().decode(await crypto.subtle.decrypt({ name: 'AES-GCM', iv }, friendKey, box));
  $('kem-pk').textContent = hex(kp.publicKey.slice(0, 160)) + ' …';
  $('kem-ct').textContent = hex(cipherText.slice(0, 120)) + ' … ' + hex(box);
  $('kem-stat').textContent = `key made in ${ms(kemGen)} · locked in ${ms(kemEnc)} · ${cipherText.length + box.length + 12} bytes · friend unlocks it: ${kemBack === bigDec ? '✓ matches' : '✗'}`;

  const rows = [
    ['', 'RSA-2048', 'ML-KEM-768'],
    ['public key', '256 bytes', `${fmt(kp.publicKey.length)} bytes`],
    ['locked message', `${rsaCt.length} bytes`, `${fmt(cipherText.length)} bytes + your data`],
    ['make a key (just now)', ms(rsaGen), ms(kemGen)],
    ['lock a message', ms(rsaEnc), ms(kemEnc)],
    ['quantum computer', 'breaks it', 'no known attack'],
  ];
  $('cmp').innerHTML = rows.map((r, i) => r.map((c, j) => `<div class="${i === 0 || j === 0 ? 'h' : ''}">${c}</div>`).join('')).join('');
}

// ---------- reset ----------
$('again').addEventListener('click', () => {
  first = null;
  ['s-pixels', 's-embed', 's-hash', 's-lock', 's-end', 'dist', 'twohash'].forEach((id) => $(id).classList.add('hidden'));
  if (stream) { retake(); $('s-cam').scrollIntoView({ behavior: 'smooth' }); }
  else { $('s-cam').classList.add('hidden'); window.scrollTo({ top: 0, behavior: 'smooth' }); }
});

// warm the model download as soon as the page is idle
if ('requestIdleCallback' in window) requestIdleCallback(() => loadModels().catch(() => {}));
