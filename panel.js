// Both proposals share a live display and controls. Changing the case never remounts the canvas.
const $ = id => document.getElementById(id);
const icons = {
  sound: '<path d="M11 4 5 9H2v6h3l6 5Z"/><path class="waves" d="M15 8q4 4 0 8m3-11q7 7 0 14"/><path class="mute" d="m16 10 5 5m0-5-5 5"/>',
  sun: '<circle cx="12" cy="12" r="4"/><path d="M12 1v3m0 16v3M1 12h3m16 0h3M4 4l2 2m12 12 2 2M4 20l2-2M18 6l2-2"/>',
  disk: '<path d="M3 3h15l3 3v15H3zM7 3v6h9V3m1 18v-8H7v8"/>',
  reset: '<path d="M3 4v6h6M3.5 9a9 9 0 1 1 .2 7"/>',
  full: '<path d="M3 9V3h6m6 0h6v6m0 6v6h-6m-6 0H3v-6"/>',
  save: '<path d="M12 3v12m-5-5 5 5 5-5M3 16v5h18v-5"/>',
  close: '<path d="m5 5 14 14M5 19 19 5"/>',
  mouse: '<rect x="5" y="2" width="14" height="20" rx="7"/><path d="M12 6v4"/>',
  monitor: '<rect x="2" y="3" width="20" height="14" rx="3"/><path d="M8 21h8m-4-4v4"/>',
  studio: '<rect x="2" y="4" width="20" height="16" rx="2"/><path d="M15 4v16"/>',
};
const icon = name => `<svg class="icon" aria-hidden="true" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">${icons[name]}</svg>`;

function disk(id, letter, file, accept) {
  return `<div class="disk">
    <label title="Mount an image in drive ${letter}">
      ${driveArt(id)}
      <span><b>Drive ${letter}</b><small id="${id}-name">${file}</small></span>
      <input id="file-${id}" type="file" accept="${accept}" aria-label="Mount drive ${letter}">
    </label>
    <button id="btn-save-${letter.toLowerCase()}" title="Save drive ${letter}" aria-label="Save drive ${letter}">${icon('save')}</button>
  </div>`;
}

function dial(id, name, value) {
  return `<label class="dial">
    <span class="caption">${name}</span>
    <input type="range" id="${id}" aria-label="${name}" min="0" max="100" value="${value}">
  </label>`;
}

const preview = location.protocol === 'file:';
document.body.insertAdjacentHTML('afterbegin', `
  <main>
    <section id="machine" aria-label="GPU-PC">
      <canvas id="cabinet" aria-hidden="true"></canvas>
      <div class="brand">
        <svg viewBox="0 0 36 24" aria-hidden="true"><path d="M8 1h8L8 23H0z"/><path d="M18 1h8l-8 22h-8z"/><path d="M28 1h8l-8 22h-8z"/></svg>
        <strong>GPU-PC</strong>
      </div>
      <div class="model">8086 <span>/</span> VGA</div>
      <div class="power"><i></i><span>${preview ? 'Preview' : 'Power'}</span></div>
      <div class="well" id="drop-zone">
        <div class="glass">
          <canvas id="screen" width="1280" height="960" tabindex="0" aria-label="PC display"></canvas>
          ${displayArt}
          <div id="drop-overlay">Drop a disk image to mount and restart</div>
          <div id="error-box" role="alert"></div>
        </div>
      </div>
      <section id="drives" aria-label="Drives">
        <div class="row"><h2>Drives</h2><button id="close" aria-label="Close drives">${icon('close')}</button></div>
        ${disk('floppy', 'A', 'freedos.img', '.img,.ima,.flp,.bin,.dsk')}
        ${disk('hdd', 'C', 'hdd.img', '.img,.vhd,.raw,.hd,.dsk')}
        <label class="row boot">Boot drive
          <select id="sel-boot" title="Applies on restart"><option value="0">A:</option><option value="128">C:</option></select>
        </label>
      </section>
      <div class="adjust">
        <button id="btn-audio" aria-pressed="false" aria-label="Speaker" title="Enable speaker">${icon('sound')}<span id="speaker-text">Speaker: Off</span></button>
        ${dial('rng-vol', 'Volume', 45)}
        <span class="sun">${icon('sun')}</span>
        ${dial('brightness', 'Brightness', 60)}
      </div>
      <div class="tools">
        <button id="open" aria-label="Drives" title="Drives" aria-expanded="false" aria-controls="drives">${icon('disk')}<span>Drives</span></button>
        <button id="btn-reset" aria-label="Reset the PC" title="Reset the PC">${icon('reset')}<span>Reset</span></button>
        <button id="full" aria-label="Full screen" title="Full screen">${icon('full')}<span>Full screen</span></button>
      </div>
      <div id="status-left" role="status">Starting WebGPU…</div>
    </section>
  </main>
  <footer>
    <div class="turn">Drag the case to turn · Double-click to center</div>
    <div class="hint">${icon('mouse')}<span id="mouse-hint">${preview ? 'Preview only' : 'Click the screen to capture the mouse'}</span></div>
    <nav aria-label="Display design">
      <a href="monitor.html">${icon('monitor')}Monitor</a>
      <a href="studio.html">${icon('studio')}Studio</a>
    </nav>
  </footer>
`);

const monitor = () => document.body.dataset.design === 'monitor';
function toggleDrives(open) {
  $('drives').classList.toggle('open', open);
  $('open').setAttribute('aria-expanded', String(open));
  if (open) $('close').focus();
}
$('open').onclick = () => toggleDrives(!$('drives').classList.contains('open'));
$('close').onclick = () => { toggleDrives(false); $('open').focus(); };
document.addEventListener('pointerdown', event => {
  if (!event.target.closest('#drives, #open')) toggleDrives(false);
});
document.addEventListener('keydown', event => {
  if (event.key === 'Escape' && $('drives').classList.contains('open')) $('close').click();
});

const links = document.querySelectorAll('nav a');
function selectDesign(name) {
  toggleDrives(false);
  document.body.dataset.design = name;
  const live = document.querySelector('.hint a');
  if (live) live.href = 'http://127.0.0.1:8085/' + name + '.html';
  for (const link of links) link.setAttribute('aria-current', String(link.getAttribute('href') === name + '.html'));
  document.title = 'GPU-PC · ' + (monitor() ? 'Monitor' : 'Studio');
  document.dispatchEvent(new Event('displaychange'));
}
selectDesign(document.body.dataset.design);
for (const link of links) link.onclick = event => {
  if (event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
  event.preventDefault();
  if (!preview) history.replaceState(null, '', link.href);
  selectDesign(link.getAttribute('href').split('.')[0]);
};

$('full').onclick = async () => {
  try { await $('drop-zone').requestFullscreen(); }
  catch { $('mouse-hint').textContent = 'Full screen unavailable in this window'; }
};
if (!document.fullscreenEnabled) $('full').hidden = true;

for (const input of document.querySelectorAll('.dial input')) {
  const update = () => {
    input.parentElement.style.setProperty('--value', input.value);
    input.title = input.getAttribute('aria-label') + ' ' + input.value + '%';
    if (input.id === 'brightness') {
      const filter = +input.value === 60 ? '' : 'brightness(' + (0.4 + +input.value / 100) + ')';
      $('screen').style.filter = document.querySelector('.art').style.filter = filter;
    }
  };
  const set = v => {
    input.value = v;
    input.dispatchEvent(new Event('input', {bubbles: true}));
  };
  let drag;
  input.onpointerdown = event => {
    if (!monitor() || event.button !== 0) return;
    event.preventDefault();
    input.focus({preventScroll:true});
    input.setPointerCapture(event.pointerId);
    drag = {x:event.clientX, y:event.clientY, value:+input.value};
  };
  input.onpointermove = event => {
    if (drag) set(drag.value + event.clientX - drag.x + drag.y - event.clientY);
  };
  input.onlostpointercapture = () => { drag = null; };
  input.ondblclick = () => set(input.defaultValue);
  input.onwheel = event => {
    if (!monitor()) return;
    event.preventDefault();
    set(+input.value - 3 * Math.sign(event.deltaY));
  };
  input.addEventListener('input', update);
  update();
}

// The live PC supplies the same WebGPU device that draws the VGA raster.
$('screen').prepareMonitor = (device,format) => {
  let model;
  const update = () => {
    if (monitor() && !model) model = createMonitor(device,format);
  };
  document.addEventListener('displaychange',update);
  update();
  return () => monitor() ? model : null;
};

async function previewMonitor() {
  const adapter = await navigator.gpu?.requestAdapter();
  if (!adapter) return;
  const device = await adapter.requestDevice();
  const format = navigator.gpu.getPreferredCanvasFormat();
  $('screen').getContext('webgpu').configure({device,format,alphaMode:'premultiplied'});
  const image = new Image();
  image.src = 'data:image/svg+xml;charset=utf-8,' + encodeURIComponent(displayArt.replace('<svg ','<svg width="640" height="480" '));
  await image.decode();
  const model = createMonitor(device,format);
  device.queue.copyExternalImageToTexture({source:image},{texture:model.texture},[640,480]);
  model.queue();
}

if (preview) {
  previewMonitor().catch(console.warn);
  document.body.classList.add('preview');
  const start = document.createElement('a');
  start.textContent = 'Open live PC ↗';
  start.href = 'http://127.0.0.1:8085/' + document.body.dataset.design + '.html';
  $('mouse-hint').after(start);
  for (const control of document.querySelectorAll('#btn-reset, #btn-audio, #drives input, #drives .disk button, #sel-boot')) control.disabled = true;
  $('screen').onclick = () => start.click();
} else {
  import('./main.js').catch(error => {
    $('error-box').style.display = 'block';
    $('error-box').textContent = error.message;
  });
}
