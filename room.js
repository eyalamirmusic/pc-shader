// Draw in the radio's original photo coordinates at 4x for the soft LED edges.
const clock = document.getElementById('clock');
const face = clock.getContext('2d');
const steady = matchMedia('(prefers-reduced-motion: reduce)');
const digits = [0x3f,0x06,0x5b,0x4f,0x66,0x6d,0x7d,0x07,0x7f,0x6f];
const segments = [
  [1,0,10,0], [11,1,11,10], [11,12,11,21], [1,22,10,22],
  [0,12,0,21], [0,1,0,10], [1,11,10,11]
];

function tick() {
  const now = new Date();
  const pad = n => String(n).padStart(2,'0');
  const time = pad(now.getHours()) + ':' + pad(now.getMinutes());
  clock.setAttribute('aria-label', time);
  face.clearRect(0,0,440,168);
  face.save();
  face.setTransform(4,.12,0,4,0,0);
  const glass = face.createLinearGradient(0,0,110,0);
  glass.addColorStop(0,'#210d0a00');
  glass.addColorStop(.14,'#200b0a');
  glass.addColorStop(.88,'#130607');
  glass.addColorStop(1,'#13060700');
  face.fillStyle = glass;
  face.fillRect(0,1,110,37);

  const on = new Path2D(), off = new Path2D();
  for (const [i,x] of [[0,20],[1,39],[3,65],[4,84]]) {
    segments.forEach(([u,v,s,t],bit) => {
      const path = digits[time[i]] & (1<<bit) ? on : off;
      path.moveTo(x+u,v);
      path.lineTo(x+s,t);
    });
  }
  const colon = steady.matches || now.getMilliseconds()<500 ? on : off;
  for (const y of [6,16]) {
    colon.moveTo(58,y);
    colon.lineTo(58,y+1);
  }
  face.transform(1,0,-.16,1,1.8,8);
  face.lineWidth = 1.75;
  face.strokeStyle = '#360e0e';
  face.stroke(off);
  face.shadowColor = '#ff0904';
  face.shadowBlur = 21;
  face.strokeStyle = '#be110b';
  face.stroke(on);
  face.shadowBlur = 6;
  face.strokeStyle = '#f63726';
  face.lineWidth = 1.15;
  face.stroke(on);
  face.restore();
  setTimeout(tick,500 - now.getMilliseconds()%500);
}
tick();
