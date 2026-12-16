// Units are thousandths of the case width. The front panel is at z = 0.
const buttonHeight = 18;
function monitorModel() {
  const vertices = [], indices = [];
  const plastic = 0, recess = 1, trim = 2, badge = 3, led = 4;
  const speaker = 5, drives = 6, full = 7, reset = 8, degauss = 9, github = 10, magazine = 11;

  // Sweep a profile through rounded rectangular sections, from back to front.
  function profile(material, cx, cy, sections, steps = 8) {
    const sides = steps === 8 ? 16 : 1;
    const count = 4 * (steps + sides);
    for (let k = 0; k < sections.length; k++) {
      const [w, h, radius, z, ao = 1, bend = 0, offset = 0] = sections[k];
      const base = vertices.length / 8;
      for (let i = 0; i < count; i++) {
        const corner = Math.floor(i / (steps + sides));
        const j = i % (steps + sides);
        const a = (corner + Math.min(j/steps,1)) * Math.PI / 2;
        const f = 1 - 2*Math.max(0,j-steps)/sides;
        const x = [f,-1,-f,1][corner] * (w/2 - radius) + radius * Math.cos(a);
        const y = [1,f,-1,-f][corner] * (h/2 - radius) + radius * Math.sin(a);
        vertices.push(cx + x, cy + y + offset, z - bend * ((x/450)**2 + (y/340)**2), 0, 0, 0, ao, material);
        if (k === 0) continue;
        const b = base + i, c = base + (i + 1) % count;
        indices.push(b-count, c-count, b, b, c-count, c);
      }
    }
  }

  function block(mat, x, y, z, w, h, depth, r, bevel = 1, ao = 1) {
    const edge = [[w,h,r,z-depth,ao]];
    for (let i = 0; i <= 4; i++) {
      const a = Math.PI * i / 8;
      const d = bevel * (1 - Math.cos(a));
      edge.push([w-2*d,h-2*d,Math.max(.05,r-d),z-bevel*(1-Math.sin(a)),ao]);
    }
    edge.push([0,0,0,z,ao]);
    profile(mat,x,y,edge);
  }

  // Rear shell, ventilation banks and the seam between the two moldings.
  profile(plastic,0,0,[
    [580,590,40,-805,.48],[610,620,45,-792,.65],[861,778,48,-320,.88],
    [973,840,42,-245,.95],[986,852,37,-225],[997,862,31,-108],
    [994,860,30,-104,.55],[990,856,29,-103,.25],[990,856,29,-99,.25],
    [996,862,29,-98,.72],[1000,866,28,-94],
    [1000,866,28,-21],[999,865,28,-15],[995,861,26,-9],
    [988,854,23,-4],[980,846,21,-1],[970,836,18,0]
  ]);
  for (let i = 0; i < 10; i++) {
    const t = i / 9, z = -125 - 10*i;
    profile(recess,0,0,[[1001-11*t,866-10*t,32,z-3,.5],[1001-11*t,866-10*t,32,z,.7]]);
  }
  // Front fascia and deep, curved tube reveal.
  profile(plastic,0,0,[[970,836,18,0],[930,718,61,0,1,0,-35]]);
  profile(plastic,0,-35,[
    [930,718,61,0],[925,713,59,0],[921,709,58,-.6],[918,706,57,-2],
    [904,692,54,-15,.91,3],[894,682,51,-19,.7,7],[891,679,50,-20,.52,9]
  ], 8);
  profile(trim,0,-35,[
    [891,679,50,-20,.57,9],[886,674,49,-23,.76,10],
    [883,671,49,-26,.55,11],[880,668,48,-29,.38,12],
    [878,666,47,-55,.2,12]
  ]);
  // Pedestal, pivot and foot.
  block(trim,0,435,-145,535,76,325,32,7,.41);
  block(plastic,0,463,-111,579,29,414,12,6,.42);
  block(trim,0,480,-91,628,26,464,10,4,.31);
  block(plastic,0,482,-76,655,27,498,11,5,.72);
  block(trim,0,498,-81,641,9,489,4,1,.31);

  block(trim,-377,-409,1,149,28,3,4,1);
  block(badge,-377,-409,2.7,145,25,2,3,.8);
  block(trim,439,-409,1,28,13,2,6,1);
  block(led,439,-409,3,22,7,2,3,1);
  block(trim,0,326,1,976,2.3,2,1,.5,.44);
  for (let x=-447;x<=-270;x+=9.5) {
    profile(plastic,x,375,[[7,60,3,0],[5,58,2,1,.68],[4,57,1,1.5,.31]],3);
    block(recess,x,375,1.6,4,57,2,1,.5);
  }

  const controls = [
    ['github',github,-204,73], ['magazine',magazine,-108,73],
    ['btn-audio',speaker,-12,73], ['open',drives,84,73],
    ['full',full,180,73], ['btn-degauss',degauss,276,73],
    ['btn-reset',reset,398,71]
  ];
  for (const [,mat,x,w] of controls) {
    block(trim,x,373,1,w+8,47,2,6,1);
    block(recess,x,373,2,w+5,44,2,5,1);
    block(mat,x,373,buttonHeight,w,38,buttonHeight,4,2.5);
  }

  // Area-weighted vertex normals keep the stamped bevels continuous.
  for (let i=0; i<indices.length; i+=3) {
    const a = indices[i]*8, b = indices[i+1]*8, c = indices[i+2]*8;
    const v = vertices;
    const ax=v[b]-v[a], ay=v[b+1]-v[a+1], az=v[b+2]-v[a+2];
    const bx=v[c]-v[a], by=v[c+1]-v[a+1], bz=v[c+2]-v[a+2];
    for (const j of [a,b,c]) {
      v[j+3] += ay*bz-az*by;
      v[j+4] += az*bx-ax*bz;
      v[j+5] += ax*by-ay*bx;
    }
  }
  return {vertices:new Float32Array(vertices), indices:new Uint32Array(indices), controls};
}

// Screen printing and contact shadows share one front-panel texture.
function panelPrint(model, hint) {
  const canvas = document.createElement('canvas');
  canvas.width = canvas.height = 2048;
  const c = canvas.getContext('2d');
  c.translate(1024,1024);
  c.scale(2,2);
  const ink = '#212019';
  c.strokeStyle = c.fillStyle = ink;
  c.textAlign = 'center';
  c.lineCap = c.lineJoin = 'round';
  c.lineWidth = 2.5;

  function label(text,x,y,size,spacing=0) {
    c.font = 'bold '+size+'px Arial';
    c.letterSpacing = spacing+'px';
    const m = c.measureText(text);
    c.fillText(text,x+(m.actualBoundingBoxLeft-m.actualBoundingBoxRight)/2,
      y+(m.actualBoundingBoxAscent-m.actualBoundingBoxDescent)/2);
  }

  const githubMark = new Path2D('M12 .297c-6.63 0-12 5.373-12 12 0 5.303 3.438 9.8 8.205 11.385.6.113.82-.258.82-.577 0-.285-.01-1.04-.015-2.04-3.338.724-4.042-1.61-4.042-1.61C4.422 18.07 3.633 17.7 3.633 17.7c-1.087-.744.084-.729.084-.729 1.205.084 1.838 1.236 1.838 1.236 1.07 1.835 2.809 1.305 3.495.998.108-.776.417-1.305.76-1.605-2.665-.3-5.466-1.332-5.466-5.93 0-1.31.465-2.38 1.235-3.22-.135-.303-.54-1.523.105-3.176 0 0 1.005-.322 3.3 1.23.96-.267 1.98-.399 3-.405 1.02.006 2.04.138 3 .405 2.28-1.552 3.285-1.23 3.285-1.23.645 1.653.24 2.873.12 3.176.765.84 1.23 1.91 1.23 3.22 0 4.61-2.805 5.625-5.475 5.92.42.36.81 1.096.81 2.22 0 1.606-.015 2.896-.015 3.286 0 .315.21.69.825.57C20.565 22.092 24 17.592 24 12.297c0-6.627-5.373-12-12-12');
  const symbols = {
    'btn-audio':'M3 -4q4 4 0 8m4-12q8 8 0 16',
    open:'M-9 -9h15l4 4v14h-19zM-5 -9v7h10v-7m-10 18v-7h11v7',
    full:'M-10 -3v-6h6m8 0h6v6m0 6v6h-6m-8 0h-6v-6',
    'btn-degauss':'M-9 -9V1a9 9 0 0 0 18 0V-9H4V1a4 4 0 0 1-8 0V-9ZM-9 -5h5m8 0h5M-12 11 12 -11',
    'btn-reset':'M8 -5a9 9 0 1 1-15-2l4-2m-7 0h7v7'
  };
  for (const [id,,x,w] of model.controls) {
    c.save();
    c.translate(x,373);
    c.save();
    c.shadowColor = '#100906ee';
    c.shadowOffsetX = 6;
    c.shadowOffsetY = 9;
    c.shadowBlur = 8;
    c.beginPath();
    c.roundRect(-w/2,-19,w,40,4);
    c.fill();
    c.restore();
    c.clearRect(-w/2-1,-21,w+2,42);
    if (id === 'github') {
      c.translate(-12,-12);
      c.fill(githubMark);
    } else if (id === 'magazine') {
      c.fill(new Path2D('M-8 -5C-8 -15 8 -15 8 -6C8 0 2 0 2 3H-2C-2 -2 3.5 -2 3.5 -6C3.5 -9.5 -3.5 -9.5 -3.5 -5ZM-2.5 7h5v5h-5Z'));
    } else {
      c.stroke(new Path2D(symbols[id]));
    }
    if (id === 'btn-audio') {
      const cone = new Path2D('M-11 -4h4l6-5v18l-6-5h-4z');
      c.fill(cone);
      c.translate(0,80);
      c.fill(cone);
      c.stroke(new Path2D('M3 -3l7 7m-7 0 7-7'));
    }
    c.restore();
  }

  label('COLOR VGA',352,-409,15,1);
  c.save();
  c.fillStyle='#ede6d8';
  c.font='italic 900 21px Helvetica Neue, Arial';
  c.letterSpacing='-.5px';
  c.fillText('GPU-PC',-357,-401.5);
  ['#ee5031','#ffae3a','#55b8ad'].forEach((color,i)=>{
    c.save();
    c.transform(1,0,-.32,1,-438+i*11,-417);
    c.fillStyle=color;
    c.fillRect(0,0,9,16);
    c.restore();
  });
  c.restore();

  function printHint(text) {
    c.clearRect(-256,-426,512,32);
    c.font = 'bold 17px Arial';
    c.letterSpacing = '0px';
    const x = 8 - (c.measureText(text).width+20)/2;
    c.lineWidth = 1.8;
    c.beginPath();
    c.roundRect(x,-418,12,18,6);
    c.moveTo(x+6,-414);
    c.lineTo(x+6,-411);
    c.stroke();
    label(text,18,-409,17);
  }
  printHint(hint);
  return {canvas,printHint};
}
