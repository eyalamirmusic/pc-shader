// Units are thousandths of the case width. The front panel is at z = 0.
function monitorModel() {
  const vertices = [], indices = [];
  const plastic = 0, recess = 1, trim = 2, badge = 3, led = 4;
  const speaker = 5, drives = 6, full = 7, reset = 8, volume = 9, light = 10;

  // Sweep a profile through rounded rectangular sections, from back to front.
  function profile(material, cx, cy, sections, steps = 8) {
    const sides = steps === 8 ? 16 : 1;
    const count = 4 * (steps + sides);
    for (let k = 0; k < sections.length; k++) {
      const [w, h, radius, z, ao = 1, bend = 0, rib = 0, offset = 0] = sections[k];
      const base = vertices.length / 8;
      for (let i = 0; i < count; i++) {
        const corner = Math.floor(i / (steps + sides));
        const j = i % (steps + sides);
        const a = (corner + Math.min(j/steps,1)) * Math.PI / 2;
        const r = radius - rib * (j % 2);
        const f = 1 - 2*Math.max(0,j-steps)/sides;
        const x = [f,-1,-f,1][corner] * (w/2 - radius) + r * Math.cos(a);
        const y = [1,f,-1,-f][corner] * (h/2 - radius) + r * Math.sin(a);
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
  profile(plastic,0,0,[[970,836,18,0],[930,718,61,0,1,0,0,-35]]);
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

  block(trim,-377,-406,1,149,28,3,4,1);
  block(badge,-377,-406,2.7,145,25,2,3,.8);
  block(trim,439,-403,1,28,13,2,6,1);
  block(led,439,-403,3,22,7,2,3,1);
  block(trim,0,326,1,976,2.3,2,1,.5,.44);
  for (let x=-447;x<=-254;x+=9.5) {
    profile(plastic,x,375,[[7,60,3,0],[5,58,2,1,.68],[4,57,1,1.5,.31]],3);
    block(recess,x,375,1.6,4,57,2,1,.5);
  }

  const controls = [
    ['btn-audio', speaker,-182,52], ['rng-vol',volume,-74,67],
    ['brightness',light,44,67], ['open',drives,166,78],
    ['full',full,266,78], ['btn-reset',reset,398,71]
  ];
  for (const [,mat,x,w] of controls) {
    if (mat === volume || mat === light) {
      block(recess,x,372,1.8,62,62,3,31,1);
      profile(mat,x,372,[
        [54,54,27,1,.49,0,1],[54,54,27,20,.85,0,1],[53,53,26.5,22,.9],
        [50,50,25,24],[47,47,23.5,24],[44,44,22,22,.72],[42,42,21,22],[0,0,0,22]
      ],32);
    } else {
      block(trim,x,373,1,w+8,47,2,6,1);
      block(recess,x,373,2,w+5,44,2,5,1);
      block(mat,x,373,10,w,38,10,4,2.5);
    }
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
function panelPrint(controls) {
  const canvas = document.createElement('canvas');
  canvas.width = canvas.height = 2048;
  const c = canvas.getContext('2d');
  c.translate(1024,1024);
  c.scale(2,2);
  const ink = '#171810';
  function label(text,x,y,size=13) {
    c.fillStyle = ink;
    c.textAlign = 'center';
    c.font = 'bold '+size+'px Arial';
    c.letterSpacing = '1px';
    c.fillText(text,x,y);
  }
  for (const [id,,x,w] of controls) {
    const dial = id === 'rng-vol' || id === 'brightness';
    c.save();
    c.shadowColor = '#100906ee';
    c.shadowOffsetX = dial ? 15 : 6;
    c.shadowOffsetY = dial ? 18 : 9;
    c.shadowBlur = dial ? 16 : 8;
    c.beginPath();
    if (dial) c.arc(x,372,28,0,Math.PI*2);
    else c.roundRect(x-w/2,354,w,40,4);
    c.fill();
    c.restore();
    c.clearRect(x-w/2-1,352,w+2,42);
    if (dial) {
      for(let i=0;i<=18;i++) {
        c.save();
        c.translate(x,372);
        c.rotate(Math.PI*.75*(i/9-1));
        c.fillStyle = ink;
        c.fillRect(-.9,-38,1.8,i%3 ? 3 : 6);
        c.restore();
      }
    }
  }
  label('VOLUME',-74,417);
  label('BRIGHTNESS',44,417,12);
  label('SOUND',-182,413);
  label('DRIVES',166,413);
  label('FULL',266,413);
  label('RESET',398,413);
  label('COLOR VGA',352,-398,15);
  c.fillStyle='#ede6d8';
  c.font='italic 900 21px Helvetica Neue, Arial';
  c.letterSpacing='-.5px';
  c.fillText('GPU-PC',-357,-398.5);
  ['#ee5031','#ffae3a','#55b8ad'].forEach((color,i)=>{
    c.save();
    c.transform(1,0,-.32,1,-438+i*11,-414);
    c.fillStyle=color;
    c.fillRect(0,0,9,16);
    c.restore();
  });
  c.strokeStyle = ink;
  c.lineCap = c.lineJoin = 'round';
  c.lineWidth = 2.5;
  c.stroke(new Path2D('M157 364h15l4 4v14h-19zM161 364v7h10v-7m-10 18v-7h11v7 M256 370v-6h6m8 0h6v6m0 6v6h-6m-8 0h-6v-6 M406 369a9 9 0 1 1-15-2l4-2m-7 0h7v7'));
  c.fillStyle = ink;
  c.fill(new Path2D('M-193 369h4l6-5v18l-6-5h-4z'));
  c.stroke(new Path2D('M-179 369q4 4 0 8m4-12q8 8 0 16'));
  // The lower margin holds the alternate speaker icon.
  c.translate(0,80);
  c.fill(new Path2D('M-193 369h4l6-5v18l-6-5h-4z'));
  c.stroke(new Path2D('M-179 370l7 7m-7 0 7-7'));
  return canvas;
}
