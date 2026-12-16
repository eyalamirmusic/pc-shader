// The case and tube share a camera and a presentation surface.
const monitorShader = /* wgsl */ `
struct Camera {
  angles: vec4f,  // cos/sin of yaw and pitch
  bounds: vec4f,  // left, top, width, height
  pressed: f32,
  muted: f32,
  pulse: f32,
  motion: f32,
}
@group(0) @binding(0) var<uniform> camera: Camera;
@group(0) @binding(1) var source: texture_2d<f32>;
@group(0) @binding(2) var linear: sampler;

fn rotate(p: vec3f) -> vec3f {
  let a = camera.angles;
  let z = p.z*a.x - p.x*a.y;
  return vec3f(p.x*a.x+p.z*a.y, p.y*a.z+z*a.w, z*a.z-p.y*a.w);
}

fn project(p: vec3f) -> vec4f {
  let b = camera.bounds;
  let w = 1.0 - p.z/3400.0;
  let clip = ((p.xy - b.xy*w) * 2.0 / b.zw - w) * vec2f(1,-1);
  return vec4f(clip, (600.0-p.z)/1800.0, w);
}

fn grain(p: vec2f) -> f32 {
  return fract(52.982 * fract(dot(p,vec2f(0.06711,0.005837)))) - 0.5;
}

struct Surface {
  @builtin(position) pos: vec4f,
  @location(0) local: vec3f,
  @location(1) world: vec3f,
  @location(2) normal: vec3f,
  @location(3) ao: f32,
  @location(4) @interpolate(flat) material: u32,
}

@vertex fn cabinet(@location(0) pos: vec3f, @location(1) normal: vec3f,
                   @location(2) ao: f32, @location(3) material: f32) -> Surface {
  var p = pos;
  if (material == camera.pressed) { p.z -= ${buttonHeight - 3}.0; }
  let world = rotate(p);
  return Surface(project(world), pos, world, rotate(normalize(normal)), ao, u32(material));
}

// Stable in case coordinates, even on the moving key caps.
fn fleck(p: vec2f) -> f32 {
  let a = fract(p.xyx * vec3f(.1031,.103,.0973));
  let b = a + dot(a, a.yzx+33.33);
  return fract((b.x+b.y)*b.z);
}

fn mottling(p: vec2f) -> f32 {
  let cell = floor(p);
  let t = smoothstep(vec2f(0),vec2f(1),fract(p));
  return mix(mix(fleck(cell),fleck(cell+vec2f(1,0)),t.x),
             mix(fleck(cell+vec2f(0,1)),fleck(cell+1.),t.x),t.y);
}

@fragment fn plastic(s: Surface) -> @location(0) vec4f {
  let p = s.local;
  let n = normalize(s.normal);
  let eye = normalize(vec3f(0,0,3400)-s.world);
  let light = vec3f(-739,-185,-148) - s.world;
  let key = normalize(light);
  let rim = normalize(vec3f(.93,-.43,-.42));
  let warm = vec3f(1,.51,.17) * (305000. / (120000.+dot(light,light)));
  let blue = vec3f(.16,.52,1.) * smoothstep(-300.,520.,p.x) * (1.-.00093*p.y);
  let kind = s.material;
  let muted = kind == 5u && camera.muted != 0.;
  let print = p.xy + vec2f(0,select(0.,80.,muted));
  let uv = print/1024.0+.5;
  let step = min(fwidth(p.xy),vec2f(2.4))/4096.;
  let cross = step*vec2f(1,-1);
  let mat = .25*(textureSampleLevel(source,linear,uv-step,0) + textureSampleLevel(source,linear,uv+step,0) +
                 textureSampleLevel(source,linear,uv-cross,0) + textureSampleLevel(source,linear,uv+cross,0));
  var paint = vec3f(.94,.885,.764);
  if (kind == 1u) { paint = vec3f(.047,.042,.034); }
  if (kind == 2u || kind == 3u) { paint = vec3f(.245,.245,.225); }
  if (kind == 8u) { paint = vec3f(1.3,.39,.11); }
  if (kind == 4u) {
    return vec4f(vec3f(.42,1,.16) * (.9 - (p.y+409.0)*.081),1);
  }

  let xy = p.xy - n.xy*min(p.z,0.)*.64;
  let freckles = mottling(xy*.72);
  let dust = mottling(xy*.18);
  let stains = .55*mottling(xy*.026)+.28*dust+.17*freckles;
  let graininess = fleck(floor(xy*2.))-.5;
  let scratch = mottling(vec2f(xy.x*.07,xy.y*1.43+xy.x*.39));
  let scuff = smoothstep(.77,.94,.61*scratch+.39*dust+.08*graininess);
  if (kind == 3u || (p.z>=0.0 && kind != 1u && kind != 2u)) {
    let chip = smoothstep(.69,.9,.66*freckles+.34*dust+.2*graininess);
    let ink = (1.-.86*chip)*(1.-.78*scuff);
    paint += (mat.rgb-paint*mat.a)*ink;
  }

  // Dust settles in the seam and tube reveal. Old ABS yellows unevenly.
  let jointDust = exp(-abs(p.y-326.)*.16) + smoothstep(0.,18.,-p.z);
  let spots = smoothstep(.79,.94,freckles*.73+dust*.27+graininess*.12);
  let grime = .105*smoothstep(.4,.82,stains) + .17*spots + .15*jointDust*stains;
  paint *= 1. - vec3f(.71,.95,1.26)*grime;
  paint += vec3f(.12,.11,.096)*scuff;
  let sky = vec3f(.31,.29,.31) * (.48+.52*max(0.,n.z)-.19*n.y);
  let lamp = warm * (.29 + .8*max(0.,dot(n,key)));
  let window = blue * (.18 + .79*max(0.,dot(n,rim)));
  let shine = reflect(-eye,n);
  let glint = pow(max(0.,dot(shine,key)),22.)*warm + pow(max(0.,dot(shine,rim)),28.)*blue;
  let bounce = vec3f(.24,.103,.034) * smoothstep(185.,495.,p.y) *
               (1.-smoothstep(-490.,414.,p.x)) * (.65+max(0.,n.y));
  var rgb = paint * (sky + lamp + window + bounce) + .36*glint;
  let joint = 1.0 - .52*exp(-abs(p.y-326.0)*.63);
  let groove = 1. - .29*smoothstep(0.,.85,-p.z/500.);
  rgb *= joint * groove * s.ao * (1.0 + graininess*.09);
  let led = (p.xy-vec2f(439,-409))*vec2f(.7,1.0);
  rgb += vec3f(.21,.62,.048) * exp(-length(led)/11.);
  return vec4f(rgb,1);
}

// Blit the cached case and shade the tube in a single render pass.
@vertex fn quad(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
  return vec4f(array(vec2f(-1,-1),vec2f(-1,3),vec2f(3,-1))[i],0,1);
}

@fragment fn cachedCase(@builtin(position) pos: vec4f) -> @location(0) vec4f {
  return textureLoad(source,vec2i(pos.xy),0);
}

@group(0) @binding(5) var room: texture_2d<f32>;

struct Glass {
  @builtin(position) pos: vec4f,
  @location(0) xy: vec2f,
  @location(1) roomUV: vec2f,
}

// Tessellate a convex faceplate. Its skirt extends underneath the inner rim.
@vertex fn faceplate(@builtin(vertex_index) v: u32) -> Glass {
  let i = v/6u;
  let corner = array(vec2u(0,0),vec2u(0,1),vec2u(1,0),vec2u(1,0),vec2u(0,1),vec2u(1,1));
  let uv = vec2f(vec2u(i%48u,i/48u)+corner[v%6u])/vec2f(48,36);
  let xy = (uv-.5) * vec2f(924,706);
  let world = rotate(vec3f(xy.x,xy.y-35.,-5. - dot(xy,xy)*.000207));
  let n = rotate(normalize(vec3f(xy*.000414,1.)));
  let r = reflect(normalize(world-vec3f(0,0,3400)),n);
  let mid = reflect(vec3f(0,0,-1),rotate(vec3f(0,0,1)));
  // The camera faces away from the desk, so mirror its horizontal axis.
  let right = normalize(vec3f(mid.z,0,-mid.x));
  let slope = vec2f(dot(r,right),dot(r,cross(mid,right)))/dot(r,mid);
  return Glass(project(world),xy,.5 + slope*vec2f(-.88,1.17));
}

fn sampleBeam(uv: vec2f) -> vec3f {
  return textureSampleLevel(source,linear,uv,0).rgb;
}

@fragment fn phosphor(s: Glass) -> @location(0) vec4f {
  let corner = max(abs(s.xy)-vec2f(392,286), vec2f(0));
  let alpha = 1. - smoothstep(54.,58.,length(corner));
  let screen = s.xy/vec2f(424,318);
  var d = screen * (1.0 + vec2f(.026,.043)*screen.yx*screen.yx);
  let rows = min(480.,round(textureLoad(source,vec2i(0),0).a*510.));
  let texel = vec2f(1./640.,1./480.);
  let offset = texel * vec2f(.43,0);
  var purity = vec3f(1);
  // A 60 Hz field beats against the 70 Hz VGA sweep. All three beams move together.
  let t = camera.pulse;
  if (t>0.) {
    let envelope = exp(-3.5*t)*(1.-smoothstep(.9,1.5,t));
    let phase = 6.283185*((60./70.)*.5*d.y - 10.*t);
    let field = envelope * sin(phase) * camera.motion;
    let twist = vec2f(-.75*d.y,1.333*d.x);
    d += field*(.092*twist + vec2f(.034,.009));
    let fringe = field * screen.x * smoothstep(.35,1.2,dot(screen,screen));
    purity = vec3f(1.-.12*exp(-13.*t)) + fringe*vec3f(.045,0.,-.045);
  }
  let image = d*.5+.5;
  let uv = image*vec2f(1.,rows/480.);
  let border = 1. - smoothstep(.999,1.003,max(abs(d.x),abs(d.y)));
  let center = sampleBeam(uv);
  let red = sampleBeam(uv-offset);
  let blue = sampleBeam(uv+offset);
  let signal = mix(center,vec3f(red.r,center.g,blue.b),.46);
  let blur = (red+blue+sampleBeam(uv+texel*vec2f(0,.76))+sampleBeam(uv-texel*vec2f(0,.76)))*.25;
  let halo = (sampleBeam(uv+texel*vec2f(1.8,1.45))+sampleBeam(uv-texel*vec2f(1.8,1.45)))*.5;

  // Resolve individual sweeps where possible, then merge pairs as the tube shrinks.
  let line = image.y*rows;
  let pitch = fwidth(line);
  let scan = mix(.16*cos(line*3.141593),.26*cos(line*6.283185),1.-smoothstep(.36,.52,pitch));
  let beam = 1. - scan*(1.-smoothstep(.76,1.,pitch));
  let stripes = array(vec3f(.5,-1,.5),vec3f(-1,.5,.5),vec3f(.5,.5,-1))[u32(s.pos.x)%3u];
  let mask = 1. + .135*(1.-smoothstep(.68,1.16,fwidth(image.x)*640.))*stripes;
  let falloff = 1. - .125*dot(d,d);
  let energy = (signal*1.02+blur*.17+halo*.108) * mask * beam;
  let rgb = energy * purity * vec3f(.92,1.,1.055) * (border*falloff);

  let edge = max(abs(screen.x),abs(screen.y));
  let haze = textureSampleLevel(room,linear,s.roomUV,0).rgb;
  let reflection = vec3f(.012,.02,.031) + haze*(.16 + .036*dot(screen,screen));
  let glass = reflection + vec3f(.034,.043,.054)*pow(edge,8.) + grain(s.pos.xy)*.018;
  let shadow = 1. - .86*smoothstep(.94,1.075,edge);
  return vec4f((rgb + glass*(1.-min(rgb,vec3f(1))))*shadow,1)*alpha;
}

// The recording packs the coil and relay release back-to-back, without the quiet gap.
@group(0) @binding(3) var<storage,read_write> samples: array<f32>;
@group(0) @binding(4) var<storage,read> recording: array<u32>;
@compute @workgroup_size(64)
fn coilSound(@builtin(global_invocation_id) id: vec3u) {
  const coilEnd = 72000u;      // 1.5 s
  const relayStart = 139200u;  // 2.9 s
  let i = id.x;
  let pcm = unpack2x16snorm(recording[i/2u])[i%2u];
  if (i < coilEnd) {
    let t = f32(i)/48000.;
    let gain = mix(.9,1.6,smoothstep(.015,.05,t));
    samples[i] = pcm*gain*smoothstep(0.,.004,t)*(1.-smoothstep(.32,1.5,t));
  } else {
    let j = i - coilEnd;
    let t = f32(j)/48000.;
    samples[relayStart+j] = pcm*.48*smoothstep(0.,.004,t)*(1.-smoothstep(.026,.1,t));
  }
}
`;

// Render the one-shot once, independently of guest timing and the PC speaker.
async function coilSound(device, module, recording) {
  const [pipeline, pcm] = await Promise.all([
    device.createComputePipelineAsync({layout:'auto',compute:{module,entryPoint:'coilSound'}}),
    recording
  ]);
  const length = 3*48000, size = length*4;
  const input = device.createBuffer({size:pcm.byteLength,usage:GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_DST});
  const buffer = device.createBuffer({size,usage:GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_SRC});
  const staging = device.createBuffer({size,usage:GPUBufferUsage.MAP_READ|GPUBufferUsage.COPY_DST});
  try {
    device.queue.writeBuffer(input,0,pcm);
    const enc = device.createCommandEncoder();
    const pass = enc.beginComputePass();
    pass.setPipeline(pipeline);
    pass.setBindGroup(0,device.createBindGroup({
      layout:pipeline.getBindGroupLayout(0),entries:[{binding:3,resource:{buffer}},{binding:4,resource:{buffer:input}}]
    }));
    pass.dispatchWorkgroups(pcm.byteLength/2/64);
    pass.end();
    enc.copyBufferToBuffer(buffer,0,staging,0,size);
    device.queue.submit([enc.finish()]);
    await staging.mapAsync(GPUMapMode.READ);
    const sound = new AudioBuffer({length,sampleRate:48000,numberOfChannels:1});
    sound.copyToChannel(new Float32Array(staging.getMappedRange()),0);
    return sound;
  } finally {
    input.destroy();
    buffer.destroy();
    staging.destroy();
  }
}

function buttonSounds(bytes) {
  const samples = new Float32Array(bytes.buffer);
  const clips = [];
  for (let i = 0; i < samples.length; i += 4096) {
    const clip = new AudioBuffer({length:4096,sampleRate:32000,numberOfChannels:1});
    clip.copyToChannel(samples.subarray(i,i+4096),0);
    clips.push(clip);
  }
  return clips;
}

function createMonitor(device, format, playSound, recording, buttons) {
  const model = monitorModel();
  const element = id => document.getElementById(id);
  const machine = element('machine');
  const shell = element('cabinet');
  const screen = element('screen');
  const well = element('drop-zone');
  const surface = shell.getContext('webgpu');
  surface.configure({device, format, alphaMode:'premultiplied'});
  const module = device.createShaderModule({label:'CRT monitor', code:monitorShader});
  const sampler = device.createSampler({magFilter:'linear',minFilter:'linear'});
  const pipeline = (vertex,fragment,settings={}) => device.createRenderPipeline({
    layout:'auto',
    vertex:{module,entryPoint:vertex,...settings.vertex},
    fragment:{module,entryPoint:fragment,targets:[{format,blend:settings.blend}]},
    primitive:settings.primitive, multisample:settings.multisample, depthStencil:settings.depthStencil
  });
  const cabinet = pipeline('cabinet','plastic',{
    vertex:{buffers:[{arrayStride:32,attributes:[
      {shaderLocation:0,offset:0,format:'float32x3'},
      {shaderLocation:1,offset:12,format:'float32x3'},
      {shaderLocation:2,offset:24,format:'float32'},
      {shaderLocation:3,offset:28,format:'float32'}
    ]}]},
    primitive:{frontFace:'cw',cullMode:'back'},
    multisample:{count:4},
    depthStencil:{format:'depth24plus',depthWriteEnabled:true,depthCompare:'less'}
  });
  // The bezel masks the glass at oblique angles. Only the opening is transparent.
  const behind = {srcFactor:'one-minus-dst-alpha',dstFactor:'one'};
  const background = pipeline('quad','cachedCase');
  const glass = pipeline('faceplate','phosphor',{blend:{color:behind,alpha:behind}});
  function buffer(data,usage) {
    const buf = device.createBuffer({size:data.byteLength, usage:usage|GPUBufferUsage.COPY_DST});
    device.queue.writeBuffer(buf,0,data);
    return buf;
  }
  const positions = buffer(model.vertices,GPUBufferUsage.VERTEX);
  const indices = buffer(model.indices,GPUBufferUsage.INDEX);
  const camera = buffer(new Float32Array(12),GPUBufferUsage.UNIFORM);
  function surfaceTexture(width,height,format) {
    return device.createTexture({size:[width,height],format,
      usage:GPUTextureUsage.TEXTURE_BINDING|GPUTextureUsage.RENDER_ATTACHMENT|GPUTextureUsage.COPY_DST});
  }
  function layer(renderPipeline, texture, extra=[]) {
    const view = texture.createView();
    const group = device.createBindGroup({
      layout:renderPipeline.getBindGroupLayout(0),
      entries:[{binding:0,resource:{buffer:camera}},{binding:1,resource:view},{binding:2,resource:sampler},...extra]
    });
    return {texture,view,group};
  }
  const body = layer(cabinet,surfaceTexture(2048,2048,'rgba8unorm'));
  const wall = surfaceTexture(256,192,'rgba8unorm');
  const tube = layer(glass,surfaceTexture(640,480,format),[{binding:5,resource:wall.createView()}]);
  const reducedMotion = matchMedia('(prefers-reduced-motion: reduce)');
  if (location.protocol !== 'file:') {
    const video = element('reflection');
    const upload = source => device.queue.copyExternalImageToTexture({source},{texture:wall},[wall.width,wall.height]);
    let frame;
    function updateRoom() {
      if (!frame) {
        try { upload(video); }
        catch (error) {
          if (!(error instanceof TypeError)) throw error;
          // Firefox accepts a canvas as the upload source on versions without video support.
          frame = new OffscreenCanvas(wall.width,wall.height).getContext('2d',{alpha:false});
        }
      }
      if (frame) {
        frame.drawImage(video,0,0);
        upload(frame.canvas);
      }
      video.requestVideoFrameCallback(updateRoom);
    }
    function playback() {
      if (document.hidden || reducedMotion.matches) video.pause();
      else video.play().catch(console.warn);
    }
    // Keep the pre-blurred loop local even on servers without byte ranges.
    fetch('reflection.mp4').then(r=>r.blob()).then(blob=>{
      video.onloadeddata = () => {
        updateRoom();
        redraw();
      };
      video.src = URL.createObjectURL(blob);
      reducedMotion.addEventListener('change',playback);
      document.addEventListener('visibilitychange',playback);
      playback();
    }).catch(console.warn);
  }
  const hint = element('mouse-hint');
  const {canvas,printHint} = panelPrint(model,hint.textContent);
  const destination = {texture:body.texture,premultipliedAlpha:true};
  device.queue.copyExternalImageToTexture({source:canvas},destination,[canvas.width,canvas.height]);
  new MutationObserver(()=>{
    printHint(hint.textContent);
    const origin = [512,172];
    device.queue.copyExternalImageToTexture({source:canvas,origin},{...destination,origin},[1024,64]);
    queue();
  }).observe(hint,{childList:true});
  let color, depth, caseImage, caseGroup, pending, press;
  let flat = false;

  function queue() {
    if (!pending) pending = requestAnimationFrame(draw);
  }

  let unproject;
  function draw() {
    pending = null;
    flat = document.fullscreenElement === well;
    const angle = flat ? 0 : -.113, tilt = flat ? 0 : .096;
    const c = Math.cos(angle), s = Math.sin(angle), ct = Math.cos(tilt), st = Math.sin(tilt);
    function project(x,y,z) {
      const depth = z*c - x*s;
      const w = 1-(depth*ct-y*st)/3400;
      return [(x*c+z*s)/w, (y*ct+depth*st)/w];
    }
    const scale = machine.clientWidth/1000;
    function place(node,x,y,width,height) {
      node.style.setProperty('--x',(x+500)/10+'cqw');
      node.style.setProperty('--y',(y+500)/10+'cqw');
      node.style.setProperty('--w',width/10+'cqw');
      node.style.setProperty('--h',height/10+'cqw');
    }
    const corners = [[-457,-382],[457,-382],[457,312],[-457,312]].map(([x,y])=>project(x,y,-42));
    const xs = corners.map(p=>p[0]), ys = corners.map(p=>p[1]);
    const x = Math.min(...xs)-8, y = Math.min(...ys)-8;
    const width = Math.max(...xs)-x+8, height = Math.max(...ys)-y+8;
    place(well,x,y,width,height);

    for (const [id,,x,w] of model.controls) {
      const [u,v] = project(x,373,buttonHeight);
      const size = Math.max(w*c,Math.min(86,36/scale));
      place(element(id),u-size/2,v-33,size,66);
    }
    const muted = !element('btn-audio').classList.contains('active');
    const bounds = flat ? [-435,-361.25,870,652.5] : [-540,-460,1080,980];
    device.queue.writeBuffer(camera,0,new Float32Array([
      c,s,ct,st,...bounds,press?.material ?? -1,Number(muted)
    ]));
    const hit = flat ? bounds : [x,y,width,height];
    // Invert the projected faceplate for browsers without pointer lock.
    unproject = (u,v) => {
      const px = hit[0]+u*hit[2], py = hit[1]+v*hit[3];
      let x = px, y = py+35;
      for (let i=0; i<5; i++) {
        const [a,b] = project(x,y-35,-5-(x*x+y*y)*.000207);
        x += (px-a)/c;
        y += (py-b)/ct;
      }
      x /= 424;
      y /= 318;
      return [.5+.5*x*(1+.026*y*y), .5+.5*y*(1+.043*x*x)];
    };
    const enc = device.createCommandEncoder();
    if (!flat) {
      const ratio = Math.min(2,devicePixelRatio,1620/shell.clientWidth);
      const w = Math.max(1,Math.round(shell.clientWidth*ratio)), h = Math.max(1,Math.round(shell.clientHeight*ratio));
      if (!color || w!==shell.width || h!==shell.height) {
        shell.width = w;
        shell.height = h;
        color?.destroy();
        depth?.destroy();
        caseImage?.destroy();
        caseImage = device.createTexture({size:[w,h],format,
          usage:GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING});
        caseGroup = device.createBindGroup({
          layout:background.getBindGroupLayout(0),
          entries:[{binding:1,resource:caseImage.createView()}]
        });
        const target = format => device.createTexture({size:[w,h],format,sampleCount:4,usage:GPUTextureUsage.RENDER_ATTACHMENT});
        color = target(format);
        depth = target('depth24plus');
      }
      const pass = enc.beginRenderPass({
        colorAttachments:[{view:color.createView(),resolveTarget:caseImage.createView(),
          loadOp:'clear',clearValue:[0,0,0,0],storeOp:'discard'}],
        depthStencilAttachment:{view:depth.createView(),depthLoadOp:'clear',depthClearValue:1,depthStoreOp:'discard'}
      });
      pass.setPipeline(cabinet);
      pass.setBindGroup(0,body.group);
      pass.setVertexBuffer(0,positions);
      pass.setIndexBuffer(indices,'uint32');
      pass.drawIndexed(model.indices.length);
      pass.end();
    }
    // Reproject the last VGA frame immediately, even while the PC is paused.
    redraw(enc);
    // A tap can finish before this first pressed frame reaches the screen.
    if (press && !press.shown) {
      const current = press;
      current.shown = true;
      setTimeout(() => {
        current.ready = true;
        if (press === current && !current.held) release();
      }, 85);
    }
  }

  function redraw(enc = device.createCommandEncoder()) {
    present(enc,screen.getContext('webgpu'));
    device.queue.submit([enc.finish()]);
  }

  function present(enc,ctx) {
    const target = (flat ? ctx : surface).getCurrentTexture();
    const pass = enc.beginRenderPass({colorAttachments:[{
      view:target.createView(),loadOp:'clear',clearValue:[0,0,0,0],storeOp:'store'
    }]});
    if (!flat) {
      pass.setPipeline(background);
      pass.setBindGroup(0,caseGroup);
      pass.draw(3);
    }
    pass.setPipeline(glass);
    pass.setBindGroup(0,tube.group);
    pass.draw(48*36*6);
    pass.end();
  }

  let cycling = false;
  const sound = recording && coilSound(device,module,recording).catch(console.warn);
  element('btn-degauss').onclick = () => {
    if (cycling) return;
    cycling = true;
    const start = performance.now();
    const motion = reducedMotion.matches ? 0 : 1;
    function pulse(now) {
      const t = Math.max(.001,(now-start)*.001);
      cycling = t<1.5;
      device.queue.writeBuffer(camera,40,new Float32Array([cycling ? t : 0,motion]));
      redraw();
      if (cycling) requestAnimationFrame(pulse);
    }
    requestAnimationFrame(pulse);
    if (sound) playSound(sound);
  };

  const clicks = buttons?.then(buttonSounds).catch(console.warn);
  machine.addEventListener('pointerdown',e=>{
    if (e.button || !e.isPrimary) return;
    const control = model.controls.find(([id])=>element(id).contains(e.target));
    if (!control) return;
    const material = control[1];
    const voice = (material % 3) * 2;
    const rate = .97 + Math.random() * .06;
    press = {material,voice,rate,held:true};
    if (clicks) playSound(clicks.then(clips=>clips?.[voice]),rate);
    queue();
  });
  function release(e) {
    if (!press || e?.isPrimary === false) return;
    press.held = false;
    if (!press.ready) return;
    const {voice,rate} = press;
    press = null;
    if (clicks) playSound(clicks.then(clips=>clips?.[voice+1]),rate);
    queue();
  }
  for (const name of ['pointerup','pointercancel','blur']) window.addEventListener(name,release);
  new MutationObserver(queue).observe(element('btn-audio'),{attributeFilter:['class']});
  // CSS scales the live picture during a drag. Rebuild the GPU targets once it settles.
  let resizeTimer;
  new ResizeObserver(() => {
    clearTimeout(resizeTimer);
    resizeTimer = setTimeout(queue, 150);
  }).observe(machine);
  document.addEventListener('fullscreenchange',queue);
  document.body.classList.add('modeled');
  draw();
  return {
    view:tube.view,texture:tube.texture,queue,
    present(enc,ctx) { if (!cycling) present(enc,ctx); },
    get unproject() { return unproject; }
  };
}
