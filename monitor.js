// The case and tube share a camera and a presentation surface.
const monitorShader = /* wgsl */ `
struct Camera {
  angles: vec4f,  // cos/sin of swivel and tilt
  bounds: vec4f,  // left, top, width, height
  controls: vec4f, // volume, brightness, pressed key, beam gain
  resolution: vec4f,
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
  if (material == camera.controls.z) { p.z -= 6.0; }
  let world = rotate(p);
  return Surface(project(world), pos, world, rotate(normalize(normal)), ao, u32(material));
}

@fragment fn plastic(s: Surface) -> @location(0) vec4f {
  let p = s.local;
  let n = normalize(s.normal);
  let eye = normalize(vec3f(0,0,3400)-s.world);
  let light = vec3f(-864,-206,-40) - s.world;
  let key = normalize(light);
  let rim = normalize(vec3f(0.93,-0.58,-0.26));
  let fill = normalize(vec3f(-0.32,-0.8,0.66));
  let warm = vec3f(1,.57,.25) * min(1.12, 405000.0/dot(light,light));
  let blue = vec3f(.21,.42,.8);
  let kind = s.material;
  let muted = kind == 5u && camera.resolution.z != 0.;
  let print = p.xy + vec2f(0,select(0.,80.,muted));
  let mat = textureSampleLevel(source,linear,print/1024.0+.5,0);
  var paint = vec3f(.94,.885,.764);
  if (kind == 1u) { paint = vec3f(.047,.042,.034); }
  if (kind == 2u || kind == 3u) { paint = vec3f(.245,.245,.225); }
  if (kind == 8u) { paint = vec3f(1.3,.39,.11); }
  if (kind == 4u) {
    return vec4f(vec3f(.42,1,.16) * (.9 - (p.y+403.0)*.081),1);
  }
  if (kind >= 9u) {
    let brightness = kind == 10u;
    let angle = (select(camera.controls.x, camera.controls.y, brightness)-.5)*4.71239;
    let radial = vec2f(sin(angle), -cos(angle));
    let delta = p.xy - vec2f(select(-74.0,44.0,brightness),372);
    if (dot(delta,radial)>6. && abs(dot(delta,vec2f(radial.y,-radial.x)))<2.1 && p.z>18.) {
      paint *= .12;
    }
  } else if (kind == 3u || (p.z>=0.0 && kind != 1u && kind != 2u)) {
    paint = paint*(1.0-mat.a) + mat.rgb;
  }

  let seed = fract(s.pos.xyx * vec3f(.1031,.103,.0973));
  let rnd = seed + dot(seed, seed.yzx+33.33);
  let graininess = fract((rnd.x+rnd.y)*rnd.z)-.5;
  let shade = (.45 - p.y*.00023 - p.x*.000073) * (.45+.55*max(0.,n.z));
  let sky = vec3f(.84,.87,1.) * (shade + .12*max(0.,dot(n,fill)));
  let lamp = warm * (.19 + .55*max(0.,dot(n,key)));
  let window = blue * (max(0.,dot(n,rim))*.52 + .115*max(0.,p.x/500.)*(1.-p.y*.0016));
  let shine = reflect(-eye,n);
  let glint = pow(max(0.,dot(shine,key)),22.)*warm + pow(max(0.,dot(shine,rim)),28.)*blue;
  let bounce = vec3f(.12,.046,.014)*max(0.,n.y);
  var rgb = paint * (sky + lamp + window + bounce) + .36*glint;
  let joint = 1.0 - .52*exp(-abs(p.y-326.0)*.63);
  let groove = 1. - .29*smoothstep(0.,.85,-p.z/500.);
  rgb *= joint * groove * s.ao * (1.0 + graininess*.09);
  let led = (p.xy-vec2f(439,-403))*vec2f(.7,1.0);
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

struct Glass {
  @builtin(position) pos: vec4f,
  @location(0) xy: vec2f,
  @location(1) world: vec3f,
}

// Tessellate a convex faceplate. Its skirt extends underneath the inner rim.
@vertex fn faceplate(@builtin(vertex_index) v: u32) -> Glass {
  let i = v/6u;
  let corner = array(vec2u(0,0),vec2u(0,1),vec2u(1,0),vec2u(1,0),vec2u(0,1),vec2u(1,1));
  let uv = vec2f(vec2u(i%48u,i/48u)+corner[v%6u])/vec2f(48,36);
  let xy = (uv-.5) * vec2f(924,706);
  let world = rotate(vec3f(xy.x,xy.y-35.,-5. - dot(xy,xy)*.000207));
  return Glass(project(world),xy,world);
}

fn sampleBeam(uv: vec2f) -> vec3f {
  return textureSampleLevel(source,linear,uv,0).rgb;
}

@fragment fn phosphor(s: Glass) -> @location(0) vec4f {
  let corner = max(abs(s.xy)-vec2f(392,286), vec2f(0));
  let alpha = 1. - smoothstep(54.,58.,length(corner));
  if (alpha <= 0.) { discard; }
  let screen = s.xy/vec2f(424,318);
  let d = screen * (1.0 + vec2f(.026,.043)*screen.yx*screen.yx);
  let rows = min(480.,round(textureLoad(source,vec2i(0),0).a*510.));
  let texel = vec2f(1./640.,1./480.);
  let image = d*.5+.5;
  let uv = image*vec2f(1.,rows/480.);
  let falloff = 1.0 - .105*dot(d,d);
  let border = 1. - smoothstep(.999,1.003,max(abs(d.x),abs(d.y)));
  let offset = texel * vec2f(.31,0);
  let center = sampleBeam(uv);
  let red = sampleBeam(uv-offset);
  let blue = sampleBeam(uv+offset);
  let signal = mix(center,vec3f(red.r,center.g,blue.b),.44);
  let blur = (red+blue+sampleBeam(uv+texel*vec2f(0,.56))+sampleBeam(uv-texel*vec2f(0,.56)))*.25;
  let halo = (sampleBeam(uv+texel*vec2f(1.33,.75))+sampleBeam(uv-texel*vec2f(1.33,.75)))*.5;

  // Attenuate fine phosphor detail before it aliases at small physical sizes.
  let scan = 1. - smoothstep(.36,.56,rows/min(960.,camera.resolution.y));
  let phase = image.y*rows*3.141593;
  let beam = 1. - scan*.15*cos(phase*2.) - (1.-scan)*.065*cos(phase);
  let mask = 1. + .075*smoothstep(840.,1200.,camera.resolution.x) *
              cos(s.pos.x*2.094395+vec3f(0,2.094395,4.18879));
  let energy = (signal*.99+blur*.16+halo*.101) * mask * beam;
  var rgb = energy * vec3f(.94,1.,1.06) * (border*falloff*camera.controls.w);

  // Reflections of the desk lamp and the opposite window follow the surface normal.
  let n = rotate(normalize(vec3f(s.xy*.000414,1.)));
  let reflection = reflect(normalize(s.world-vec3f(0,0,3400)),n);
  let r = reflection.xy;
  let edge = pow(max(abs(screen.x),abs(screen.y)),8.);
  let spot = (r-vec2f(.135,-.31))*vec2f(1.35,3.);
  let lamp = exp(-dot(spot,spot)*18.) + .19*exp(-dot(spot,spot)*2.);
  let window = smoothstep(.64,.97,r.x)*(1.-smoothstep(-.4,.42,r.y));
  let blinds = .57+.43*smoothstep(-.6,.26,cos((r.y+.12*r.x)*79.));
  let ambient = vec3f(.031,.042,.057) * (1.15 - screen.y*.5);
  rgb += ambient + lamp*vec3f(.136,.086,.046) + window*blinds*vec3f(.039,.067,.124);
  rgb += vec3f(.026,.03,.035)*edge + grain(s.pos.xy)*.016;
  let shadow = 1.0 - .86*smoothstep(.94,1.075,max(abs(screen.x),abs(screen.y)));
  return vec4f(rgb*shadow,1)*alpha;
}
`;

function createMonitor(device, format) {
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
  const camera = buffer(new Float32Array(16),GPUBufferUsage.UNIFORM);
  function layer(renderPipeline, width, height, textureFormat) {
    const texture = device.createTexture({size:[width,height],format:textureFormat,
      usage:GPUTextureUsage.TEXTURE_BINDING|GPUTextureUsage.RENDER_ATTACHMENT|GPUTextureUsage.COPY_DST});
    const view = texture.createView();
    const group = device.createBindGroup({
      layout:renderPipeline.getBindGroupLayout(0),
      entries:[{binding:0,resource:{buffer:camera}},{binding:1,resource:view},{binding:2,resource:sampler}]
    });
    return {texture,view,group};
  }
  const body = layer(cabinet,2048,2048,'rgba8unorm');
  const tube = layer(glass,640,480,format);
  const print = panelPrint(model.controls);
  device.queue.copyExternalImageToTexture({source:print},{texture:body.texture,premultipliedAlpha:true},[print.width,print.height]);
  let color, depth, caseImage, caseGroup, pending, drag, pressed = -1;
  let flat = false;
  let yaw = .313, pitch = .034;

  function queue() {
    if (!pending) pending = requestAnimationFrame(draw);
  }

  let unproject;
  function draw() {
    pending = null;
    if (document.body.dataset.design !== 'monitor') return;
    flat = document.fullscreenElement === well;
    const angle = flat ? 0 : yaw, tilt = flat ? 0 : pitch;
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

    for (const [id,mat,x,w] of model.controls) {
      const node = element(id);
      const [u,v] = project(x,373,mat>=9 ? 22 : 9);
      const size = Math.max(w*c,Math.min(86,36/scale));
      place(node.matches('input') ? node.parentNode : node,u-size/2,v-33,size,66);
    }
    const controls = [+element('rng-vol').value/100,+element('brightness').value/100,pressed,.4 + element('brightness').value/100];
    const muted = !element('btn-audio').classList.contains('active');
    const bounds = flat ? [-435,-361.25,870,652.5] : [-650,-530,1300,1060];
    device.queue.writeBuffer(camera,0,new Float32Array([
      c,s,ct,st,...bounds,...controls,
      screen.clientWidth*devicePixelRatio,screen.clientHeight*devicePixelRatio,Number(muted),0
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
      const ratio = Math.min(2,devicePixelRatio,1820/shell.clientWidth);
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

  machine.addEventListener('pointerdown',e=>{
    if (e.button || document.body.dataset.design!=='monitor') return;
    const control = model.controls.find(([id])=>element(id).contains(e.target));
    if (control && control[1]<9) {
      pressed = control[1];
      queue();
    } else if (e.target === machine || e.target === shell) {
      drag = {x:e.clientX,y:e.clientY,yaw,pitch};
      machine.setPointerCapture(e.pointerId);
      machine.classList.add('turning');
    }
  });
  machine.addEventListener('pointermove',e=>{
    if (!drag) return;
    yaw = Math.max(-.61,Math.min(.61,drag.yaw+(e.clientX-drag.x)*1.9/machine.clientWidth));
    pitch = Math.max(-.09,Math.min(.2,drag.pitch-(e.clientY-drag.y)/machine.clientWidth));
    queue();
  });
  function release() {
    if (pressed !== -1) { pressed = -1; queue(); }
    if (drag) queue();
    drag = null;
    machine.classList.remove('turning');
  }
  machine.addEventListener('dblclick',e=>{
    if (e.target !== machine && e.target !== shell) return;
    yaw = pitch = 0;
    queue();
  });
  for (const name of ['pointerup','pointercancel','blur']) window.addEventListener(name,release);
  new MutationObserver(queue).observe(element('btn-audio'),{attributeFilter:['class']});
  new ResizeObserver(queue).observe(machine);
  machine.addEventListener('input',queue);
  document.addEventListener('fullscreenchange',queue);
  document.addEventListener('displaychange',queue);
  document.body.classList.add('modeled');
  draw();
  return {view:tube.view,present,texture:tube.texture,queue,get unproject() { return unproject; }};
}
