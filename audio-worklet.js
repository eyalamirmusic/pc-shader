// GPU PCM transport. Keep the source clock fixed even when packets arrive in bursts.
class GpuSpeakerProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    this.ring = new Float32Array(16384);
    this.mask = this.ring.length - 1;
    this.readPos = 0;
    this.writePos = 0;
    this.step = 48000 / sampleRate;
    this.gain = 0.45;
    this.muted = false;
    this.lastSample = 0;
    this.primed = false;
    this.preRoll = 9600; // 200 ms of GPU PCM
    this.reported = 0;
    this.underruns = 0;
    this.low = false;

    this.port.onmessage = ({data}) => {
      if (data instanceof Float32Array) {
        if (this.writePos - this.readPos + data.length > this.ring.length) {
          this.readPos = this.writePos;
          this.primed = false;
        }
        for (let i = 0; i < data.length; i++) {
          this.ring[this.writePos++ & this.mask] = data[i];
        }
        if (this.writePos - this.readPos >= this.preRoll) this.primed = true;
      } else if (data?.type === 'gain') {
        this.gain = data.value;
      } else if (data?.type === 'mute') {
        this.muted = !!data.value;
      }
    };
  }

  process(_inputs, outputs) {
    const out = outputs[0][0];
    if (!out) return true;
    const gain = this.muted ? 0 : this.gain;
    const available = this.writePos - this.readPos;
    if (this.primed && !this.low && available < 5600) {
      this.low = true;
      this.port.postMessage({type: 'low'});
    } else if (this.low && available >= this.preRoll - 1600) {
      this.low = false;
      this.port.postMessage({type: 'ready'});
    }
    const end = this.readPos + (out.length - 1) * this.step;
    if (this.primed && Math.ceil(end) >= this.writePos) {
      this.primed = false;
      this.port.postMessage({type: 'underrun', count: ++this.underruns});
    }
    for (let i = 0; i < out.length; i++) {
      if (this.primed) {
        const index = Math.floor(this.readPos);
        const a = this.ring[index & this.mask];
        const b = this.ring[(index + 1) & this.mask];
        this.lastSample = a + (b - a) * (this.readPos - index);
        this.readPos += this.step;
      } else {
        this.lastSample *= 0.96;
      }
      out[i] = this.lastSample * gain;
    }
    if (this.readPos - this.reported >= 800) {
      this.reported = this.readPos;
      this.port.postMessage({type: 'played', samples: this.readPos});
    }
    return true;
  }
}

registerProcessor('gpu-speaker-processor', GpuSpeakerProcessor);
