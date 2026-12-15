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
    this.preRoll = 1280; // Two 640-sample packets
    this.peak = 0;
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
    // Warn earlier when a long GPU stall eats into a larger reserve.
    this.peak = Math.max(available, this.peak - out.length * this.step / 4);
    const lowWater = Math.max(640, Math.min(5600, this.peak - 3200));
    if (this.primed && !this.low && available < lowWater) {
      this.low = true;
      this.port.postMessage({type: 'low'});
    } else if (this.low && available >= lowWater + 640) {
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
    if (this.readPos - this.reported >= 256) {
      this.reported = this.readPos;
      this.port.postMessage({type: 'played', samples: this.readPos});
    }
    return true;
  }
}

registerProcessor('gpu-speaker-processor', GpuSpeakerProcessor);
