import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import test from 'node:test';
import { runInNewContext } from 'node:vm';

function speaker(sampleRate) {
  let Processor;
  const messages = [];
  runInNewContext(readFileSync(new URL('../audio-worklet.js', import.meta.url), 'utf8'), {
    sampleRate, Float32Array,
    AudioWorkletProcessor: class {
      port = {postMessage: message => messages.push(message)};
    },
    registerProcessor(name, ctor) { Processor = ctor; },
  });
  const instance = new Processor();
  return {
    get messages() { return messages.filter(m => m.type !== 'played'); },
    get played() { return messages.filter(m => m.type === 'played').at(-1)?.samples ?? 0; },
    send(data) { instance.port.onmessage({data}); },
    render() {
      const samples = new Float32Array(128);
      instance.process([], [[samples]]);
      return samples;
    },
  };
}

for (const rate of [44100, 48000]) {
  test(`fixed pitch across ring wrap and bursty packets at ${rate} Hz`, () => {
    const audio = speaker(rate);
    audio.send({type: 'gain', value: 1});
    const tone = i => Math.sin(2 * Math.PI * 440 * i / 48000);
    let sent = 0;
    for (let i = 0; i < 2 * rate; i += 128) {
      while (sent - i * 48000 / rate < (i === 0 ? 9600 : 6400)) {
        for (let j = 0; j < 3; j++) audio.send(Float32Array.from({length: 800}, () => tone(sent++)));
      }
      const out = audio.render();
      for (let j = 0; j < out.length; j++) {
        assert.ok(Math.abs(out[j] - tone((i + j) * 48000 / rate)) < 0.001);
      }
    }
    assert.equal(audio.messages.length, 0);
    assert.ok(Math.abs(audio.played - 96000) < 1000);
  });
}

test('two short packets start playback and request a refill within 256 samples', () => {
  const audio = speaker(48000);
  const packet = new Float32Array(640).fill(1);
  audio.send(packet);
  audio.send(packet);
  assert.ok(audio.render()[0] > 0);
  audio.render();
  assert.equal(audio.played, 256);
});

test('warns before a stall exhausts the GPU reserve', () => {
  const audio = speaker(48000);
  const packet = new Float32Array(800).fill(1);
  for (let i = 0; i < 12; i++) audio.send(packet);
  for (let i = 0; i < 40; i++) assert.ok(audio.render()[0] > 0);
  assert.deepEqual(audio.messages.map(m => m.type), ['low']);
  for (let i = 0; i < 3; i++) audio.send(packet);
  assert.ok(audio.render()[0] > 0);
  assert.equal(audio.messages.at(-1).type, 'ready');
});

test('one underrun per gap, then buffer before resuming', () => {
  const audio = speaker(48000);
  const packet = new Float32Array(800).fill(1);
  audio.send(packet);
  audio.send(packet);
  for (let i = 0; i < 12; i++) assert.ok(audio.render()[0] > 0);
  assert.deepEqual(audio.messages.map(m => m.type), ['low']);
  for (let i = 0; i < 10; i++) audio.render();
  assert.deepEqual(audio.messages.map(m => m.type), ['low', 'underrun']);
  const played = audio.played;
  audio.send(packet);
  for (let i = 0; i < 10; i++) assert.ok(audio.render()[0] < 0.001);
  assert.equal(audio.played, played);
  audio.send(packet);
  assert.ok(audio.render()[0] > 0);
  assert.equal(audio.messages.at(-1).type, 'ready');
});
