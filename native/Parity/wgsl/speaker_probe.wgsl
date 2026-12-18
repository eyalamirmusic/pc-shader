// Parity probe for shaders/speaker.wgsl, appended to it the way main.js appends
// speaker.wgsl to pc_cpu.wgsl. Each case is seven u32 inputs; each result is
// the SpeakerStep with its sample as raw f32 bits, so outputs compare exactly.
const SPEAKER_CASES = 4096u;

@group(0) @binding(0) var<storage, read> probe_in: array<u32>;
@group(0) @binding(1) var<storage, read_write> probe_out: array<u32>;

@compute @workgroup_size(64)
fn speaker_probe(@builtin(global_invocation_id) id: vec3u) {
    let i = id.x;
    if (i >= SPEAKER_CASES) { return; }
    let b = i * 7u;
    let s = speaker_step(probe_in[b], probe_in[b + 1u], probe_in[b + 2u], probe_in[b + 3u],
                         probe_in[b + 4u], probe_in[b + 5u], probe_in[b + 6u]);
    probe_out[i * 4u] = s.count;
    probe_out[i * 4u + 1u] = s.period;
    probe_out[i * 4u + 2u] = s.level;
    probe_out[i * 4u + 3u] = bitcast<u32>(s.sample);
}
