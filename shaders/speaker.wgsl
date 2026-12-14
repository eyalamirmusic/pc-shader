// Integrate the high part of each PIT channel 2 pulse over the actual PIT
// clocks in this PCM sample. OUT and the audible waveform use the same edge.
struct SpeakerStep {
    count: u32,
    period: u32,
    level: u32,
    sample: f32,
}

fn speaker_step(ticks: u32, control: u32, mode: u32, reload: u32,
                count: u32, period: u32, level: u32) -> SpeakerStep {
    let enabled = (control & 2u) != 0u;
    if ((control & 1u) == 0u) {
        return SpeakerStep(count, period, level, select(0.5, 1.0, enabled));
    }
    if (period == 0u) {
        return SpeakerStep(count, period, level, select(0.5, f32(level), enabled));
    }
    if (mode == 0u) {
        let low = min(ticks, count);
        let high = 1.0 - f32(low) / f32(ticks);
        return SpeakerStep(count - low, period, select(0u, 1u, count <= ticks), select(0.5, high, enabled));
    }
    // Mode 2 pulses low for one tick. Mode 3 rounds odd high times up.
    let low = select(period >> 1u, 1u, mode == 2u);
    var high = min(ticks, max(count, low) - low);
    var remaining = count - ticks;
    var next_period = period;
    var low_ticks = low;
    if (count <= ticks) {
        next_period = max(1u, reload);
        low_ticks = select(next_period >> 1u, 1u, mode == 2u);
        let rest = ticks - count;
        let duty = next_period - low_ticks;
        high += (rest / next_period) * duty + min(rest % next_period, duty);
        remaining = next_period - rest % next_period;
    }
    return SpeakerStep(remaining, next_period, select(0u, 1u, remaining > low_ticks),
                       select(0.5, f32(high) / f32(ticks), enabled));
}
