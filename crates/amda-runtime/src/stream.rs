//! Streams (wrapping HAL AQL queues) and Events (wrapping HSA signals & timestamps).

use crate::error::RuntimeError;
use amda_hal::{
    encode_aql_header, AqlPacketType, BarrierAndPacket, DeviceBackend, FenceScope, QueueId,
    SignalId,
};
use std::sync::Mutex;
use std::time::Instant;

/// Event flag: default event creation (timing enabled).
pub const CU_EVENT_DEFAULT: u32 = 0x0;
/// Event flag: use blocking host synchronization.
pub const CU_EVENT_BLOCKING_SYNC: u32 = 0x1;
/// Event flag: disable timing data collection (`cuEventElapsedTime` returns `InvalidHandle`).
pub const CU_EVENT_DISABLE_TIMING: u32 = 0x2;
/// Event flag: interprocess event handle (requires `CU_EVENT_DISABLE_TIMING`).
pub const CU_EVENT_INTERPROCESS: u32 = 0x4;

pub(crate) fn acquire_pooled_signal(
    backend: &dyn DeviceBackend,
    pool: Option<&Mutex<Vec<SignalId>>>,
    retired: Option<&Mutex<Vec<SignalId>>>,
    initial_value: i64,
) -> Result<SignalId, RuntimeError> {
    if let Some(ret_lock) = retired {
        let mut reclaimed = Vec::new();
        {
            let mut ret = ret_lock.lock().expect("retired signals lock");
            let mut idx = 0usize;
            while idx < ret.len() {
                let sig = ret[idx];
                if backend.signal_load(sig).is_ok_and(|v| v <= 0) {
                    reclaimed.push(ret.swap_remove(idx));
                } else {
                    idx += 1;
                }
            }
        }
        if let Some(chosen) = reclaimed.pop() {
            if let Some(pool_lock) = pool {
                if !reclaimed.is_empty() {
                    pool_lock
                        .lock()
                        .expect("signal pool lock")
                        .extend(reclaimed);
                }
            } else {
                for extra in reclaimed {
                    let _ = backend.destroy_signal(extra);
                }
            }
            backend.signal_store(chosen, initial_value)?;
            return Ok(chosen);
        }
    }

    if let Some(pool_lock) = pool {
        let candidate = pool_lock.lock().expect("signal pool lock").pop();
        if let Some(sig) = candidate {
            backend.signal_store(sig, initial_value)?;
            return Ok(sig);
        }
    }

    Ok(backend.create_signal(initial_value)?)
}

pub(crate) fn release_pooled_signal(
    backend: &dyn DeviceBackend,
    pool: Option<&Mutex<Vec<SignalId>>>,
    sig: SignalId,
) {
    if let Some(pool_lock) = pool {
        pool_lock.lock().expect("signal pool lock").push(sig);
    } else {
        let _ = backend.destroy_signal(sig);
    }
}

/// Execution stream backed by a dedicated hardware AQL queue.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Stream {
    pub queue_id: QueueId,
    pub flags: u32,
}

impl Stream {
    /// Enqueues a barrier packet with a fresh signal and waits for completion.
    pub fn synchronize(&self, backend: &dyn DeviceBackend) -> Result<(), RuntimeError> {
        self.synchronize_with_pool(backend, None)
    }

    /// Enqueues a barrier packet using `pool` (if provided) and waits for completion.
    /// If `signal_wait` errs or times out after packet submission, `sig` is quarantined/leaked
    /// rather than recycled or destroyed while a hung GPU might still write to it.
    pub(crate) fn synchronize_with_pool(
        &self,
        backend: &dyn DeviceBackend,
        pool: Option<&Mutex<Vec<SignalId>>>,
    ) -> Result<(), RuntimeError> {
        let sig = acquire_pooled_signal(backend, pool, None, 1)?;
        let pkt = BarrierAndPacket {
            header: encode_aql_header(
                AqlPacketType::BarrierAnd,
                true,
                FenceScope::System,
                FenceScope::System,
            ),
            reserved0: 0,
            reserved1: 0,
            dep_signal: [0; 5],
            reserved2: 0,
            completion_signal: sig.0,
        };
        if let Err(submit_err) = backend.submit_aql_packet(self.queue_id, &pkt.to_bytes()) {
            release_pooled_signal(backend, pool, sig);
            return Err(submit_err.into());
        }
        match backend.signal_wait(sig, 0) {
            Ok(()) => {
                backend.queue_fence_completed(self.queue_id, sig);
                release_pooled_signal(backend, pool, sig);
                Ok(())
            }
            Err(wait_err) => {
                // Quarantine/leak `sig` while GPU queue work may still be in flight.
                Err(wait_err.into())
            }
        }
    }

    /// Enqueues a hardware barrier packet waiting for `event`'s signal before proceeding.
    pub fn wait_event(&self, backend: &dyn DeviceBackend, event: &Event) -> Result<(), RuntimeError> {
        let Some(sig) = event.current_signal_id() else {
            return Ok(());
        };
        let pkt = BarrierAndPacket {
            header: encode_aql_header(
                AqlPacketType::BarrierAnd,
                true,
                FenceScope::System,
                FenceScope::System,
            ),
            reserved0: 0,
            reserved1: 0,
            dep_signal: [sig.0, 0, 0, 0, 0],
            reserved2: 0,
            completion_signal: 0,
        };
        backend.submit_aql_packet(self.queue_id, &pkt.to_bytes())?;
        Ok(())
    }
}

#[derive(Default)]
struct EventTimingState {
    recorded_at: Option<Instant>,
    completed_at: Option<Instant>,
    captured_noop: bool,
}

/// Synchronization and timing event lazily backed by an HSA hardware signal.
pub struct Event {
    pub signal_id: Mutex<Option<SignalId>>,
    pub flags: u32,
    timing: Mutex<EventTimingState>,
}

impl Event {
    /// Creates a new unrecorded event without eagerly allocating a hardware signal.
    pub fn new_unrecorded(flags: u32) -> Self {
        Self {
            signal_id: Mutex::new(None),
            flags,
            timing: Mutex::new(EventTimingState::default()),
        }
    }

    /// Creates a new event wrapping an existing `signal_id`.
    pub fn new(signal_id: SignalId, flags: u32) -> Self {
        Self {
            signal_id: Mutex::new(Some(signal_id)),
            flags,
            timing: Mutex::new(EventTimingState::default()),
        }
    }

    /// Returns the currently bound [`SignalId`], if this event has been recorded on a live stream.
    pub fn current_signal_id(&self) -> Option<SignalId> {
        *self.signal_id.lock().expect("event signal lock")
    }

    pub(crate) fn take_signal_id(&self) -> Option<SignalId> {
        self.signal_id.lock().expect("event signal lock").take()
    }

    /// Records the event on `stream` by submitting an AQL barrier referencing its signal.
    pub fn record(
        &self,
        backend: &dyn DeviceBackend,
        stream: Stream,
    ) -> Result<(), RuntimeError> {
        self.record_with_pool(backend, stream, None, None)
    }

    /// Records the event on `stream`, retiring any still-in-flight `SignalId` (`> 0`) into
    /// `retired` and acquiring a fresh `SignalId(1)` from `pool`.
    pub(crate) fn record_with_pool(
        &self,
        backend: &dyn DeviceBackend,
        stream: Stream,
        pool: Option<&Mutex<Vec<SignalId>>>,
        retired: Option<&Mutex<Vec<SignalId>>>,
    ) -> Result<(), RuntimeError> {
        let active_sig = {
            let mut slot = self.signal_id.lock().expect("event signal lock");
            match *slot {
                Some(old_sig) => {
                    if backend.signal_load(old_sig)? > 0 {
                        if let Some(ret_lock) = retired {
                            ret_lock.lock().expect("retired signals lock").push(old_sig);
                        }
                        let fresh = acquire_pooled_signal(backend, pool, retired, 1)?;
                        *slot = Some(fresh);
                        fresh
                    } else {
                        backend.signal_store(old_sig, 1)?;
                        old_sig
                    }
                }
                None => {
                    let fresh = acquire_pooled_signal(backend, pool, retired, 1)?;
                    *slot = Some(fresh);
                    fresh
                }
            }
        };

        let recorded_now = Instant::now();
        {
            let mut st = self.timing.lock().expect("event timestamp lock");
            st.recorded_at = Some(recorded_now);
            st.completed_at = None;
            st.captured_noop = false;
        }
        let pkt = BarrierAndPacket {
            header: encode_aql_header(
                AqlPacketType::BarrierAnd,
                true,
                FenceScope::System,
                FenceScope::System,
            ),
            reserved0: 0,
            reserved1: 0,
            dep_signal: [0; 5],
            reserved2: 0,
            completion_signal: active_sig.0,
        };
        backend.submit_aql_packet(stream.queue_id, &pkt.to_bytes())?;
        if backend.signal_load(active_sig)? <= 0 {
            let mut st = self.timing.lock().expect("event timestamp lock");
            st.completed_at = Some(Instant::now());
        }
        Ok(())
    }

    /// Marks the event as recorded during stream capture without submitting a live AQL barrier.
    pub fn record_captured_noop(&self) {
        let now = Instant::now();
        let mut st = self.timing.lock().expect("event timestamp lock");
        st.recorded_at = Some(now);
        st.completed_at = Some(now);
        st.captured_noop = true;
    }

    /// Blocks until the event has completed.
    pub fn synchronize(&self, backend: &dyn DeviceBackend) -> Result<(), RuntimeError> {
        if let Some(sig) = self.current_signal_id() {
            backend.signal_wait(sig, 0)?;
        }
        let mut st = self.timing.lock().expect("event timestamp lock");
        if st.recorded_at.is_some() && st.completed_at.is_none() {
            st.completed_at = Some(Instant::now());
        }
        Ok(())
    }

    /// Queries non-blockingly whether the event's completion signal has reached `<= 0`.
    pub fn query(&self, backend: &dyn DeviceBackend) -> Result<bool, RuntimeError> {
        let done = match self.current_signal_id() {
            Some(sig) => backend.signal_load(sig)? <= 0,
            None => true,
        };
        if done {
            let mut st = self.timing.lock().expect("event timestamp lock");
            if st.recorded_at.is_some() && st.completed_at.is_none() {
                st.completed_at = Some(Instant::now());
            }
        }
        Ok(done)
    }

    /// Computes elapsed milliseconds between `start` and `end`, verifying hardware completion
    /// and preferring backend/hardware HSA signal timestamps over host fallback timestamps.
    pub fn elapsed_ms_with_backend(
        start: &Event,
        end: &Event,
        backend: &dyn DeviceBackend,
    ) -> Result<f32, RuntimeError> {
        if (start.flags & CU_EVENT_DISABLE_TIMING) != 0
            || (end.flags & CU_EVENT_DISABLE_TIMING) != 0
        {
            return Err(RuntimeError::InvalidHandle(
                "event created with timing disabled",
            ));
        }

        let start_done = start.query(backend)?;
        let end_done = end.query(backend)?;
        if !start_done || !end_done {
            return Err(RuntimeError::NotReady);
        }

        let start_noop = start.timing.lock().expect("event timestamp lock").captured_noop;
        let end_noop = end.timing.lock().expect("event timestamp lock").captured_noop;
        if !start_noop && !end_noop {
            if let (Some(sig0), Some(sig1)) = (start.current_signal_id(), end.current_signal_id()) {
                let ts_start = backend.signal_timestamps_ns(sig0)?;
                let ts_end = backend.signal_timestamps_ns(sig1)?;
                if let (Some((_, end_t0)), Some((_, end_t1))) = (ts_start, ts_end) {
                    return Ok(((end_t1 as f64 - end_t0 as f64) / 1_000_000.0) as f32);
                }
            }
        }

        Self::elapsed_ms(start, end)
    }

    /// Computes elapsed milliseconds between `start` and `end` from host fallback timestamps.
    pub fn elapsed_ms(start: &Event, end: &Event) -> Result<f32, RuntimeError> {
        if (start.flags & CU_EVENT_DISABLE_TIMING) != 0
            || (end.flags & CU_EVENT_DISABLE_TIMING) != 0
        {
            return Err(RuntimeError::InvalidHandle(
                "event created with timing disabled",
            ));
        }
        let (rec0, comp0) = {
            let st = start.timing.lock().expect("event timestamp lock");
            (st.recorded_at, st.completed_at)
        };
        let (rec1, comp1) = {
            let st = end.timing.lock().expect("event timestamp lock");
            (st.recorded_at, st.completed_at)
        };

        if let (Some(c0), Some(c1)) = (comp0, comp1) {
            if c1 >= c0 {
                return Ok((c1.saturating_duration_since(c0).as_secs_f64() * 1000.0) as f32);
            }
            if let Some(r0) = rec0 {
                return Ok((c1.saturating_duration_since(r0).as_secs_f64() * 1000.0) as f32);
            }
        }

        match (rec0, rec1) {
            (Some(s), Some(e)) => {
                let dur = e.saturating_duration_since(s);
                Ok((dur.as_secs_f64() * 1000.0) as f32)
            }
            _ => Err(RuntimeError::NotReady),
        }
    }
}
