//! Streams (wrapping HAL AQL queues) and Events (wrapping HSA signals & timestamps).

use crate::error::RuntimeError;
use amda_hal::{
    encode_aql_header, AqlPacketType, BarrierAndPacket, DeviceBackend, FenceScope, QueueId,
    SignalId,
};
use std::sync::{Arc, Mutex, OnceLock, Weak};
use std::time::Instant;

/// Event flag: default event creation (timing enabled).
pub const CU_EVENT_DEFAULT: u32 = 0x0;
/// Event flag: use blocking host synchronization.
pub const CU_EVENT_BLOCKING_SYNC: u32 = 0x1;
/// Event flag: disable timing data collection (`cuEventElapsedTime` returns `InvalidHandle`).
pub const CU_EVENT_DISABLE_TIMING: u32 = 0x2;
/// Event flag: interprocess event handle (requires `CU_EVENT_DISABLE_TIMING`).
pub const CU_EVENT_INTERPROCESS: u32 = 0x4;

// Shared across all contexts of a runtime. Each submitted wait pins the exact
// recording it read, even when the two queues belong to different contexts.
#[derive(Default)]
pub(crate) struct EventRetirement {
    waits: Vec<(SignalId, Arc<EventRecording>)>,
    records: Vec<Arc<EventRecording>>,
}

impl EventRetirement {
    pub(crate) fn reclaim(
        &mut self,
        backend: &dyn DeviceBackend,
        pool: Option<&Mutex<Vec<SignalId>>>,
    ) {
        // A failed load is not evidence of completion. Keep both references.
        self.waits.retain(|(done, _)| {
            if matches!(backend.signal_load(*done), Ok(0)) {
                release_pooled_signal(backend, pool, *done);
                false
            } else {
                true
            }
        });
        self.records.retain_mut(|entry| {
            // No queue wait, host snapshot or concurrent submitter still has access.
            let Some(record) = Arc::get_mut(entry) else {
                return true;
            };
            let Some(sig) = record.signal else {
                return false;
            };
            if matches!(backend.signal_load(sig), Ok(0)) {
                release_pooled_signal(backend, pool, sig);
                false
            } else {
                true
            }
        });
    }

    fn retire(&mut self, record: Arc<EventRecording>) {
        if record.signal.is_some() {
            self.records.push(record);
        }
    }
}

pub(crate) fn acquire_pooled_signal(
    backend: &dyn DeviceBackend,
    pool: Option<&Mutex<Vec<SignalId>>>,
    retired: Option<&Mutex<EventRetirement>>,
    initial_value: i64,
) -> Result<SignalId, RuntimeError> {
    if let Some(retired) = retired {
        retired
            .lock()
            .expect("event retirement lock")
            .reclaim(backend, pool);
    }
    if let Some(pool) = pool {
        let candidate = pool.lock().expect("signal pool lock").pop();
        if let Some(sig) = candidate {
            if let Err(e) = backend.signal_store(sig, initial_value) {
                // No packet can reference this idle signal.
                let _ = backend.destroy_signal(sig);
                return Err(e.into());
            }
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
                release_pooled_signal(backend, pool, sig);
                Ok(())
            }
            Err(wait_err) => {
                // Quarantine/leak `sig` while GPU queue work may still be in flight.
                Err(wait_err.into())
            }
        }
    }

    /// Enqueues a barrier against the recording visible when this wait is issued.
    pub fn wait_event(
        &self,
        backend: &dyn DeviceBackend,
        event: &Event,
    ) -> Result<(), RuntimeError> {
        self.wait_event_with_pool(backend, event, None).map(|_| ())
    }

    pub(crate) fn wait_event_with_pool(
        &self,
        backend: &dyn DeviceBackend,
        event: &Event,
        pool: Option<&Mutex<Vec<SignalId>>>,
    ) -> Result<bool, RuntimeError> {
        event.check_backend(backend)?;
        let Some(record) = event.snapshot() else {
            return Ok(false);
        };
        let Some(signal) = record.signal else {
            return Ok(false);
        };
        // Holding the snapshot also closes the gap between looking up the
        // dependency and publishing the wait to the retirement list.
        let done = submit_barrier(backend, *self, Some(signal), pool, &event.retired)?;
        event
            .retired
            .lock()
            .expect("event retirement lock")
            .waits
            .push((done, record));
        Ok(true)
    }
}

fn submit_barrier(
    backend: &dyn DeviceBackend,
    stream: Stream,
    dependency: Option<SignalId>,
    pool: Option<&Mutex<Vec<SignalId>>>,
    retired: &Mutex<EventRetirement>,
) -> Result<SignalId, RuntimeError> {
    let done = acquire_pooled_signal(backend, pool, Some(retired), 1)?;
    let pkt = BarrierAndPacket {
        header: encode_aql_header(
            AqlPacketType::BarrierAnd,
            true,
            FenceScope::System,
            FenceScope::System,
        ),
        reserved0: 0,
        reserved1: 0,
        dep_signal: [dependency.map_or(0, |s| s.0), 0, 0, 0, 0],
        reserved2: 0,
        completion_signal: done.0,
    };
    if let Err(e) = backend.submit_aql_packet(stream.queue_id, &pkt.to_bytes()) {
        release_pooled_signal(backend, pool, done);
        return Err(e.into());
    }
    Ok(done)
}

/// An immutable binding to one event recording. Holding a snapshot prevents
/// its hardware signal from being recycled during host waits or timing reads.
#[derive(Default)]
pub struct EventRecording {
    owner: Option<Weak<dyn DeviceBackend>>,
    signal: Option<SignalId>,
    recorded_at: Option<Instant>,
    completed_at: OnceLock<Instant>,
}

// IDs are backend-local. Two virtual GPUs can both have a valid signal #3.
// A weak pointer preserves allocation identity without retaining an old backend.
fn check_owner(
    owner: &Option<Weak<dyn DeviceBackend>>,
    backend: &dyn DeviceBackend,
) -> Result<(), RuntimeError> {
    if owner
        .as_ref()
        .is_some_and(|p| !std::ptr::addr_eq(p.as_ptr(), backend))
    {
        return Err(RuntimeError::InvalidHandle(
            "event belongs to a different backend",
        ));
    }
    Ok(())
}

impl EventRecording {
    fn mark_complete(&self) {
        if self.recorded_at.is_some() {
            self.completed_at.get_or_init(Instant::now);
        }
    }

    /// Waits for this particular recording even if the original event changes.
    pub fn synchronize(&self, backend: &dyn DeviceBackend) -> Result<(), RuntimeError> {
        check_owner(&self.owner, backend)?;
        if let Some(sig) = self.signal {
            backend.signal_wait(sig, 0)?;
        }
        self.mark_complete();
        Ok(())
    }

    fn query(&self, backend: &dyn DeviceBackend) -> Result<bool, RuntimeError> {
        check_owner(&self.owner, backend)?;
        if let Some(sig) = self.signal {
            if backend.signal_load(sig)? != 0 {
                return Ok(false);
            }
        }
        self.mark_complete();
        Ok(true)
    }
}

/// A synchronization and timing event. Re-recording replaces only the current
/// binding. Existing waiters keep a snapshot of the previous recording.
pub struct Event {
    pub flags: u32,
    current: Mutex<Option<Arc<EventRecording>>>,
    owner: Option<Weak<dyn DeviceBackend>>,
    retired: Arc<Mutex<EventRetirement>>,
}

impl Drop for Event {
    fn drop(&mut self) {
        if let Some(record) = self.current.get_mut().expect("event lock").take() {
            self.retired
                .lock()
                .expect("event retirement lock")
                .retire(record);
        }
    }
}

impl Event {
    /// Creates a new unrecorded event without eagerly allocating a hardware signal.
    /// Standalone events must always be used with the same backend. Prefer Context::create_event.
    pub fn new_unrecorded(flags: u32) -> Self {
        Self::with_retirement(flags, Arc::default(), None)
    }

    pub(crate) fn with_retirement(
        flags: u32,
        retired: Arc<Mutex<EventRetirement>>,
        owner: Option<Weak<dyn DeviceBackend>>,
    ) -> Self {
        Self {
            flags,
            current: Mutex::new(None),
            owner,
            retired,
        }
    }

    /// Creates a new event wrapping an existing `signal_id`.
    /// Always use the backend that allocated this signal.
    pub fn new(signal_id: SignalId, flags: u32) -> Self {
        Self {
            owner: None,
            flags,
            current: Mutex::new(Some(Arc::new(EventRecording {
                signal: Some(signal_id),
                ..EventRecording::default()
            }))),
            retired: Arc::default(),
        }
    }

    pub(crate) fn check_backend(&self, backend: &dyn DeviceBackend) -> Result<(), RuntimeError> {
        check_owner(&self.owner, backend)
    }

    /// Takes a stable reference to the current recording without holding a lock during a wait.
    pub fn snapshot(&self) -> Option<Arc<EventRecording>> {
        self.current.lock().expect("event lock").clone()
    }

    /// Returns the current live signal for inspection. Use a snapshot for synchronization.
    pub fn current_signal_id(&self) -> Option<SignalId> {
        self.snapshot().and_then(|record| record.signal)
    }

    pub(crate) fn retire_into(self, retired: &Mutex<EventRetirement>) {
        let source = Arc::clone(&self.retired);
        drop(self);
        // Standalone Event::new[_unrecorded] has a private retirement list.
        // Adopt it on explicit destruction. Context-created events already
        // share the runtime's list, so there is nothing to transfer.
        if let Ok(owned) = Arc::try_unwrap(source) {
            let mut pending = owned.into_inner().expect("event retirement lock");
            let mut target = retired.lock().expect("event retirement lock");
            target.waits.append(&mut pending.waits);
            target.records.append(&mut pending.records);
        }
    }

    /// Records the event on `stream` by submitting an AQL barrier referencing its signal.
    pub fn record(&self, backend: &dyn DeviceBackend, stream: Stream) -> Result<(), RuntimeError> {
        self.record_with_pool(backend, stream, None)
    }

    pub(crate) fn record_with_pool(
        &self,
        backend: &dyn DeviceBackend,
        stream: Stream,
        pool: Option<&Mutex<Vec<SignalId>>>,
    ) -> Result<(), RuntimeError> {
        self.check_backend(backend)?;
        let mut current = self.current.lock().expect("event lock");
        let recorded_at = Instant::now();
        // Publish only after successful submission. Failed attempts leave the
        // old signal, queued dependencies and timestamps completely intact.
        let sig = submit_barrier(backend, stream, None, pool, &self.retired)?;
        let next = Arc::new(EventRecording {
            owner: self.owner.clone(),
            signal: Some(sig),
            recorded_at: Some(recorded_at),
            ..EventRecording::default()
        });
        if let Some(old) = current.replace(next.clone()) {
            self.retired
                .lock()
                .expect("event retirement lock")
                .retire(old);
        }
        drop(current);
        // Timing is opportunistic. A failed probe after publication cannot
        // undo the submission or release a signal the queue can still access.
        let _ = next.query(backend);
        Ok(())
    }

    /// Records a capture-only timestamp without a live queue dependency.
    pub fn record_captured_noop(&self) {
        let now = Instant::now();
        let next = Arc::new(EventRecording {
            owner: self.owner.clone(),
            signal: None,
            recorded_at: Some(now),
            completed_at: OnceLock::from(now),
        });
        let mut current = self.current.lock().expect("event lock");
        if let Some(old) = current.replace(next) {
            self.retired
                .lock()
                .expect("event retirement lock")
                .retire(old);
        }
    }

    /// Blocks until the event has completed.
    pub fn synchronize(&self, backend: &dyn DeviceBackend) -> Result<(), RuntimeError> {
        if let Some(record) = self.snapshot() {
            record.synchronize(backend)?;
        }
        Ok(())
    }

    /// Queries the completion of the most recent recording without waiting.
    pub fn query(&self, backend: &dyn DeviceBackend) -> Result<bool, RuntimeError> {
        self.snapshot()
            .map_or(Ok(true), |record| record.query(backend))
    }

    fn timed_pair(
        start: &Event,
        end: &Event,
    ) -> Result<(Arc<EventRecording>, Arc<EventRecording>), RuntimeError> {
        if (start.flags | end.flags) & CU_EVENT_DISABLE_TIMING != 0 {
            return Err(RuntimeError::InvalidHandle(
                "event created with timing disabled",
            ));
        }
        let a = start.snapshot().ok_or(RuntimeError::NotReady)?;
        let b = if std::ptr::eq(start, end) {
            a.clone()
        } else {
            end.snapshot().ok_or(RuntimeError::NotReady)?
        };
        Ok((a, b))
    }

    /// Computes elapsed milliseconds using the same snapshots for readiness and timestamps.
    pub fn elapsed_ms_with_backend(
        start: &Event,
        end: &Event,
        backend: &dyn DeviceBackend,
    ) -> Result<f32, RuntimeError> {
        let (a, b) = Self::timed_pair(start, end)?;
        if !a.query(backend)? || !b.query(backend)? {
            return Err(RuntimeError::NotReady);
        }
        if let (Some(sig0), Some(sig1)) = (a.signal, b.signal) {
            let ts_start = backend.signal_timestamps_ns(sig0)?;
            let ts_end = backend.signal_timestamps_ns(sig1)?;
            if let (Some((_, end_t0)), Some((_, end_t1))) = (ts_start, ts_end) {
                return Ok(((end_t1 as f64 - end_t0 as f64) / 1_000_000.0) as f32);
            }
        }
        Self::host_elapsed_ms(&a, &b)
    }

    /// Computes elapsed milliseconds between two events from host fallback timestamps.
    pub fn elapsed_ms(start: &Event, end: &Event) -> Result<f32, RuntimeError> {
        let (a, b) = Self::timed_pair(start, end)?;
        Self::host_elapsed_ms(&a, &b)
    }

    fn host_elapsed_ms(start: &EventRecording, end: &EventRecording) -> Result<f32, RuntimeError> {
        let (rec0, comp0) = (start.recorded_at, start.completed_at.get().copied());
        let (rec1, comp1) = (end.recorded_at, end.completed_at.get().copied());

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
