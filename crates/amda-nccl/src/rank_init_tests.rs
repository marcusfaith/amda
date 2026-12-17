use super::*;
use std::time::{Duration, Instant};

fn foreign_process_id() -> NcclUniqueId {
    let mut id = NcclUniqueId::default();
    assert_eq!(ncclGetUniqueId(&mut id), NcclResultT::ncclSuccess);
    let foreign_pid = u64::from(std::process::id()) + 1;
    for (slot, byte) in id.internal[8..16].iter_mut().zip(foreign_pid.to_le_bytes()) {
        *slot = byte as c_char;
    }
    id
}

#[test]
fn foreign_process_unique_id_is_rejected_at_group_end() {
    let id = foreign_process_id();
    let key = unique_id_key(&id);

    let sentinel = 0x12345usize as NcclCommT;
    let mut comm = sentinel;
    assert_eq!(ncclGroupStart(), NcclResultT::ncclSuccess);
    let status = ncclCommInitRank(&mut comm, 2, id, 0);
    let group_status = ncclGroupEnd();

    assert_eq!(status, NcclResultT::ncclSuccess);
    assert_eq!(group_status, NcclResultT::ncclInvalidUsage);
    assert_eq!(comm, sentinel);
    let st = nccl_state().lock().expect("nccl state lock");
    assert!(!st.pending_cliques.contains_key(&key));
    assert!(!st.comms.values().any(|entry| entry.clique_key == key));
}

#[test]
fn foreign_process_unique_id_is_rejected_without_group() {
    let id = foreign_process_id();
    let key = unique_id_key(&id);
    let sentinel = 0x56789usize as NcclCommT;
    let mut comm = sentinel;
    let status = ncclCommInitRank(&mut comm, 2, id, 0);

    assert_eq!(status, NcclResultT::ncclInvalidUsage);
    assert_eq!(comm, sentinel);
    let st = nccl_state().lock().expect("nccl state lock");
    assert!(!st.pending_cliques.contains_key(&key));
    assert!(!st.comms.values().any(|entry| entry.clique_key == key));
}

#[test]
fn missing_rank_times_out_without_exposing_a_communicator() {
    let mut id = NcclUniqueId::default();
    assert_eq!(ncclGetUniqueId(&mut id), NcclResultT::ncclSuccess);
    let key = unique_id_key(&id);
    let api = resolve_cuda().expect("mock CUDA dispatch");

    let sentinel = 0x23456usize as NcclCommT;
    let mut comm = sentinel;
    let start = Instant::now();
    let result = register_rank_in_clique(
        api,
        &mut comm,
        2,
        key,
        0,
        0,
        Some(Duration::from_millis(30)),
    );
    assert_eq!(result, Err(NcclResultT::ncclInvalidUsage));
    assert!(start.elapsed() < Duration::from_secs(2));
    assert_eq!(comm, sentinel);

    let st = nccl_state().lock().expect("nccl state lock");
    assert!(!st.pending_cliques.contains_key(&key));
    assert!(!st.comms.values().any(|entry| entry.clique_key == key));
}

#[test]
fn timeout_wakes_other_waiting_rank_and_cleans_clique() {
    let mut id = NcclUniqueId::default();
    assert_eq!(ncclGetUniqueId(&mut id), NcclResultT::ncclSuccess);
    let key = unique_id_key(&id);
    let api = resolve_cuda().expect("mock CUDA dispatch");

    let second = std::thread::spawn(move || {
        let sentinel = 0x34567usize as NcclCommT;
        let mut comm = sentinel;
        let result =
            register_rank_in_clique(api, &mut comm, 3, key, 1, 0, Some(Duration::from_secs(5)));
        (result, comm as usize, sentinel as usize)
    });

    // Ensure rank 1 is already waiting before rank 0 starts its short timer.
    let ready_deadline = Instant::now() + Duration::from_secs(2);
    loop {
        let ready = {
            let st = nccl_state().lock().expect("nccl state lock");
            st.pending_cliques.get(&key).is_some_and(|clique| {
                clique.members.lock().expect("clique members lock")[1].is_some()
            })
        };
        if ready {
            break;
        }
        assert!(Instant::now() < ready_deadline, "rank 1 did not register");
        std::thread::sleep(Duration::from_millis(1));
    }

    let sentinel = 0x45678usize as NcclCommT;
    let mut comm = sentinel;
    let start = Instant::now();
    let first_result = register_rank_in_clique(
        api,
        &mut comm,
        3,
        key,
        0,
        0,
        Some(Duration::from_millis(30)),
    );
    let (second_result, second_comm, second_sentinel) = second.join().expect("rank 1 thread");
    assert!(start.elapsed() < Duration::from_secs(2));
    assert_eq!(first_result, Err(NcclResultT::ncclInvalidUsage));
    assert_eq!(comm, sentinel);
    assert_eq!(second_result, Err(NcclResultT::ncclInvalidUsage));
    assert_eq!(second_comm, second_sentinel);

    let st = nccl_state().lock().expect("nccl state lock");
    assert!(!st.pending_cliques.contains_key(&key));
    assert!(!st.comms.values().any(|entry| entry.clique_key == key));
}
