//! The current HAL has distinct storage for each virtual reservation. Reject
//! physical overlap until one handle can truly back multiple live mappings.
use amda_elf::IsaTarget;
use amda_hal::MockBackend;
use amda_runtime::{Context, Runtime, RuntimeError, VmmAccessProt, VMM_GRANULARITY as PAGE};
use std::sync::Arc;

fn context() -> Arc<Context> {
    Runtime::with_backend(Arc::new(MockBackend::with_isa(IsaTarget::Gfx1151)))
        .create_context(0)
        .unwrap()
}

fn read(ctx: &Context, address: u64) -> [u8; 8] {
    let mut bytes = [0; 8];
    ctx.copy_dtoh(&mut bytes, address).unwrap();
    bytes
}

fn map_read_write(ctx: &Context, address: u64, size: usize, handle: u64, offset: usize) {
    ctx.vmm_map(address, size, offset, handle).unwrap();
    ctx.vmm_set_access(address, size, VmmAccessProt::ReadWrite)
        .unwrap();
}

#[test]
fn overlapping_physical_alias_is_rejected_until_unmapped() {
    let ctx = context();
    let start = ctx.vmm_address_reserve(2 * PAGE, 0).unwrap();
    let other = start + PAGE as u64;
    let handle = ctx.vmm_create_physical(PAGE).unwrap();
    map_read_write(&ctx, start, PAGE, handle, 0);
    ctx.copy_htod(start + 37, &[0x7c; 8]).unwrap();
    ctx.synchronize().unwrap();

    let err = ctx.vmm_map(other, PAGE, 0, handle).unwrap_err();
    assert!(matches!(err, RuntimeError::InvalidArgument(_)), "{err:?}");
    assert_eq!(read(&ctx, start + 37), [0x7c; 8]);

    ctx.vmm_unmap(start, PAGE).unwrap();
    map_read_write(&ctx, other, PAGE, handle, 0);
    assert_eq!(read(&ctx, other + 37), [0x7c; 8]);
    ctx.vmm_unmap(other, PAGE).unwrap();
    ctx.vmm_release_physical(handle).unwrap();
    ctx.vmm_address_free(start, 2 * PAGE).unwrap();
}

#[test]
fn partial_physical_overlap_is_rejected_with_different_mapping_sizes() {
    let ctx = context();
    let base = ctx.vmm_address_reserve(3 * PAGE, 0).unwrap();
    let later = base + 2 * PAGE as u64;
    let handle = ctx.vmm_create_physical(2 * PAGE).unwrap();
    map_read_write(&ctx, base, 2 * PAGE, handle, 0);
    // Split the live mapping in the registry before checking physical overlap.
    ctx.vmm_set_access(base + PAGE as u64, PAGE, VmmAccessProt::ReadWrite)
        .unwrap();
    ctx.copy_htod(base + PAGE as u64 + 71, &[0xa5; 8]).unwrap();
    ctx.synchronize().unwrap();

    let err = ctx.vmm_map(later, PAGE, PAGE, handle).unwrap_err();
    assert!(matches!(err, RuntimeError::InvalidArgument(_)), "{err:?}");
    ctx.vmm_unmap(base, 2 * PAGE).unwrap();
    map_read_write(&ctx, later, PAGE, handle, PAGE);
    assert_eq!(read(&ctx, later + 71), [0xa5; 8]);

    ctx.vmm_unmap(later, PAGE).unwrap();
    ctx.vmm_release_physical(handle).unwrap();
    ctx.vmm_address_free(base, 3 * PAGE).unwrap();
}

#[test]
fn disjoint_offsets_can_coexist_and_remap_independently() {
    let ctx = context();
    let base = ctx.vmm_address_reserve(2 * PAGE, 0).unwrap();
    let other = base + PAGE as u64;
    let handle = ctx.vmm_create_physical(2 * PAGE).unwrap();
    map_read_write(&ctx, base, PAGE, handle, 0);
    map_read_write(&ctx, other, PAGE, handle, PAGE);
    ctx.copy_htod(base + 19, &[0x23; 8]).unwrap();
    ctx.copy_htod(other + 19, &[0x91; 8]).unwrap();
    ctx.synchronize().unwrap();
    assert_eq!(read(&ctx, base + 19), [0x23; 8]);
    assert_eq!(read(&ctx, other + 19), [0x91; 8]);

    ctx.vmm_unmap(base, PAGE).unwrap();
    map_read_write(&ctx, base, PAGE, handle, 0);
    assert_eq!(read(&ctx, base + 19), [0x23; 8]);
    assert_eq!(read(&ctx, other + 19), [0x91; 8]);
    ctx.vmm_unmap(base, PAGE).unwrap();
    ctx.vmm_unmap(other, PAGE).unwrap();
    ctx.vmm_release_physical(handle).unwrap();
    ctx.vmm_address_free(base, 2 * PAGE).unwrap();
}

#[test]
fn released_handle_keeps_existing_mapping_but_blocks_new_map() {
    let ctx = context();
    let base = ctx.vmm_address_reserve(2 * PAGE, 0).unwrap();
    let other = base + PAGE as u64;
    let handle = ctx.vmm_create_physical(PAGE).unwrap();
    map_read_write(&ctx, base, PAGE, handle, 0);
    ctx.vmm_release_physical(handle).unwrap();
    assert!(ctx.vmm_map(other, PAGE, 0, handle).is_err());
    ctx.copy_htod(base + 19, &[0xd2; 8]).unwrap();
    ctx.synchronize().unwrap();
    assert_eq!(read(&ctx, base + 19), [0xd2; 8]);
    ctx.vmm_unmap(base, PAGE).unwrap();
    ctx.vmm_address_free(base, 2 * PAGE).unwrap();
}
