# SPDX-License-Identifier: Apache-2.0
"""Replay arrived peer slots. No RDMA or running proxy is required."""
import torch


def check_strands_fp32(test, device):
    """Integer mantissas and dyadic scales keep even the largest partial below 2**24 units."""
    from ml5_spark import strands

    n, k = 16, 5632
    g = torch.Generator().manual_seed(4107)
    values = torch.randint(-64, 65, (n, k), generator=g).to(torch.float8_e4m3fn)
    scales = torch.randint(114, 118, (n, k // 32), generator=g, dtype=torch.uint8)
    x = torch.randint(-4, 5, (16, k), generator=g).bfloat16()
    # Halfway to the next BF16 in both directions. The last K64 must contribute.
    values.view(torch.uint8)[:2].zero_()
    values.view(torch.uint8)[:2, :2] = torch.tensor([[64., 64.], [64., 64.]]).to(torch.float8_e4m3fn).view(torch.uint8)
    values.view(torch.uint8)[:2, -1] = torch.tensor([.5, 1.5]).to(torch.float8_e4m3fn).view(torch.uint8)
    scales[:2] = 116
    x[0] = 1
    w = values.float() * torch.exp2(scales.float() - 127).repeat_interleave(32, 1)
    exact = x.float() @ w.T
    packed = strands.pack(values.to(device), scales.to(device))
    for rows in (3, 12, 16):
        for mode in strands._modes(k):
            packed.across = frozenset([rows]) if mode == "split" else frozenset()
            packed.deep = frozenset([rows]) if mode == "deep" else frozenset()
            got = strands.multiply(packed, x[:rows].to(device)).cpu()
            ref = exact[:rows]
            test.assertTrue(torch.equal(got.view(torch.int16), ref.bfloat16().view(torch.int16)), (rows, mode))
            test.assertTrue(((got.float() - ref).abs() <= ref.abs() / 256).all(), (rows, mode))


def check_reduction(test, device, world, rank, rows, reads, pre_add=False):
    from ml5_spark import sm121

    h = 5632
    g = torch.Generator(device=device).manual_seed(123 + rank)
    normal = lambda *shape: torch.randn(*shape, generator=g, device=device)
    seq = rank + 1
    stream = torch.cuda.current_stream().cuda_stream if device == "cuda" else 0
    peers = normal(world, 2, rows, h).bfloat16()
    parts = peers[:, seq & 1]
    local = parts[rank].clone()
    addend = normal(rows, h).bfloat16() if pre_add else None
    if pre_add:
        # A local half-ULP must round before the peer cancels its leading bit.
        parts[:, 0, :2] = 0
        parts[(rank + 1) % world, 0, :2] = -1
        local[0, :2] = torch.tensor([1, 1 + 1/128], device=device)
        addend[0, :2] = 1/256
        parts[rank].copy_((local.float() + addend.float()).bfloat16())
    sent = parts[rank].clone()
    total = parts[0].float()
    for part in parts[1:]:
        total += part
    parts[rank].fill_(float("nan"))
    send = torch.zeros_like(peers[0])
    flags = torch.full((world * 2 * 4 * 32,), seq, dtype=torch.int32, device=device)
    ctrl = torch.zeros(32, dtype=torch.int32, device=device)
    ctrl[7] = 1000000
    counters = torch.zeros(5, dtype=torch.int32, device=device)
    counters[0] = seq - 1
    roce = sm121.RoceArgs(send.data_ptr(), peers.data_ptr(), flags.data_ptr(), ctrl.data_ptr(),
                          counters.data_ptr(), world, rank, local.nbytes, 1, 2, 3, 4, rows,
                          addend.data_ptr() if pre_add else None)
    states = normal(rows, h * 3).bfloat16()
    params = (normal(rows, h).bfloat16() if reads == 2 and not pre_add else None, normal(3), normal(3), 0.1)
    expected, actual = torch.empty_like(states), torch.empty_like(states)
    ref = [(normal(3), normal(h).bfloat16(), 1e-5, torch.empty_like(local)) for _ in range(reads)]
    ref[0][1][:32] = 0
    ref[0][1][32:64] = 2.0**-124  # UE8M0 byte 0 is 2**-127, even for a nonzero block.
    sm121.wide_write_read_rms_norm(stream, states, total.bfloat16(), *params, expected, ref)
    outputs = [(*r[:3], torch.empty_like(local) if i else None) for i, r in enumerate(ref)]
    quant = [(torch.empty_like(local, dtype=torch.uint8),
              torch.full((128 * h // 32,), 255, dtype=torch.uint8, device=device)) for _ in ref]
    sm121.wide_write_read_rms_norm(stream, states, local, *params, actual, outputs, quantized=quant, roce=roce)

    test.assertEqual(counters[[0, 3, 4]].tolist(), [seq] * 3)
    if device == "cuda":
        test.assertEqual(ctrl[:2].tolist(), [seq, local.nbytes])
    test.assertTrue(torch.equal(send[seq & 1].view(torch.int16), sent.view(torch.int16)))
    test.assertTrue(torch.equal(actual, expected))
    for (_, _, _, wanted), (_, _, _, out), (q, sf) in zip(ref, outputs, quant):
        if out is not None:
            test.assertTrue(torch.equal(out, wanted))
        x = wanted.float().reshape(rows, -1, 32)
        scale = torch.ceil(torch.log2(x.abs().amax(-1) / 448)).clamp(-127, 127)
        scales = sf.view(-1, 32, 4, 4).permute(2, 1, 0, 3).reshape(128, -1)
        test.assertTrue(torch.equal(scales[:rows], (scale + 127).byte()))
        test.assertEqual(scales[rows:].count_nonzero().item(), 0)
        fp8 = (x * torch.exp2(-scale).unsqueeze(-1)).to(torch.float8_e4m3fn)
        test.assertTrue(torch.equal(q, fp8.view(torch.uint8).view_as(q)))
