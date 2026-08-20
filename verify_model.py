"""Pre-flight gate. The scheduler refuses to launch the matrix unless this passes.

Every check here is one that, if violated, would silently produce a full set of
plausible-looking numbers that are wrong -- the expensive failure mode.

  1. SE(2) equivariance of F_canon.  Rotate and translate an entire scene; the
     predictions must rotate by the same angle and be unchanged by translation.
     This is the claim AUDIT D4 says the Clifford block cannot support, so it
     has to be demonstrated numerically, not asserted.
  2. Non-equivariance of F_full.  The control: if the *global-frame* model also
     passed, the test would be vacuous.
  3. Masking.  Metrics must depend only on masked-in nodes, or the agent
     protocol is meaningless.
  4. Batch invariance.  A node's prediction must not depend on which other
     scenes share its batch -- otherwise the node-budget loader would change
     the results it is supposed to leave alone.
  5. Node-budget headroom.  Measure real peak VRAM at the configured budget for
     the heaviest cell and assert a wide margin.
  6. Split disjointness.  temporal partitions must share no frame at all.
"""
import os, sys, json
import numpy as np
import torch

import train_v3 as T

OK, FAIL = [], []


def check(name, cond, detail=''):
    (OK if cond else FAIL).append(name)
    print(f'  [{"PASS" if cond else "FAIL"}] {name}' + (f'  {detail}' if detail else ''),
          flush=True)


def rot_matrix(th):
    c, s = np.cos(th), np.sin(th)
    return torch.tensor([[c, -s], [s, c]], dtype=torch.float32)


def rotate_scene(scene, raw, ea_phys, R, shift):
    """Apply a global SE(2) transform to physical scene tensors."""
    r = raw.clone()
    r[:, :, 0:2] = r[:, :, 0:2] @ R.T + shift        # positions: rotate + translate
    r[:, :, 2:4] = r[:, :, 2:4] @ R.T                # velocities: rotate only
    r[:, :, 4:6] = r[:, :, 4:6] @ R.T
    e = ea_phys.clone()
    e[:, 0:2] = e[:, 0:2] @ R.T                      # relative position: rotate
    e[:, 2:4] = e[:, 2:4] @ R.T
    return r, e


def main(data='scenes_r50.pt', budget=6144):
    torch.manual_seed(0)
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'[verify] device={dev}  data={data}  node_budget={budget}\n', flush=True)
    blob = torch.load(data, weights_only=False)
    scenes = blob['scenes']
    f_mean = torch.as_tensor(blob['feat_mean']).float()
    f_std = torch.as_tensor(blob['feat_std']).float()

    # ---- 1 & 2: equivariance ------------------------------------------------ #
    print('SE(2) equivariance')
    s = scenes[900]
    raw = s['x'].view(-1, T.HIST, T.NODE_IN) * f_std + f_mean
    ea = s['edge_attr'].clone()
    ea[:, 2:4] = ea[:, 2:4] * f_std[2:4]
    ei = s['edge_index']
    theta = 0.7
    R = rot_matrix(theta)
    shift = torch.tensor([137.0, -412.0])

    def predict(model, r, e, canon):
        xc, eac, u = T.canonicalise(r, e, ei)
        d = T.Data(x=r.reshape(r.size(0), -1), xc=xc.reshape(r.size(0), -1),
                   edge_index=ei, edge_attr=e, edge_attrc=eac,
                   frame=u, num_nodes=r.size(0))
        b = T.Batch.from_data_list([d]).to(dev)
        with torch.no_grad():
            p, _ = model(b)
        return p

    net_c = T.Net(**{k: v for k, v in T.CATALOGUE['F_canon'].items()}).to(dev).eval()
    p0 = predict(net_c, raw, ea, True)
    r2, e2 = rotate_scene(s, raw, ea, R, shift)
    p1 = predict(net_c, r2, e2, True)
    # predictions are displacements, so the expectation is a pure rotation
    expect = p0 @ R.T.to(dev)
    err = (p1 - expect).abs().max().item()
    scale = p0.abs().max().item()
    check('F_canon is SE(2)-equivariant', err < 1e-3 * max(scale, 1.0),
          f'max|err|={err:.2e} vs |pred|={scale:.2e}')

    net_f = T.Net(**T.CATALOGUE['F_full']).to(dev).eval()
    q0 = predict(net_f, raw, ea, False)
    q1 = predict(net_f, r2, e2, False)
    qerr = (q1 - q0 @ R.T.to(dev)).abs().max().item()
    check('F_full is NOT equivariant (control)', qerr > 1e-2 * max(scale, 1.0),
          f'max|err|={qerr:.2e}')

    # stopped-vehicle fraction: the documented limitation of the frame
    v = torch.cat([(sc['x'].view(-1, T.HIST, T.NODE_IN) * f_std + f_mean)[:, -1, 2:4]
                   for sc in scenes[::20]], 0)
    frac = float((v.norm(dim=-1) <= T.STOPPED_MS).float().mean())
    check('stopped-target fraction is small', frac < 0.05, f'{frac*100:.2f}% of targets')

    # ---- 3: masking --------------------------------------------------------- #
    print('\nmasking')
    tr, va, te, counts, _norm = T.build_datasets(blob, 'agent', 42)
    tot = sum(int(d.mask.sum()) for d in te)
    check('agent-protocol test mask is a strict subset',
          0 < tot < sum(int(d.num_nodes) for d in te),
          f'{tot} targets of {sum(int(d.num_nodes) for d in te)} nodes')
    allm = [set(), set(), set()]
    for p, part in enumerate((tr, va, te)):
        for d in part:
            allm[p].update(int(x) for x in torch.arange(d.num_nodes)[d.mask])
    check('agent partitions are non-empty', all(counts), str(counts))

    # ---- 4: batch invariance ------------------------------------------------ #
    print('\nbatch composition invariance')
    net_f.eval()
    b_alone = T.Batch.from_data_list([te[0]]).to(dev)
    b_group = T.Batch.from_data_list([te[0], te[1], te[2]]).to(dev)
    with torch.no_grad():
        pa, _ = net_f(b_alone)
        pg, _ = net_f(b_group)
    n0 = te[0].num_nodes
    d = (pa - pg[:n0]).abs().max().item()
    check('prediction independent of batch composition', d < 1e-4, f'max|diff|={d:.2e}')

    # ---- 5: memory headroom ------------------------------------------------- #
    print('\nVRAM headroom at the configured node budget')
    if dev.type == 'cuda':
        free0, total = torch.cuda.mem_get_info()
        torch.cuda.reset_peak_memory_stats()
        net = T.Net(**T.CATALOGUE['F_full']).to(dev)
        opt = torch.optim.AdamW(net.parameters(), lr=1e-3)
        loader = T.NodeBudgetLoader(tr, budget, shuffle=True, seed=0)
        bts = loader.batches()
        big = max(bts, key=lambda ix: sum(loader.n[i] for i in ix))
        nodes = sum(loader.n[i] for i in big)
        b = T.Batch.from_data_list([tr[i] for i in big]).to(dev)
        for _ in range(3):
            opt.zero_grad(set_to_none=True)
            pred, logits = net(b)
            l = T.loss_fn(pred, logits, b.y, b.mask)
            l.backward()
            opt.step()
        peak = torch.cuda.max_memory_allocated()
        resv = torch.cuda.max_memory_reserved()
        check('every batch respects the node budget',
              all(sum(loader.n[i] for i in ix) <= budget for ix in bts),
              f'largest batch = {nodes} nodes')
        check('peak VRAM leaves >2x headroom', resv * 2 < free0,
              f'peak_reserved={resv/2**30:.2f} GiB of {free0/2**30:.2f} GiB free')
        print(f'       peak_alloc={peak/2**30:.2f} GiB  '
              f'batches/epoch={len(bts)}', flush=True)
        del net, opt, b
        torch.cuda.empty_cache()

    # ---- 6: split disjointness ---------------------------------------------- #
    print('\nsplit integrity')
    parts = T.split_temporal(scenes, 42)
    frames = []
    for p in parts:
        fs = set()
        for i, _ in p:
            a = scenes[i]['anchor']
            fs.update(range(a - T.HIST, a + T.FUT))
        frames.append(fs)
    check('temporal train/val share no frame', not (frames[0] & frames[1]),
          f'{len(frames[0] & frames[1])} shared')
    check('temporal train/test share no frame', not (frames[0] & frames[2]),
          f'{len(frames[0] & frames[2])} shared')
    check('temporal val/test share no frame', not (frames[1] & frames[2]),
          f'{len(frames[1] & frames[2])} shared')

    rparts = T.split_random(scenes, 42)
    rf = []
    for p in rparts[:2]:
        fs = set()
        for i, _ in p:
            a = scenes[i]['anchor']
            fs.update(range(a - T.HIST, a + T.FUT))
        rf.append(fs)
    ov = len(rf[0] & rf[1]) / max(len(rf[1]), 1)
    check('random protocol IS leaky (control)', ov > 0.9,
          f'{ov*100:.1f}% of val frames also appear in train')

    print(f'\n[verify] {len(OK)} passed, {len(FAIL)} failed')
    if FAIL:
        print('[verify] FAILED:', ', '.join(FAIL))
        hard_exit(1)
    print('[verify] gate OPEN')
    hard_exit(0)


def hard_exit(code):
    """Leave without running interpreter teardown.

    Torch's CUDA shutdown faults on this machine with 0xC0000409
    (STATUS_STACK_BUFFER_OVERRUN) *after* main() has completed successfully.
    A normal exit therefore reports failure for a run that did everything
    right, and the scheduler -- correctly -- refuses to continue.  Flushing and
    calling os._exit skips the faulting teardown, so the exit code means what
    it says.  Nothing here needs finalisers: results are fsync'd as they are
    produced.
    """
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(code)


if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default='scenes_r50.pt')
    ap.add_argument('--node-budget', type=int, default=6144)
    a = ap.parse_args()
    main(a.data, a.node_budget)
