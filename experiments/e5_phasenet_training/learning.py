import time
import sys
from common import (ROOT, PACK, PHASE, CACHE, SEEDS, STATIC, NTRAIN, THREADS, JOB, frozen,
                    np, pd, torch, load, save, verify, spec, sha, digest, checkpoint, state_hash, trainpath)


def draw(arm, seed, epoch, bins):
    generator = np.random.Generator(np.random.PCG64([seed,epoch,ord(arm)]))
    if arm == 'A':
        levels = generator.permutation(np.repeat(np.arange(12),bins))
        positions = 300 + levels*200 + generator.integers(0,200,NTRAIN)
        np.testing.assert_array_equal(np.bincount((positions-300)//200), bins)
    else:
        positions = generator.integers(7,2994,NTRAIN)
    return positions


def exposure(positions, previous, unique, parent, lengths):
    starts = parent - positions
    assert starts.min() >= 0 and (lengths - starts - 3001).min() >= 0
    assert positions.min() >= 7 and positions.max() <= 2993
    inside = (positions>=300) & (positions<2700)
    counts = np.bincount((positions[inside]-300)//200,minlength=12)
    repeated = np.any(previous == positions[None,:],axis=0)
    distinct = unique + int((~repeated).sum())
    return dict(n_train_windows=NTRAIN, n_interior_windows=int(inside.sum()), interior_fraction=float(inside.mean()),
                leading_fraction=float((positions<300).mean()), trailing_fraction=float((positions>=2700).mean()),
                mean_p_s=float(positions.mean()/100), std_p_s=float(positions.std()/100), median_p_s=float(np.median(positions)/100),
                unique_crops_cumulative=distinct, unique_crops_cumulative_fraction=distinct/((len(previous)+1)*NTRAIN),
                min_left_margin=int(starts.min()), min_right_margin=int((lengths-starts-3001).min()),
                window_start_sha256=digest(starts.astype('<i8')), **{'12_bin_min_count':int(counts.min()),'12_bin_max_count':int(counts.max())},
                **{f'p_bin_{index:02d}':int(count) for index,count in enumerate(counts)})


@torch.inference_mode()
def validation(model, waves, rows):
    model.eval()
    assert len(rows) == len(waves) == 8306 and rows.role.eq('dev_select').all()
    picks = []
    for low in range(0,len(waves),64):
        batch = model.annotate_batch_pre(waves[low:low+64].clone(),{})
        scores = model(batch)[:,1,7:2994]
        assert torch.isfinite(scores).all()
        picks.append((7 + scores.argmax(1)).numpy())
    return frozen.event_mae(rows,np.concatenate(picks))


def loaders(proof):
    data = load(CACHE)['artifacts']['A']
    frame = pd.read_parquet(verify(data['rows']))
    restricted = frame[frame.role=='dev_select'].copy()
    expanded = pd.read_parquet(verify(proof['files']['expanded.parquet']))
    np.testing.assert_array_equal(restricted.record_id,expanded.record_id)
    raw = np.load(data['waves']['path'], mmap_mode='r')
    waves = torch.from_numpy(raw[restricted.cache_row.to_numpy()])
    other = torch.from_numpy(np.load(verify(proof['files']['expanded.npy'])))
    return frame, ((waves,restricted),(other,expanded))


def train(arm, seed, proof, frame, dev, out, reference):
    assert THREADS == 32
    union = np.load(verify(proof['files']['union.npy']))
    assert union.shape == (NTRAIN,3,5987) and union.dtype == np.float32
    torch.manual_seed(seed)
    rng = np.random.Generator(np.random.PCG64(seed))
    model = frozen.new_model().to('cpu')
    initial = state_hash(model.state_dict())
    assert initial == load(ROOT/'qualification.json')['initial'][str(seed)]
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001, betas=(0.9,0.999), eps=1e-8,
                                 weight_decay=0, foreach=False, fused=False)
    indices = np.flatnonzero(frame.role.eq('train').to_numpy())
    rows = frame.iloc[indices]
    assert len(rows) == NTRAIN and rows.record_id.is_unique and (~rows.s_known).sum() == 39157
    weights = frozen.event_weights(rows.event_id)
    parent = (rows.p_sample + rows.window_start).to_numpy(np.int64)
    s_delta = (rows.s_sample - rows.p_sample).to_numpy(float)
    annotated = rows.s_known.to_numpy(bool)
    lookup = np.full(len(frame), -1)
    lookup[indices] = np.arange(len(indices))
    previous = np.empty((40,NTRAIN),'<i2')
    context = dict(protocol=frozen.PROTOCOL, cache_sha256=sha(CACHE), source_sha256=sha(__file__),
                   parent_proof_sha256=sha(PACK/'proof.json'), initial_sha256=initial, regime='Dynamic',job=JOB)
    best, unique, history = float('inf'), 0, []
    for epoch in range(1,41):
        started = time.perf_counter()
        order = rng.permutation(indices)
        order_hash = digest(order.astype('<i8'))
        assert order_hash == reference[epoch-1]['train_order_sha256'] and len(np.unique(order)) == NTRAIN
        positions = draw(arm,seed,epoch,proof['bins'])
        stats = exposure(positions,previous[:epoch-1],unique,parent,rows.record_npts.to_numpy(np.int64))
        unique = stats['unique_crops_cumulative']
        previous[epoch-1] = positions
        np.save(out/f'positions-{epoch:03d}.npy',previous[epoch-1],allow_pickle=False)
        starts = 2993 - positions
        s_sample = positions + s_delta
        model.train()
        total, steps = 0.0, 0
        for low in range(0,NTRAIN,64):
            slots = lookup[order[low:low+64]]
            raw = np.stack([union[slot,:,starts[slot]:starts[slot]+3001] for slot in slots])
            assert raw.shape == (len(slots),3,3001) and (slots>=0).all()
            batch = model.annotate_batch_pre(torch.from_numpy(raw),{})
            target = frozen.targets(positions[slots],s_sample[slots],'cpu')
            known = torch.as_tensor(annotated[slots],device='cpu',dtype=torch.bool)
            weight = torch.as_tensor(weights[slots],device='cpu')
            optimizer.zero_grad(set_to_none=True)
            loss = frozen.phase_loss(model(batch,logits=True),target,known,weight)
            assert torch.isfinite(loss).item()
            loss.backward()
            optimizer.step()
            total += float(loss.detach()) * len(slots)
            steps += 1
        score, expanded = [validation(model,*panel) for panel in dev]
        assert np.isfinite([score,expanded]).all() and steps == 1499
        if score < best:
            best, best_epoch = score, epoch
        record = dict(arm=arm,seed=seed,epoch=epoch,**stats,train_loss=total/NTRAIN, val_restricted_A_MAE_s=score,
                      val_expanded_B_MAE_s=expanded,optimizer_steps=steps,train_order_sha256=order_hash,
                      best_epoch=best_epoch,seconds=time.perf_counter()-started)
        history.append(record)
        payload = dict(context=context,arm=arm,seed=seed,epoch=epoch,model=model.state_dict(),optimizer=optimizer.state_dict(),
                       best=best,best_epoch=best_epoch,history=history,numpy_rng=rng.bit_generator.state,torch_rng=torch.get_rng_state(),cuda_rng=[])
        frozen.save_checkpoint(out/f'epoch-{epoch:03d}.pt',payload)
        save(out/'history.json',history)
        print(epoch,score,expanded,record['train_loss'],record['seconds'],flush=True)
    restored = checkpoint(out,40)
    torch.testing.assert_close(restored['model'],model.state_dict(),atol=0,rtol=0)
    torch.testing.assert_close(restored['optimizer'],optimizer.state_dict(),atol=0,rtol=0)
    assert torch.equal(restored['torch_rng'],torch.get_rng_state()) and restored['numpy_rng']==rng.bit_generator.state
    return history


def static(arm, seed, dev, out, reference):
    model = frozen.new_model()
    history = []
    for epoch, item in enumerate(reference,1):
        state = checkpoint(trainpath('Static',arm,seed),epoch)
        assert state['arm']==arm and state['seed']==seed and state['history'][-1]==item
        model.load_state_dict(state['model'],strict=True)
        restricted, expanded = [validation(model,*panel) for panel in dev]
        assert restricted == item['select_event_equal_mae_s'], (epoch,restricted,item)
        history.append(dict(arm=arm,seed=seed,epoch=epoch,train_loss=item['loss'],val_restricted_A_MAE_s=restricted,val_expanded_B_MAE_s=expanded))
        save(out/'history.json',history)
        print(epoch,restricted,expanded,flush=True)
    return history


def main(regime,arm,seed):
    assert arm in ('A','B') and seed in SEEDS and regime in ('Static','Dynamic')
    frozen.configure('cpu',THREADS)
    proof = load(PACK/'proof.json')
    checks = load(ROOT/'qualification.json')['checks']
    assert proof['all_positions_feasible'] and len(checks)==6
    assert all(item['initialization_rng_matches_epoch1'] and item['exact_NPS_replay_windows']==64 for item in checks)
    frame, dev = loaders(proof)
    reference = load(trainpath('Static',arm,seed)/'history.json')
    out = trainpath('Dynamic',arm,seed) if regime=='Dynamic' else ROOT/'static'/arm/f'seed{seed}'
    out.mkdir(parents=True,exist_ok=False)
    if regime=='Dynamic':
        history = train(arm,seed,proof,frame,dev,out,reference)
    else:
        history = static(arm,seed,dev,out,reference)
    assert len(history) == 40
    choices = {}
    for rule in ('restricted_A','expanded_B'):
        field = 'val_'+rule+'_MAE_s'
        selected = min(history,key=lambda row:(row[field],row['epoch']))
        epoch = selected['epoch']
        path = trainpath(regime,arm,seed)/f'epoch-{epoch:03d}.pt'
        choices[rule] = dict(epoch=epoch,val=selected[field],checkpoint=spec(path))
        if regime=='Static' and rule=='restricted_A':
            expected = next(row for row in STATIC['selections'] if row['arm']==arm and row['seed']==seed)
            assert epoch==expected['best_epoch'] and spec(path)==expected['checkpoint']
    save(out/'selection.json',dict(regime=regime,arm=arm,seed=seed,job=JOB,choices=choices,history=spec(out/'history.json')))


if __name__=='__main__':
    main(sys.argv[1],sys.argv[2],int(sys.argv[3]))
