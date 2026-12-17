"""Port-union templates for H-capped cores. No pocket or reference pose is required.

Build with the pinned v5 templates module. Read a built bank with BareBank.load().
All local atom indices use the representative molecule's RDKit order.
"""
from collections import Counter, defaultdict
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
import hashlib, json, time

from rdkit import Chem
import numpy as np
import torch
from .chemistry import strip, smi


def bare_fragment(molecule, core_id, pairs, ports=()):
    """Map a capped fragment to (key, bare molecule, kept indices, blocked indices).

    Pairs and occupied ports use fragment-local, zero-based heavy atom indices.
    Only externally declared, vocabulary-eligible substitutions are stripped.
    """
    from sigmadesign5.templates import normalize_capped
    bare, _, kept, blocked = strip(molecule, pairs, ports)
    bare = normalize_capped(bare) if len(kept) < molecule.GetNumAtoms() else Chem.Mol(molecule)
    Chem.SanitizeMol(bare)
    return f'{int(core_id)}/{smi(bare)}', bare, kept, blocked


def digest(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def rejection(core, mol, source, q, order, rot, rmsd, delta, multiple, merge):
    """Classify an order already rejected by the pinned M2 predicate."""
    inv = np.argsort(order)
    for port in core.ports:
        a = port.anchor
        nb = [n.GetIdx() for n in mol.GetAtomWithIdx(a).GetNeighbors()]
        if not nb:
            continue
        tip = np.asarray(port.dummy) - source[a]
        def geometry(v, xyz):
            cos = (xyz @ v) / (np.linalg.norm(xyz, axis=1) * np.linalg.norm(v))
            return np.degrees(np.arccos(np.clip(cos, -1., 1.))), np.linalg.norm(xyz-v, axis=1).min()
        before, d0 = geometry(tip, source[nb] - source[a])
        after, d1 = geometry(tip @ rot, q[inv[nb]] - q[inv[a]])
        shift = np.abs(before-after).max()
        reason = None
        if shift > 10. and after.min() < 80. <= before.min() and (multiple or d1 < 1.75 + merge):
            reason = 'acute_angle'
        elif shift > 10. and d1 < 1.75 <= d0:
            reason = 'new_1_3_below_1.75'
        elif multiple and shift > 25. and (delta > .16 or rmsd > .30):
            reason = 'rmsd_and_angle_shift'
        if reason:
            return dict(reason=reason, port=port.key, shift=float(shift), d0=float(d0), d1=float(d1))
    raise AssertionError('M2 rejection without an identified reason')


def tally(bank):
    return dict(bodies=len(bank), sites=sum(len(b['site']) for b in bank.values()),
                directions=sum(len(b['tip']) for b in bank.values()),
                patterns=sum(len(b['patterns']) for b in bank.values()),
                max_directions=max(len(b['tip']) for b in bank.values()),
                max_patterns=max(len(b['patterns']) for b in bank.values()))


def validate_body(body, mol):
    """Check graph, candidate membership and all first-neighbor to tip distances."""
    from sigmadesign5.templates import mol_to_chemical_graph
    q = body['q'].double().numpy()
    m = Chem.Mol(mol)
    Chem.SanitizeMol(m)
    assert len(q) == m.GetNumAtoms() and len(Chem.GetMolFrags(m)) == 1
    assert body['key'].partition('/')[2] == smi(m)
    assert np.linalg.norm(q.mean(0)) < .0001
    for k, v in body.items():
        if torch.is_tensor(v) and not torch.isfinite(v).all():
            raise FloatingPointError((body['key'], k))
    m.RemoveAllConformers()
    conf = Chem.Conformer(len(q))
    for j, x in enumerate(q):
        conf.SetAtomPosition(j, x)
    m.AddConformer(conf)
    graph = mol_to_chemical_graph(m)
    for field, source in [('x','atom_features'),('edge','edge_index'),('attr','bond_features')]:
        assert torch.equal(body[field], graph[source].reshape_as(body[field])), (body['key'], field)
    n = len(body['tip'])
    assert n == len(body['origins']) == len(body['desc']) == len(body['codes'])
    assert body['offsets'][0] == 0 and body['offsets'][-1] == n
    assert sorted(set(body['patterns'])) == body['patterns']
    assert set(j for state in body['patterns'] for j in state) == set(range(n))
    clashes = []
    for h, a in enumerate(body['site'].tolist()):
        lo, hi = body['offsets'][h:h+2]
        assert lo < hi and 0 <= a < len(q)
        nb = [v.GetIdx() for v in m.GetAtomWithIdx(a).GetNeighbors()]
        tip = body['tip'][lo:hi].double().numpy()
        assert np.all(np.linalg.norm(tip-q[a], axis=1) > 1e-6)
        if nb:
            d = np.linalg.norm(tip[:, None] - q[nb], axis=2).min(1)
            for j in np.where(d < 1.60)[0]:
                clashes.append(dict(key=body['key'], anchor=a, candidate=int(lo+j), distance=float(d[j])))
    return clashes


class BareBank:
    def __init__(self, bodies, refs):
        self.bodies, self.refs = bodies, refs
        assert set(bodies) == set(refs)

    def reference_mol(self, key):
        return Chem.Mol(bytes.fromhex(self.refs[key]))

    def body(self, key):
        return self.bodies[key]

    def orders(self, key, bare):
        from sigmadesign5.templates import atom_orders
        return atom_orders(bare, self.reference_mol(key))

    def layouts(self):
        from sigmadesign5.connection_input import Layouts
        return Layouts(self.bodies)

    @classmethod
    def load(cls, directory):
        root = Path(directory)
        doc = json.loads((root/'BANK_AUDIT.json').read_text())
        if not doc['chemistry_gate']:
            raise ValueError('Unsafe bank')
        for name, h in doc['files'].items():
            if digest(root/name) != h:
                raise ValueError(f'Bank digest mismatch for {name}')
        bodies = torch.load(root/'bodies_bare_union.pt', map_location='cpu', weights_only=True)
        return cls(bodies, json.loads((root/'BARE_REFS.json').read_text()))

    @classmethod
    def build(cls, original, clean, release, excluded):
        """Create a transient view of donor cores, then run the exact M2 builder.

        original is an alias-expanded v5 TemplateBank. release is indexed by
        physical row number. No changes are made to the v5 objects or caches.
        """
        from sigmadesign5 import templates as t
        view = object.__new__(t.TemplateBank)
        view.condition_ids = original.condition_ids.copy()
        view.groups = defaultdict(list)
        view.molecules = [None] * len(original.molecules)
        view.library = SimpleNamespace(cores=[None]*len(original.molecules), rows=original.library.rows)
        assert set(original.groups) == set(clean)
        counts = Counter()
        metadata = {}
        audit_rows, rejected = [], []
        source_key = {j:key for key, indices in original.groups.items() for j in indices}
        assert set(source_key) == set(range(len(view.molecules)))
        original_clashes = []
        for key, body in clean.items():
            original_clashes.extend(validate_body(body, original.reference_mol(key)))
        for idx in sorted(source_key):
            rec = original.library.rows[idx]
            raw = source_key[idx]
            if raw in excluded:
                counts['excluded_rows'] += 1
                continue
            source = original.library.cores[idx]
            ports = {p.anchor for p in source.ports}
            mods = [(v['anchor'],v['atom']) for v in rec['modifications']]
            if idx in release:
                r = release[idx]
                assert raw == r['body'] and int(r['core_id']) == rec['core_id']
                assert json.loads(r['modifications']) == json.loads(json.dumps(rec['modifications']))
                assert ports == set(json.loads(r['port_anchors']))
            else:
                assert raw == '1481/C[P@H2]=O' if idx == len(release) else raw.startswith('43/O=[P@')
                counts['alias'] += 1
            key, bare, keep, blocked = bare_fragment(original.molecules[idx], rec['core_id'], mods, ports)
            assert ports <= set(keep) and {keep[a] for a in blocked} == ports
            assert set(rec['bare_atom_indices']) <= set(keep)
            remap = {v:j for j,v in enumerate(keep)}
            cut = len(source.xyz) - len(keep)
            q = source.xyz[keep].clone()
            center = q.mean(0) if cut else torch.zeros(3, dtype=q.dtype)
            q = q - center
            newports = tuple(replace(p, anchor=remap[p.anchor], dummy=tuple(np.asarray(p.dummy)-center.numpy()))
                             for p in source.ports)
            for a, b in zip(source.ports, newports, strict=True):
                assert np.allclose(np.asarray(a.dummy)-source.xyz[a.anchor].numpy(),
                                   np.asarray(b.dummy)-q[b.anchor].numpy(), atol=1e-6, rtol=0)
            if not np.isfinite(q.numpy()).all() or not np.isfinite([p.dummy for p in newports]).all():
                raise FloatingPointError(idx)
            assert len(source.ports) == len(newports)
            view.molecules[idx] = bare
            view.library.cores[idx] = SimpleNamespace(ports=newports, xyz=q)
            view.groups[key].append(idx)
            counts.update(rows=1, anchors=len(ports), donor_ports=len(source.ports), removed=cut)
            metadata[idx] = dict(row=idx, original=raw, bare=key, removed=cut, kept=keep, ports=len(newports))
        assert counts['rows'] + counts['excluded_rows'] == len(release)+19 and counts['alias']==19
        result, refs, stats, clashes = {}, {}, [], []
        for k, key in enumerate(sorted(view.groups)):
            start = time.perf_counter()
            ids = view.groups[key]
            # Preserve native candidate representatives first when possible.
            ids.sort(key=lambda i:(source_key[i]!=key, i))
            main = ids[0]
            direct = key in clean
            # Some occupied rows retain a decoration that is removed from the
            # original reference row. In that case geometry and donors differ.
            rep = original.groups[key][0] if direct else main
            ref = Chem.Mol(original.reference_mol(key)) if direct else view.molecules[main]
            reference_xyz = clean[key]['q'] if direct else view.library.cores[main].xyz
            q = reference_xyz.double().numpy()
            if direct and main == rep:
                assert not metadata[main]['removed']
                assert torch.equal(reference_xyz, view.library.cores[main].xyz)
                view.molecules[main] = ref
            elif not direct:
                assert main == min(ids)
            geometry_only = rep != main
            empty_state = False
            passed = 0
            for idx in ids:
                core = view.library.cores[idx]
                mol = view.molecules[idx]
                source = core.xyz.double().numpy()
                orders = t.atom_orders(mol, ref)
                rotations = t.alignment(source[orders], np.broadcast_to(q,source[orders].shape))
                errors = np.sqrt(np.square(source[orders] @ rotations-q).sum(2).mean(1))
                if not np.isfinite(errors).all() or not np.isfinite(rotations).all():
                    raise FloatingPointError(idx)
                good = 0
                for j,(order,rot,rmsd) in enumerate(zip(orders,rotations,errors,strict=True)):
                    args=(core,mol,source,q,order,rot,rmsd,rmsd-errors.min(),len(orders)>1)
                    if t._compatible_order(*args):
                        good += 1
                    else:
                        rejected.append(dict(row=idx, key=key, order=j, rmsd=float(rmsd),
                                             **rejection(*args,t.MERGE_ANGSTROM)))
                counts.update(orders=len(orders), passed=good, fully_rejected=int(good==0))
                passed += good
                empty_state |= bool(good and not core.ports)
                audit_rows.append(dict(**metadata[idx], orders=len(orders), accepted=good, representative=int(idx==rep)))
            # v5 performs the original Kabsch, M2 gate, within-state clustering,
            # graph featurization and canonical exact-pattern deduplication.
            if geometry_only:
                # _build uses its first row as the coordinate reference. A
                # port-free geometry carrier contributes no donor candidates.
                idx = len(view.molecules)
                view.molecules.append(ref)
                view.library.cores.append(SimpleNamespace(ports=(), xyz=reference_xyz))
                view.groups[key] = [idx, *ids]
                counts['geometry_only'] += 1
            body = view._build(key)
            if geometry_only and not empty_state:
                body['patterns'].remove(())
            assert torch.equal(reference_xyz, body['q'])
            body['single_only'] = True
            assert len(body['patterns']) <= passed
            assert set(body) == set(clean[source_key[main]])
            clashes.extend(validate_body(body, ref))
            result[key] = body
            refs[key] = ref.ToBinary().hex()
            old = clean[source_key[rep]]
            stats.append(dict(key=key,source_row=rep,direct=int(direct),rows=len(ids),
                variants=len({source_key[j] for j in ids}),sites=len(body['site']),
                directions=len(body['tip']),old_directions=len(old['tip']),growth=len(body['tip'])-len(old['tip']),
                patterns=len(body['patterns']),old_patterns=len(old['patterns']),accepted=passed,
                redundant_states=passed-len(body['patterns']),build_s=time.perf_counter()-start))
            if k%250==0:
                print('built',k+1,len(view.groups),key,len(body['tip']),len(body['patterns']),flush=True)
        detail = dict(rows=audit_rows, rejected=rejected, stats=stats, counts=dict(counts),
                      old_clashes=original_clashes, clashes=clashes)
        return cls(result,refs),detail
