"""Fixed-precision decoder with reusable device buffers and optional CUDA graphs."""
import time

import numpy as np
import torch

from models import Decoder


class OptimizedDecoder(Decoder):
    def __init__(self, config):
        super().__init__(config)
        self.plans = {}

    def _plan(self, width, chunk, graph):
        key = width, chunk, graph
        if key in self.plans:
            return self.plans[key]
        ids = torch.full((1, width), -1, dtype=torch.int64, device='cuda:0')
        atoms = torch.zeros((1, width), dtype=torch.bool, device='cuda:0')
        ids[0, 0] = 0
        atoms[0, 0] = True
        codes = torch.zeros((chunk, width + 1), dtype=torch.int64, device='cuda:0')
        plan = {'ids': ids, 'atoms': atoms, 'codes': codes, 'graph': None}
        if graph:
            warm = torch.cuda.Stream()
            warm.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(warm), torch.inference_mode():
                for _ in range(3):
                    self.codec.model.decode(ids.expand(chunk, -1), codes, atoms.expand(chunk, -1))
            torch.cuda.current_stream().wait_stream(warm)
            captured = torch.cuda.CUDAGraph()
            with torch.inference_mode(), torch.cuda.graph(captured):
                output = self.codec.model.decode(ids.expand(chunk, -1), codes, atoms.expand(chunk, -1))
            plan.update({'graph': captured, 'output': output})
        self.plans[key] = plan
        return plan

    def prepare(self, tops, chunk, graph):
        # Populate positional cache before graph capture so later wider graphs
        # cannot replace storage used by an earlier captured graph.
        widths = sorted({(len(t.tokens) + 7) // 8 * 8 for t in tops})
        with torch.inference_mode():
            self.codec.model.positions(max(widths), torch.device('cuda:0'), torch.float32)
        for width in widths:
            self._plan(width, chunk, graph)
        torch.cuda.synchronize()

    def memory_preflight(self, tops, chunk, graph=False):
        from molgen3D.data_processing.coordtoken import CodeStream
        representatives = {}
        for top in tops:
            width = (len(top.tokens) + 7) // 8 * 8
            if width not in representatives or len(top.positions) > len(representatives[width].positions):
                representatives[width] = top
        for width, top in sorted(representatives.items()):
            stream = CodeStream(top.tokens, top.positions, (0,) * len(top.positions), 0)
            self.decode(top, [('ok', stream)] * chunk, chunk, graph=graph)
        return {'shapes': len(representatives), 'batch_size': chunk,
                'cuda_graph': graph,
                'synthetic_decodes': len(representatives) * chunk, 'new_qwen_attempts': 0,
                'note': 'Zero-code fixtures warm every decoder width; these are memory checks, not generated conformers.'}

    def decode(self, top, parsed, chunk, graph=False):
        began = time.perf_counter()
        statuses = [s for s, _ in parsed]
        coords = np.full((len(parsed), len(top.positions), 3), np.nan, np.float32)
        valid = [i for i, (s, _) in enumerate(parsed) if s == 'ok']
        if not valid:
            return statuses, coords, {'decode_seconds': time.perf_counter() - began, 'decoder_chunks': []}
        ids, atoms, _ = self._cached_topology(top)
        width = ids.shape[1]
        plan = self._plan(width, chunk, graph)
        batches = (len(valid) + chunk - 1) // chunk
        padded = batches * chunk
        host_codes = torch.full((padded, width + 1), -1, dtype=torch.int64, device='cpu', pin_memory=True)
        data = host_codes.numpy()
        data[:len(valid), list(top.positions)] = np.asarray([parsed[i][1].atom_codes for i in valid])
        data[:len(valid), width] = [parsed[i][1].molecular_code for i in valid]
        if padded > len(valid):
            data[len(valid):] = data[0]
        host_xyz = torch.empty((padded, width, 3), dtype=torch.float32, device='cpu', pin_memory=True)
        event = torch.cuda.Event()
        with torch.inference_mode():
            plan['ids'].copy_(ids)
            plan['atoms'].copy_(atoms)
            for begin in range(0, padded, chunk):
                plan['codes'].copy_(host_codes[begin:begin + chunk], non_blocking=True)
                if graph:
                    plan['graph'].replay()
                    xyz = plan['output']
                else:
                    xyz = self.codec.model.decode(plan['ids'].expand(chunk, -1), plan['codes'], plan['atoms'].expand(chunk, -1))
                host_xyz[begin:begin + chunk].copy_(xyz, non_blocking=True)
            event.record()
            # Codes and output allocations remain alive until this event. One
            # synchronization per ligand preserves scalar arithmetic at chunk=1.
            event.synchronize()
        selected = host_xyz[:len(valid)].numpy()[:, list(top.positions)]
        for offset, index in enumerate(valid):
            if np.isfinite(selected[offset]).all():
                coords[index] = selected[offset]
            else:
                statuses[index] = 'nonfinite'
        return statuses, coords, {'decode_seconds': time.perf_counter() - began,
            'decoder_chunks': [chunk] * batches, 'padded_attempts': padded - len(valid),
            'decode_path': 'cuda_graph' if graph else 'buffered_eager',
            'decoder_batch_size': chunk, 'one_wait_per_ligand': True}

    def batched(self, top, parsed):
        return self.decode(top, parsed, self.config['decoder_chunk'], self.config.get('decoder_graph', False))
