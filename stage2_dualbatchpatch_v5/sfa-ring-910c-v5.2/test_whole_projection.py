"""Execute real projection helpers on NumPy; preserve quantized-Q control flow.

These CPU operators are mathematical test doubles, not CANN/W8A8 validation.
"""
import ast
from pathlib import Path
from types import SimpleNamespace as NS, MethodType
import unittest
import numpy as np
from test_v4_regression import Tensor


class T(Tensor):
    def split(self, sizes, dim=-1):
        return tuple(T(a) for a in np.split(np.asarray(self), np.cumsum(sizes)[:-1], axis=dim))

    def unsqueeze(self, dim):
        return T(np.expand_dims(np.asarray(self), dim))

    def squeeze(self, dim=None):
        return T(np.squeeze(np.asarray(self), axis=dim))

    def view(self, *shape):
        return T(np.asarray(self).reshape(*shape))

    def dim(self):
        return self.ndim


def implementation(path, triton):
    names = {'indexer_select_pre_process', 'indexer_select_post_process',
             '_prepare_indexer_query_weights', '_run_prepared_indexer'}
    tree = ast.parse(path.read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'AscendSFAImpl')
    methods = [n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name in names]
    for method in methods:
        method.returns = None
        for arg in method.args.args:
            arg.annotation = None
    calls = []

    class Linear:
        def __init__(self, w, name):
            self.weight, self.name, self.weight_scale = w, name, 1.

        def __call__(self, x):
            calls.append((self.name, x.shape[0]))
            return T(x @ self.weight), None

    def rotary(x, *args, **kwargs):
        calls.append(('rope', x.shape[0]))
        return x

    def quant_matmul(x, weight, scale, pertoken_scale, **kwargs):
        calls.append(('quant_q', x.shape[0]))
        return T((x * pertoken_scale[:, None]) @ weight * scale)

    def compute(impl, q, qs, shape, weights, cache, md, qlens, klens, *flags):
        calls.append(('LI', q.shape[0]))
        return q.copy(), weights.copy()

    scope = dict(HAS_TRITON=triton, rope_forward_triton_siso=rotary,
        torch=NS(Tensor=T, split=lambda x, sizes, dim: x.split(sizes, dim),
                 cat=lambda xs, dim: T(np.concatenate(xs, axis=dim)), float8_e4m3fn=object()),
        torch_npu=NS(npu_rotary_mul=rotary, npu_quant_matmul=quant_matmul),
        record_attention_compute_start=lambda: None,
        DeviceOperator=NS(indexer_select_post_process=compute))
    exec(compile(ast.Module(body=methods, type_ignores=[]), str(path), 'exec'), scope)
    rng = np.random.default_rng(811)
    impl = NS(has_indexer=True, layer_name='test', head_dim=4, n_head=2,
        qk_rope_head_dim=2, is_rope_neox_style=False, enable_sparse_li_c8=False,
        use_torch_npu_lightning_indexer=False,
        wk_weights_proj=Linear(rng.normal(size=(6, 6)), 'wk'),
        wq_b=Linear(rng.normal(size=(5, 8)), 'wq'), k_norm=lambda x: T(x / 2))
    for method in methods:
        setattr(impl, method.name, MethodType(scope[method.name], impl))
    return impl, calls


class WholeProjectionTests(unittest.TestCase):
    def test_real_helpers_match_v51_with_one_fused_kw_projection(self):
        root = Path(__file__).resolve().parent
        for triton in (False, True):
            for quantized_q in (False, True):
                for batch, cut in [(8, 4), (7, 4)]:
                    with self.subTest(triton=triton, quantized_q=quantized_q, batch=batch):
                        old, _ = implementation(root / 'reference/sfa_v1.v5.1.py', triton)
                        new, calls = implementation(root / 'sfa_v1.py', triton)
                        rng = np.random.default_rng(888)
                        x, q = T(rng.normal(size=(batch, 6))), T(rng.normal(size=(batch, 5)))
                        if quantized_q:
                            q = (T(np.round(q * 10).astype(np.int8)), T(np.full((batch, 1), .1)))
                        cos, sin = T(np.ones((batch, 2))), T(np.zeros((batch, 2)))
                        lengths = T(np.arange(1, batch + 1))
                        k_old, _ = old.indexer_select_pre_process(x, cos, sin)
                        reference = old.indexer_select_post_process(x, q, (), NS(), cos, sin, lengths, lengths)
                        k, scale, kw = new.indexer_select_pre_process(x, cos, sin, return_kw=True)
                        query, qs, shape, weights = new._prepare_indexer_query_weights(x, q, cos, sin, kw=kw)
                        outputs = [new._run_prepared_indexer(query[a:b], qs, shape, weights[a:b], (), NS(),
                                   lengths[a:b], lengths[a:b]) for a, b in [(0, cut), (cut, batch)]]
                        np.testing.assert_allclose(k, k_old)
                        for i in [0, 1]:
                            np.testing.assert_allclose(np.concatenate([o[i] for o in outputs]), reference[i])
                        self.assertIsNone(scale)
                        self.assertEqual([n for name, n in calls if name == 'wk'], [batch])
                        self.assertEqual([n for name, n in calls if name == ('quant_q' if quantized_q else 'wq')], [batch])
                        self.assertEqual([n for name, n in calls if name == 'LI'], [cut, batch - cut])
                        self.assertTrue(all(n == batch for name, n in calls if name == 'rope'))


if __name__ == '__main__':
    unittest.main(verbosity=2)
