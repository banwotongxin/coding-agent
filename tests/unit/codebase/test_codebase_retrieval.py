from __future__ import annotations

import ast
import tempfile
import threading
import unittest
from pathlib import Path

from jitcode.codebase import CodebaseRetriever, PythonASTParser, SemanticChunker
from jitcode.runtime import Runtime


class _FakeEmbedder:
    model_name = "fake-embed-v1"

    class _Profile:
        calibrated_min_score = None

    profile = _Profile()

    @property
    def is_available(self) -> bool:
        return True

    def embed(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for t in texts:
            low = t.lower()
            v0 = 1.0 if ("运费" in low or "shipping" in low or "delivery" in low) else 0.05
            v1 = 1.0 if ("total" in low or "总价" in low) else 0.05
            v2 = 1.0 if ("unrelated" in low or "logger" in low) else 0.1
            vectors.append([v0, v1, v2, 0.1])
        return vectors


class CodebaseRetrievalTests(unittest.TestCase):
    def test_python_ast_includes_decorators_and_splits_class_skeleton(self) -> None:
        src = "\n".join([
            "from decimal import Decimal",
            "",
            "@dataclass",
            "class Order:",
            '    """订单模型"""',
            "    amount: int = 10",
            "",
            "    @property",
            "    def total_price(self) -> int:",
            "        return compute_shipping(self.amount)",
        ])
        blocks = PythonASTParser().parse("shop/order.py", src)
        by_kind = {(b.symbol, b.kind): b for b in blocks}

        skeleton = by_kind[("Order", "class_skeleton")]
        # 起始行必须包含第 3 行的 @dataclass 装饰器，且骨架不包含方法体内部 return 实现
        self.assertEqual(skeleton.span.start_line, 3)
        self.assertIn("def total_price", skeleton.text)
        self.assertNotIn("compute_shipping", skeleton.text)

        method = by_kind[("Order.total_price", "method")]
        # 方法起始行必须包含第 8 行的 @property 装饰器
        self.assertEqual(method.span.start_line, 8)
        self.assertEqual(method.span.end_line, 10)
        call_targets = {e.target_symbol for e in method.edges if e.edge_type == "calls"}
        self.assertIn("compute_shipping", call_targets)

    def test_chunker_splits_long_function_along_statements(self) -> None:
        body_lines = ["def big_calc(x):"]
        for i in range(60):
            body_lines.append(f"    step_{i} = x + {i} * 100")
        body_lines.append("    return step_59")
        code = "\n".join(body_lines)

        chunker = SemanticChunker(max_chunk_tokens=120, overlap_tokens=20)
        chunks = chunker.chunk_file("calc.py", code, "a" * 64)
        self.assertGreater(len(chunks), 1)
        self.assertEqual(chunks[0].span.start_line, 1)
        self.assertEqual(chunks[-1].span.end_line, len(body_lines))

    def test_faiss_disk_reuse_gc_calibration_gate_and_freshness(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp) / "repo"
            idx_dir = Path(tmp) / "idx"
            ws.mkdir()
            idx_dir.mkdir()

            (ws / "cart.py").write_text(
                "from shipping import shipping_fee\n\n"
                "def calculate_total(price: int) -> int:\n"
                "    return price\n",
                encoding="utf-8",
            )
            (ws / "shipping.py").write_text(
                "def shipping_fee(price: int) -> int:\n"
                "    return 0 if price >= 99 else 2\n",
                encoding="utf-8",
            )
            (ws / "test_cart.py").write_text(
                "from cart import calculate_total\n\n"
                "def test_total():\n"
                "    assert calculate_total(10) == 12\n",
                encoding="utf-8",
            )

            rt = Runtime(ws, lambda _: True, threading.Event(), readonly=True)
            db_path = idx_dir / "codebase.sqlite3"

            # 首次构建索引并落盘
            with CodebaseRetriever(
                rt,
                embedder=_FakeEmbedder(),  # type: ignore[arg-type]
                index_db_path=db_path,
                calibrated_min_score=0.70,
            ) as r1:
                hits1 = r1.retrieve("购物车总价漏算了运费，test_total 失败")
                symbols1 = [h.symbol for h in hits1]
                self.assertIn("calculate_total", symbols1)
                self.assertIn("shipping_fee", symbols1)

                # 制造一个模拟崩溃遗留的 .faiss.tmp 孤儿文件，验证第二次启动复用 .faiss 并通过 GC 清理孤儿
                orphan_tmp = r1.store.faiss_path(r1.generation).with_suffix(".faiss.tmp")  # type: ignore[union-attr]
                orphan_tmp.write_bytes(b"corrupt_partial")

            with CodebaseRetriever(
                rt,
                embedder=_FakeEmbedder(),  # type: ignore[arg-type]
                index_db_path=db_path,
                calibrated_min_score=0.70,
            ) as r2:
                r2.refresh()
                self.assertFalse(orphan_tmp.exists())
                # 若环境安装了 faiss，验证直接从磁盘加载复用
                try:
                    import faiss  # noqa: F401
                    self.assertTrue(r2.vector_index.loaded_from_disk)
                except ImportError:
                    pass

                # 未配置校准门槛时：纯语义无关词查询不得盲目召回代码
                with CodebaseRetriever(
                    rt,
                    embedder=_FakeEmbedder(),  # type: ignore[arg-type]
                    index_db_path=db_path,
                    calibrated_min_score=None,
                ) as r_uncal:
                    # "运费" 在源码中没有中文词面，未校准门槛时关闭纯语义独立通道
                    pure_sem_hits = r_uncal.retrieve("纯中文运费描述无任何代码符号")
                    self.assertEqual(pure_sem_hits, [])

                # 外部修改文件但尚未刷索引时，实时指纹校验必须拦截旧缓存代码
                orig_refresh = r2.refresh
                r2.refresh = lambda **kw: None  # type: ignore[method-assign]
                (ws / "shipping.py").write_text(
                    "def shipping_fee(price: int) -> int:\n    return 5\n",
                    encoding="utf-8",
                )
                stale_filtered = r2.retrieve("shipping_fee")
                self.assertTrue(all(h.rel_path != "shipping.py" for h in stale_filtered))
                r2.refresh = orig_refresh  # type: ignore[method-assign]
                refreshed_hits = r2.retrieve("shipping_fee")
                shipping_hit = next(h for h in refreshed_hits if h.rel_path == "shipping.py")
                self.assertIn("return 5", shipping_hit.text)

    def test_b_module_subpackages_obey_dag_dependency_rules(self) -> None:
        """架构红线校验：domain / llm / codebase / context 严禁反向导入 agent / runtime / learning / interfaces。"""
        jitcode_root = Path(__file__).resolve().parents[3] / "jitcode"
        forbidden_targets = {"agent", "runtime", "learning", "interfaces", "storage"}

        for pkg in ("domain", "llm", "codebase", "context"):
            for py_file in (jitcode_root / pkg).glob("*.py"):
                tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
                for node in ast.walk(tree):
                    if isinstance(node, ast.ImportFrom) and node.module:
                        parts = node.module.split(".")
                        if "jitcode" in parts:
                            idx = parts.index("jitcode")
                            if idx + 1 < len(parts):
                                self.assertNotIn(
                                    parts[idx + 1],
                                    forbidden_targets,
                                    f"{py_file} 违反分层架构反向导入了 {node.module}",
                                )
                        elif node.level >= 2 and parts[0] in forbidden_targets:
                            self.fail(f"{py_file} 违反分层架构相对导入了 {node.module}")
                    elif isinstance(node, ast.Attribute) and isinstance(node.attr, str):
                        if node.attr in {"_children", "_text", "_path"}:
                            self.fail(f"{py_file} 跨模块调用了私有方法 {node.attr}")


if __name__ == "__main__":
    unittest.main()
