"""代码语法解析器：支持包含装饰器的 Python AST 解析、类骨架与方法体分离以及静态调用边提取。"""
from __future__ import annotations

import ast
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, Sequence

from ..domain.coordinates import LineSpan


@dataclass(frozen=True)
class SymbolEdge:
    """代码块产出的静态符号关系边。"""

    source_symbol: str
    edge_type: str  # "defines" | "calls" | "imports"
    target_symbol: str


@dataclass(frozen=True)
class SyntaxBlock:
    """语法解析产出的原始结构块，行号均为 1-based 闭区间 LineSpan。"""

    symbol: str
    kind: str  # "class_skeleton" | "function" | "method" | "module_block" | "line_block"
    span: LineSpan
    signature: str
    text: str
    statement_spans: tuple[LineSpan, ...] = ()
    edges: tuple[SymbolEdge, ...] = ()


class LanguageParser(Protocol):
    def parse(self, rel_path: str, content: str) -> list[SyntaxBlock]: ...


def _node_full_span(node: ast.AST, total_lines: int) -> LineSpan:
    start = getattr(node, "lineno", 1) or 1
    decorators = getattr(node, "decorator_list", None) or ()
    for dec in decorators:
        dec_line = getattr(dec, "lineno", None)
        if isinstance(dec_line, int) and dec_line >= 1:
            start = min(start, dec_line)
    end = getattr(node, "end_lineno", start) or start
    start = max(1, min(start, max(1, total_lines)))
    end = max(start, min(end, max(1, total_lines)))
    return LineSpan(start, end)


def _extract_calls_and_imports(node: ast.AST, owner_symbol: str) -> list[SymbolEdge]:
    edges: list[SymbolEdge] = [SymbolEdge(owner_symbol, "defines", owner_symbol)]
    short_name = owner_symbol.split(".")[-1]
    if short_name != owner_symbol:
        edges.append(SymbolEdge(owner_symbol, "defines", short_name))

    seen: set[tuple[str, str]] = {("defines", owner_symbol), ("defines", short_name)}

    for child in ast.walk(node):
        if child is not node and isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            # 不跨嵌套类/方法混入子作用域定义，但保留调用发现
            continue
        if isinstance(child, ast.Import):
            for alias in child.names:
                target = alias.name.split(".")[-1]
                if target and ("imports", target) not in seen:
                    seen.add(("imports", target))
                    edges.append(SymbolEdge(owner_symbol, "imports", target))
        elif isinstance(child, ast.ImportFrom):
            for alias in child.names:
                if alias.name != "*" and ("imports", alias.name) not in seen:
                    seen.add(("imports", alias.name))
                    edges.append(SymbolEdge(owner_symbol, "imports", alias.name))
        elif isinstance(child, ast.Call):
            func = child.func
            targets: list[str] = []
            if isinstance(func, ast.Name):
                targets.append(func.id)
            elif isinstance(func, ast.Attribute):
                targets.append(func.attr)
                if isinstance(func.value, ast.Name) and func.value.id not in {"self", "cls", "super"}:
                    targets.append(f"{func.value.id}.{func.attr}")
            for target in targets:
                if target and ("calls", target) not in seen:
                    seen.add(("calls", target))
                    edges.append(SymbolEdge(owner_symbol, "calls", target))
    return edges


def _format_func_signature(node: ast.FunctionDef | ast.AsyncFunctionDef, lines: Sequence[str]) -> str:
    header_line = lines[node.lineno - 1].strip() if 1 <= node.lineno <= len(lines) else f"def {node.name}(...):"
    return header_line


class FallbackLineParser:
    """非 Python 语言或语法损坏文件的按行分块回退解析器。"""

    def __init__(self, lines_per_block: int = 70):
        self.lines_per_block = max(10, lines_per_block)

    def parse(self, rel_path: str, content: str) -> list[SyntaxBlock]:
        lines = content.splitlines()
        if not lines:
            return []
        stem = Path(rel_path).stem or rel_path
        blocks: list[SyntaxBlock] = []
        for start_idx in range(0, len(lines), self.lines_per_block):
            end_idx = min(len(lines), start_idx + self.lines_per_block)
            span = LineSpan(start_idx + 1, end_idx)
            seg_text = span.slice_lines(lines)
            if not seg_text.strip():
                continue
            blocks.append(
                SyntaxBlock(
                    symbol=stem,
                    kind="line_block",
                    span=span,
                    signature=f"{rel_path}:{span.format_compact()}",
                    text=seg_text,
                    edges=(SymbolEdge(stem, "defines", stem),),
                )
            )
        return blocks


class PythonASTParser:
    """高精度 Python AST 解析器：保留装饰器、拆分类骨架与方法体，并收集语句边界供分块器使用。"""

    def __init__(self, fallback: FallbackLineParser | None = None):
        self._fallback = fallback or FallbackLineParser()

    def parse(self, rel_path: str, content: str) -> list[SyntaxBlock]:
        lines = content.splitlines()
        if not lines:
            return []
        try:
            tree = ast.parse(content)
        except (SyntaxError, ValueError):
            return self._fallback.parse(rel_path, content)

        total_lines = len(lines)
        blocks: list[SyntaxBlock] = []
        module_stem = Path(rel_path).stem or rel_path

        # 提取顶层导入与常量块（非类/函数部分）以保留模块级配置与跨文件符号导入图
        top_misc_lines: list[int] = []
        module_edges: list[SymbolEdge] = []
        module_import_targets: list[str] = []
        for stmt in tree.body:
            if isinstance(stmt, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            stmt_span = _node_full_span(stmt, total_lines)
            top_misc_lines.extend(range(stmt_span.start_line, stmt_span.end_line + 1))
            extracted = _extract_calls_and_imports(stmt, module_stem)
            module_edges.extend(extracted)
            for edge in extracted:
                if edge.edge_type == "imports" and edge.target_symbol not in module_import_targets:
                    module_import_targets.append(edge.target_symbol)

        if top_misc_lines:
            # 将连续或邻近的模块级语句聚合成块（避免把文件末尾语句横跨整个类区间）
            sorted_lines = sorted(set(top_misc_lines))
            group_start = sorted_lines[0]
            group_prev = sorted_lines[0]
            for ln in sorted_lines[1:]:
                if ln <= group_prev + 3:
                    group_prev = ln
                else:
                    self._append_module_block(blocks, module_stem, lines, LineSpan(group_start, group_prev), module_edges)
                    group_start = group_prev = ln
            self._append_module_block(blocks, module_stem, lines, LineSpan(group_start, group_prev), module_edges)

        class _Visitor(ast.NodeVisitor):
            def __init__(self) -> None:
                self.class_stack: list[str] = []

            def visit_ClassDef(self, node: ast.ClassDef) -> None:
                self.class_stack.append(node.name)
                qualified_class = ".".join(self.class_stack)
                class_span = _node_full_span(node, total_lines)

                # 生成类骨架概览：仅包含类头、类属性及方法签名，不重复携带方法体源码
                first_method_line: int | None = None
                method_sigs: list[str] = []
                class_edges: list[SymbolEdge] = [
                    SymbolEdge(qualified_class, "defines", qualified_class),
                    SymbolEdge(qualified_class, "defines", node.name),
                ]
                for base in node.bases:
                    if isinstance(base, ast.Name):
                        class_edges.append(SymbolEdge(qualified_class, "calls", base.id))
                    elif isinstance(base, ast.Attribute):
                        class_edges.append(SymbolEdge(qualified_class, "calls", base.attr))

                for item in node.body:
                    if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        m_span = _node_full_span(item, total_lines)
                        if first_method_line is None:
                            first_method_line = m_span.start_line
                        method_sigs.append("    " + _format_func_signature(item, lines))
                    elif isinstance(item, ast.ClassDef):
                        c_span = _node_full_span(item, total_lines)
                        if first_method_line is None:
                            first_method_line = c_span.start_line

                header_end = (
                    max(class_span.start_line, first_method_line - 1)
                    if first_method_line is not None
                    else class_span.end_line
                )
                skeleton_span = LineSpan(class_span.start_line, min(class_span.end_line, header_end))
                header_text = skeleton_span.slice_lines(lines)
                if method_sigs:
                    skeleton_text = header_text + "\n" + "\n".join(method_sigs)
                else:
                    skeleton_text = header_text

                blocks.append(
                    SyntaxBlock(
                        symbol=qualified_class,
                        kind="class_skeleton",
                        span=skeleton_span,
                        signature=lines[node.lineno - 1].strip(),
                        text=skeleton_text,
                        edges=tuple(class_edges),
                    )
                )
                for item in node.body:
                    self.visit(item)
                self.class_stack.pop()

            def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
                self._handle_function(node)

            def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
                self._handle_function(node)

            def _handle_function(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
                qualified = ".".join([*self.class_stack, node.name])
                fn_span = _node_full_span(node, total_lines)
                stmt_spans = tuple(_node_full_span(stmt, total_lines) for stmt in node.body)
                raw_edges = _extract_calls_and_imports(node, qualified)
                existing_imports = {e.target_symbol for e in raw_edges if e.edge_type == "imports"}
                for imp_sym in module_import_targets:
                    if imp_sym not in existing_imports:
                        raw_edges.append(SymbolEdge(qualified, "imports", imp_sym))
                edges = tuple(raw_edges)
                kind = "method" if self.class_stack else "function"
                blocks.append(
                    SyntaxBlock(
                        symbol=qualified,
                        kind=kind,
                        span=fn_span,
                        signature=_format_func_signature(node, lines),
                        text=fn_span.slice_lines(lines),
                        statement_spans=stmt_spans,
                        edges=edges,
                    )
                )
                # 支持函数内部嵌套类或关键辅助函数
                for item in node.body:
                    if isinstance(item, ast.ClassDef):
                        self.visit(item)

        _Visitor().visit(tree)
        return blocks or self._fallback.parse(rel_path, content)

    @staticmethod
    def _append_module_block(
        blocks: list[SyntaxBlock],
        module_stem: str,
        lines: Sequence[str],
        span: LineSpan,
        edges: Sequence[SymbolEdge],
    ) -> None:
        seg = span.slice_lines(lines)
        if seg.strip():
            blocks.append(
                SyntaxBlock(
                    symbol=module_stem,
                    kind="module_block",
                    span=span,
                    signature=f"module {module_stem}",
                    text=seg,
                    edges=tuple(edges) or (SymbolEdge(module_stem, "defines", module_stem),),
                )
            )


def select_parser_for_path(rel_path: str) -> LanguageParser:
    if rel_path.lower().endswith(".py"):
        return PythonASTParser()
    return FallbackLineParser()
