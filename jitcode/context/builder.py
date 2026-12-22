"""上下文预算装配主流程（ContextBuilder）。

实现两阶段精确状态计算、候选试装与单调降级、必要失败证据无损兜底以及三道出口不变量断言。
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Iterable, Sequence

from ..domain.errors import ContextPairingError, StaleWorkspaceError
from ..domain.ports import (
    CandidateBlock,
    ContextDecisionTrace,
    ContextState,
    ContextStrategyPort,
    StrategyDecision,
    WorkspaceReaderPort,
)
from ..llm.config import ModelProfile
from ..llm.tokenizer import TokenCounter, create_token_counter
from .budget import ContextBudget, DualLimits, classify_budget_error, compute_dual_limits
from .models import ContextBuildRequest, ContextBuildResult, Evidence, TaskBudgetSnapshot, ToolRound
from .renderer import render_messages, summarize_omitted_history
from .strategies import FixedStrategy, resolve_strategy
from .tracker import filter_fresh_evidence, merge_and_build_candidates


def _extract_legacy_prompt_parts(system: str, prompt: str) -> tuple[str, str, str, str, str]:
    """兼容旧版调用方将 hints 拼入 system、将 previous 拼入 prompt 的调用方式，自动拆离回数据区。"""
    rules_part = system
    mode_part = ""
    hints_part = ""
    if "\n历史经验：" in system:
        before, hints_part = system.split("\n历史经验：", 1)
        rules_part = before
        hints_part = hints_part.strip()

    prev_part = ""
    task_part = prompt
    if prompt.startswith("旧对话（仅参考）：\n") and "\n当前任务：\n" in prompt:
        body = prompt[len("旧对话（仅参考）：\n") :]
        prev_part, task_part = body.split("\n当前任务：\n", 1)
    return rules_part.strip(), mode_part, task_part.strip(), prev_part.strip(), hints_part


@dataclass
class _SelectionPlan:
    """精确追踪每个候选块的入选状态、表示形态（full / compact）及顺序，杜绝用字符串子串猜测。"""

    candidates_by_id: dict[str, CandidateBlock]
    priority_order: list[str] = field(default_factory=list)
    representations: dict[str, str] = field(default_factory=dict)  # id -> "full" | "compact"
    omitted_ids: list[str] = field(default_factory=list)

    def accept(self, candidate_id: str, representation: str) -> None:
        if candidate_id not in self.representations:
            self.priority_order.append(candidate_id)
        self.representations[candidate_id] = representation
        if candidate_id in self.omitted_ids:
            self.omitted_ids.remove(candidate_id)

    def omit(self, candidate_id: str) -> None:
        self.representations.pop(candidate_id, None)
        if candidate_id in self.priority_order:
            self.priority_order.remove(candidate_id)
        if candidate_id not in self.omitted_ids:
            self.omitted_ids.append(candidate_id)

    def clone(self) -> "_SelectionPlan":
        return _SelectionPlan(
            candidates_by_id=self.candidates_by_id,
            priority_order=list(self.priority_order),
            representations=dict(self.representations),
            omitted_ids=list(self.omitted_ids),
        )

    def covers_evidence_verbatim(self, ev: Evidence) -> bool:
        """检查承载该必要证据的原工具轮次是否已入选，且证据核心文本仍完整可见。"""
        if not ev.call_id:
            return False
        probe = ev.text.splitlines()[0][:120].strip() if ev.text.strip() else ""
        for cid, rep in self.representations.items():
            cand = self.candidates_by_id[cid]
            if cand.kind == "tool_round" and ev.call_id in cand.call_ids:
                msgs = cand.full_content if rep == "full" else cand.compact_content
                if not probe:
                    return True
                joined = "\n".join(str(m.get("content", "")) for m in (msgs or ()) if m.get("role") == "tool")
                return probe in joined
        return False

    def omitted_round_count(self, total_rounds: int) -> int:
        selected_rounds = sum(
            1 for cid in self.representations if self.candidates_by_id[cid].kind == "tool_round"
        )
        return max(0, total_rounds - selected_rounds)

    def degrade_lowest_priority_optional(self) -> bool:
        """按优先级从低到高单步降级一个可选候选（full -> compact -> omitted），保证体积单调递减。"""
        for cid in reversed(list(self.priority_order)):
            cand = self.candidates_by_id[cid]
            rep = self.representations.get(cid)
            if rep == "full" and cand.supports_compact and cand.compact_content is not None:
                self.representations[cid] = "compact"
                return True
            self.omit(cid)
            return True
        return False

    def exact_selected_ids(self, uncovered_required: Sequence[Evidence]) -> list[str]:
        """汇总所有真正进入最终消息的调用 ID、检索块 ID、参考块 ID 与兜底证据 ID。"""
        ids: set[str] = set()
        for cid in self.priority_order:
            cand = self.candidates_by_id[cid]
            if cand.kind == "tool_round":
                ids.update(cand.call_ids)
            else:
                ids.add(cid)
        for ev in uncovered_required:
            ids.add(ev.id)
        return sorted(ids)


class ContextBuilder:
    """无副作用的确定性上下文预算装配器。"""

    def __init__(
        self,
        budget: ContextBudget | None = None,
        *,
        counter: TokenCounter | None = None,
    ):
        self.budget = budget or ContextBudget.from_env()
        self.counter = counter or create_token_counter(self.budget.tokenizer_name, self.budget.model_name)

    @classmethod
    def from_env(cls) -> "ContextBuilder":
        return cls(ContextBudget.from_env())

    @staticmethod
    def validate_rounds(rounds: Iterable[Sequence[dict[str, Any]]]) -> list[ToolRound]:
        """校验每轮以含 tool_calls 的 assistant 开始、tool 响应一一配对且按声明顺序重排、ID 跨轮唯一。"""
        validated: list[ToolRound] = []
        seen_ids: set[str] = set()

        for seq_idx, raw_group in enumerate(rounds):
            group = list(raw_group)
            if not group or not isinstance(group[0], dict) or group[0].get("role") != "assistant":
                raise ContextPairingError("每轮历史必须以 role=assistant 消息开始")
            assistant_msg = group[0]
            raw_calls = assistant_msg.get("tool_calls")
            if not isinstance(raw_calls, list) or not raw_calls:
                raise ContextPairingError("每轮历史起始 assistant 消息必须包含非空 tool_calls")

            declared_ids: list[str] = []
            declared_names: list[str] = []
            for call in raw_calls:
                if not isinstance(call, dict):
                    raise ContextPairingError("tool_call 条目必须是字典")
                cid = call.get("id")
                fn = call.get("function") if isinstance(call.get("function"), dict) else {}
                fname = fn.get("name", "") if isinstance(fn, dict) else ""
                if not isinstance(cid, str) or not cid.strip():
                    raise ContextPairingError("tool_call 缺少有效字符串 id")
                if cid in seen_ids or cid in declared_ids:
                    raise ContextPairingError(f"tool_call_id 重复：{cid}")
                declared_ids.append(cid)
                declared_names.append(str(fname))

            responses_by_id: dict[str, dict[str, Any]] = {}
            for resp in group[1:]:
                if not isinstance(resp, dict) or resp.get("role") != "tool":
                    raise ContextPairingError("工具轮次内除首条外必须全部为 role=tool 响应消息")
                rcid = resp.get("tool_call_id")
                if not isinstance(rcid, str) or rcid not in declared_ids:
                    raise ContextPairingError(f"存在未声明或孤立的 tool_call_id：{rcid}")
                if rcid in responses_by_id:
                    raise ContextPairingError(f"同一 tool_call_id 存在重复响应：{rcid}")
                responses_by_id[rcid] = resp

            if len(responses_by_id) != len(declared_ids):
                missing = [cid for cid in declared_ids if cid not in responses_by_id]
                raise ContextPairingError(f"工具轮次缺少对应的 tool 响应：{missing}")

            seen_ids.update(declared_ids)
            ordered_tools = tuple(responses_by_id[cid] for cid in declared_ids)
            has_fail = any(
                '"ok":false' in str(m.get("content", "")).replace(" ", "").lower()
                for m in ordered_tools
            )
            validated.append(
                ToolRound(
                    sequence=seq_idx,
                    assistant_message=assistant_msg,
                    ordered_tool_messages=ordered_tools,
                    call_ids=tuple(declared_ids),
                    tool_names=tuple(declared_names),
                    has_failure=has_fail,
                )
            )
        return validated

    def build_request(self, req: ContextBuildRequest) -> ContextBuildResult:
        """执行完整的 8 步上下文预算装配算法。"""
        # Step 1: 严格校验历史轮次配对
        tool_rounds = self.validate_rounds(req.rounds)
        tools = list(req.tools or ())

        # Step 2: 过滤过期版本证据并构建去重后的统一候选池
        active_evidence = filter_fresh_evidence(req.evidence, req.workspace_reader)
        candidates, dup_ratio = merge_and_build_candidates(
            rounds=tool_rounds,
            active_evidence=active_evidence,
            retrieved_chunks=req.retrieved_chunks,
            previous_summary=req.previous_summary,
            memory_hints=req.memory_hints,
            workspace_reader=req.workspace_reader,
        )

        # Step 3: 计算双账本上限与最小必要区开销（零可选内容时校验必要区是否可容纳）
        effective_budget = (
            ContextBudget.from_profile(req.model_profile, req.task_budget.total_limit_tokens)
            if req.model_profile is not None
            else ContextBudget(
                window=self.budget.window,
                max_output=self.budget.max_output,
                margin=self.budget.margin,
                task_limit=req.task_budget.total_limit_tokens,
                char_limit=self.budget.char_limit,
                tokenizer_name=self.budget.tokenizer_name,
                model_name=self.budget.model_name,
            )
        )
        limits = compute_dual_limits(effective_budget, req.task_budget, self.counter)
        required_evidence = [e for e in active_evidence if e.required]

        minimal_messages = render_messages(
            rules=req.rules,
            mode_instruction=req.mode_instruction,
            user_prompt=req.user_prompt,
            active_constraints=req.active_constraints,
            uncovered_required_evidence=required_evidence,
        )
        if not limits.fits(minimal_messages, tools):
            raise classify_budget_error(
                minimal_messages,
                tools,
                limits,
                detail="固定规则、用户任务或必要失败证据超出预算",
            )

        fixed_primary_cost = limits.measure_primary(minimal_messages, tools)
        fixed_token_cost = (
            fixed_primary_cost
            if not limits.is_compat_mode
            else limits.measure_tokens(minimal_messages, tools)
        )

        # Step 4: 基于真实剩余预算构造只读 ContextState，再调用策略接口
        if limits.is_compat_mode:
            token_cap = max(1, limits.task_token_limit)
            rem_tokens = max(0, limits.task_token_limit - fixed_token_cost)
            char_ratio = max(0.0, (limits.window_limit - fixed_primary_cost) / max(1, limits.window_limit))
            tok_ratio = max(0.0, rem_tokens / token_cap)
            opt_ratio = round(min(1.0, min(char_ratio, tok_ratio)), 4)
            state_limit_tokens = limits.task_token_limit
        else:
            rem_tokens = max(0, limits.effective_limit - fixed_primary_cost)
            opt_ratio = (
                round(min(1.0, max(0.0, rem_tokens / limits.effective_limit)), 4)
                if limits.effective_limit > 0
                else 0.0
            )
            state_limit_tokens = limits.effective_limit

        latest_req = next((e for e in reversed(required_evidence)), None)
        candidate_symbols = tuple(
            sorted({
                *(c.symbol.split(".")[-1] for c in candidates if c.symbol),
                *(e.rel_path.rsplit("/", 1)[-1].split(".")[0] for e in active_evidence if e.rel_path),
            } - {""})[:32]
        )
        ws_id = req.workspace_reader.workspace_id if req.workspace_reader is not None else "default"
        state = ContextState(
            workspace_id=ws_id,
            error_kind=latest_req.kind if latest_req is not None else "none",
            candidate_symbols=candidate_symbols,
            limit_tokens=state_limit_tokens,
            remaining_tokens=rem_tokens,
            optional_budget_ratio=opt_ratio,
            duplicate_source_ratio=dup_ratio,
        )

        strategy_impl, resolve_reason = resolve_strategy(req.strategy, is_compat_mode=limits.is_compat_mode)
        planned_name = (
            req.strategy.name
            if isinstance(req.strategy, ContextStrategyPort)
            else (str(req.strategy).strip().lower() if isinstance(req.strategy, str) and req.strategy.strip() else "fixed")
        )
        decision, fallback_reason = self._safe_decide(strategy_impl, state, candidates, resolve_reason)

        # Step 5 & 6: 按策略顺序贪心试装（支持必要证据自动去重提升与省略轮次摘要自适应）
        plan, messages = self._assemble_with_decision(
            req=req,
            tool_rounds=tool_rounds,
            candidates=candidates,
            required_evidence=required_evidence,
            decision=decision,
            limits=limits,
            tools=tools,
        )

        # 本地零网络开销判定：若实际选用策略不是 fixed，干跑一次 FixedStrategy 检查最终视图是否等价
        if decision.strategy_name == "fixed":
            equivalent_to_fixed = True
        else:
            fixed_decision = FixedStrategy().decide(state, candidates)
            fixed_plan, _ = self._assemble_with_decision(
                req=req,
                tool_rounds=tool_rounds,
                candidates=candidates,
                required_evidence=required_evidence,
                decision=fixed_decision,
                limits=limits,
                tools=tools,
            )
            equivalent_to_fixed = fixed_plan.representations == plan.representations

        # Step 8: 三道出口不变量断言
        self._assert_final_pairing(messages)
        self._assert_workspace_freshness(plan, req.workspace_reader)
        if not limits.fits(messages, tools):
            raise classify_budget_error(messages, tools, limits, detail="上下文最终装配超出预算")

        uncovered_req = [e for e in required_evidence if not plan.covers_evidence_verbatim(e)]
        selected_ids = plan.exact_selected_ids(uncovered_req)
        measured_primary = limits.measure_primary(messages, tools)
        measured_tokens = (
            measured_primary if not limits.is_compat_mode else limits.measure_tokens(messages, tools)
        )

        rounds_selected = sum(
            1 for cid in plan.representations if plan.candidates_by_id[cid].kind == "tool_round"
        )
        rounds_compressed = sum(
            1
            for cid, rep in plan.representations.items()
            if plan.candidates_by_id[cid].kind == "tool_round" and rep == "compact"
        )
        rounds_omitted = max(0, len(tool_rounds) - rounds_selected)
        retrieved_total = sum(1 for c in candidates if c.kind == "retrieved_code")
        retrieved_selected = sum(
            1 for cid in plan.representations if plan.candidates_by_id[cid].kind == "retrieved_code"
        )

        trace = ContextDecisionTrace(
            state=state,
            candidate_ids=tuple(c.id for c in candidates),
            planned_strategy=planned_name,
            applied_strategy=decision.strategy_name,
            selected_ids=tuple(selected_ids),
            representations=dict(plan.representations),
            omitted_ids=tuple(plan.omitted_ids),
            measured_cost=measured_primary,
            limit_cost=limits.effective_limit,
            counter_mode=limits.counter.mode,
            fallback_reason=fallback_reason,
            equivalent_to_fixed=equivalent_to_fixed,
        )

        report = {
            "mode": limits.mode_name,
            "counter_mode": limits.counter.mode,
            "limit": limits.effective_limit,
            "window_limit": limits.window_limit,
            "task_token_limit": limits.task_token_limit,
            "measured": measured_primary,
            "measured_tokens": measured_tokens,
            "estimated": not limits.counter.mode.startswith("tiktoken:"),
            "groups_total": len(tool_rounds),
            "groups_selected": rounds_selected,
            "groups_compressed": rounds_compressed,
            "groups_omitted": rounds_omitted,
            "retrieved_candidates": retrieved_total,
            "retrieved_selected": retrieved_selected,
            "policy": decision.strategy_name,
            "planned_policy": planned_name,
            "fallback_reason": fallback_reason,
            "equivalent_to_fixed": equivalent_to_fixed,
            "optional_budget_ratio": state.optional_budget_ratio,
            "duplicate_source_ratio": state.duplicate_source_ratio,
            "selected_ids": selected_ids,
        }
        return ContextBuildResult(
            messages=messages,
            report=report,
            selected_ids=selected_ids,
            decision_trace=trace,
        )

    def build(
        self,
        system: str,
        prompt: str,
        rounds: Sequence[Sequence[dict[str, Any]]],
        history: Sequence[dict[str, Any]] | None = None,
        *,
        tools: Sequence[dict[str, Any]] | None = None,
        retrieved: Sequence[Any] | None = None,
        evidence: Sequence[Evidence] | None = None,
        policy: ContextStrategyPort | str = "fixed",
        used_tokens: int = 0,
        input_left: int | None = None,
        previous_summary: str = "",
        memory_hints: str = "",
        mode_instruction: str = "",
        active_constraints: Sequence[str] = (),
        workspace_reader: WorkspaceReaderPort | None = None,
        model_profile: ModelProfile | None = None,
    ) -> ContextBuildResult:
        """向后兼容位置参数入口，自动将旧式拼接字符串拆回系统指令区与参考数据区。"""
        rules, legacy_mode, clean_prompt, legacy_prev, legacy_hints = _extract_legacy_prompt_parts(
            system, prompt
        )
        req = ContextBuildRequest(
            rules=rules,
            mode_instruction=mode_instruction or legacy_mode,
            user_prompt=clean_prompt,
            rounds=rounds,
            tools=tools or (),
            evidence=evidence or (),
            retrieved_chunks=retrieved or (),
            history=history or (),
            previous_summary=previous_summary or legacy_prev,
            memory_hints=memory_hints or legacy_hints,
            active_constraints=active_constraints,
            workspace_reader=workspace_reader,
            model_profile=model_profile,
            task_budget=TaskBudgetSnapshot(
                total_limit_tokens=self.budget.task_limit,
                used_tokens=used_tokens,
                input_tokens_left=input_left,
            ),
            strategy=policy,
        )
        return self.build_request(req)

    @staticmethod
    def _safe_decide(
        strategy: ContextStrategyPort,
        state: ContextState,
        candidates: Sequence[CandidateBlock],
        initial_reason: str,
    ) -> tuple[StrategyDecision, str]:
        try:
            decision = strategy.decide(state, candidates)
            reason = decision.fallback_reason or initial_reason
            return decision, reason
        except Exception as exc:
            fallback = FixedStrategy().decide(state, candidates)
            return fallback, f"strategy_exception:{type(exc).__name__}"

    def _assemble_with_decision(
        self,
        *,
        req: ContextBuildRequest,
        tool_rounds: Sequence[ToolRound],
        candidates: Sequence[CandidateBlock],
        required_evidence: Sequence[Evidence],
        decision: StrategyDecision,
        limits: DualLimits,
        tools: Sequence[dict[str, Any]],
    ) -> tuple[_SelectionPlan, list[dict[str, Any]]]:
        by_id = {c.id: c for c in candidates}
        ordered_ids: list[str] = [cid for cid in decision.ordered_candidate_ids if cid in by_id]
        for c in candidates:
            if c.id not in ordered_ids:
                ordered_ids.append(c.id)

        plan = _SelectionPlan(candidates_by_id=by_id)
        for cid in ordered_ids:
            cand = by_id[cid]
            rep_order = (
                ("compact", "full")
                if (cid in decision.prefer_compact_first_ids and cand.supports_compact)
                else ("full", "compact")
            )
            accepted = False
            for rep in rep_order:
                if rep == "compact" and (not cand.supports_compact or cand.compact_content is None):
                    continue
                trial = plan.clone()
                trial.accept(cid, rep)
                trial_msgs = self._render_plan(req, tool_rounds, required_evidence, trial)
                if limits.fits(trial_msgs, tools):
                    plan = trial
                    accepted = True
                    break
            if not accepted:
                plan.omit(cid)

        messages = self._render_plan(req, tool_rounds, required_evidence, plan)
        # Step 7: 单调降级收敛循环（防止省略轮次摘要展开后造成边界微超）
        while not limits.fits(messages, tools):
            if not plan.degrade_lowest_priority_optional():
                raise classify_budget_error(
                    messages,
                    tools,
                    limits,
                    detail="降级全部可选材料后仍超出预算",
                )
            messages = self._render_plan(req, tool_rounds, required_evidence, plan)

        return plan, messages

    @staticmethod
    def _render_plan(
        req: ContextBuildRequest,
        tool_rounds: Sequence[ToolRound],
        required_evidence: Sequence[Evidence],
        plan: _SelectionPlan,
    ) -> list[dict[str, Any]]:
        rounds_by_id = {f"round_{r.sequence}": r for r in tool_rounds}
        selected_round_ids = sorted(
            [cid for cid in plan.representations if plan.candidates_by_id[cid].kind == "tool_round"],
            key=lambda cid: rounds_by_id[cid].sequence,
        )
        round_messages: list[dict[str, Any]] = []
        for cid in selected_round_ids:
            cand = plan.candidates_by_id[cid]
            rep = plan.representations[cid]
            msgs = cand.full_content if rep == "full" else cand.compact_content
            round_messages.extend(msgs or ())

        retrieved_blocks: list[str] = []
        prev_block = ""
        hints_block = ""
        for cid in plan.priority_order:
            if cid not in plan.representations:
                continue
            cand = plan.candidates_by_id[cid]
            rep = plan.representations[cid]
            content = cand.full_content if rep == "full" else cand.compact_content
            if cand.kind == "retrieved_code" and isinstance(content, str):
                retrieved_blocks.append(content)
            elif cand.kind == "session_previous" and isinstance(content, str):
                prev_block = content
            elif cand.kind == "memory_hints" and isinstance(content, str):
                hints_block = content

        uncovered_req = [e for e in required_evidence if not plan.covers_evidence_verbatim(e)]
        omitted_count = plan.omitted_round_count(len(tool_rounds))
        omitted_summary = summarize_omitted_history(omitted_count, req.history)

        return render_messages(
            rules=req.rules,
            mode_instruction=req.mode_instruction,
            user_prompt=req.user_prompt,
            active_constraints=req.active_constraints,
            uncovered_required_evidence=uncovered_req,
            retrieved_code_blocks=retrieved_blocks,
            omitted_rounds_summary=omitted_summary,
            previous_dialog_block=prev_block,
            memory_hints_block=hints_block,
            selected_round_messages=round_messages,
        )

    @staticmethod
    def _assert_final_pairing(messages: Sequence[dict[str, Any]]) -> None:
        pending: list[str] = []
        seen_all: set[str] = set()
        for msg in messages:
            role = msg.get("role")
            if role == "assistant":
                if pending:
                    raise ContextPairingError(f"最终消息在下一轮开始前缺少 tool 响应：{pending}")
                for call in msg.get("tool_calls") or ():
                    if not isinstance(call, dict) or not call.get("id"):
                        raise ContextPairingError("最终消息包含无 id 的 tool_call")
                    cid = str(call["id"])
                    if cid in seen_all:
                        raise ContextPairingError(f"最终消息存在重复 tool_call_id：{cid}")
                    seen_all.add(cid)
                    pending.append(cid)
            elif role == "tool":
                rcid = msg.get("tool_call_id")
                if not pending or rcid != pending[0]:
                    if rcid not in pending:
                        raise ContextPairingError(f"最终消息存在孤立 tool 响应：{rcid}")
                    pending.remove(str(rcid))
                else:
                    pending.pop(0)
            else:
                if pending:
                    raise ContextPairingError(f"最终消息存在未闭合的 tool_calls：{pending}")
        if pending:
            raise ContextPairingError(f"最终消息尾部缺少 tool 响应：{pending}")

    @staticmethod
    def _assert_workspace_freshness(
        plan: _SelectionPlan,
        workspace_reader: WorkspaceReaderPort | None,
    ) -> None:
        if workspace_reader is None:
            return
        for cid in plan.representations:
            cand = plan.candidates_by_id[cid]
            if cand.kind == "retrieved_code" and cand.rel_path and len(cand.file_sha256) == 64:
                snap = workspace_reader.read_authorized_file(cand.rel_path)
                if snap is None or snap.sha256 != cand.file_sha256:
                    raise StaleWorkspaceError(
                        f"已选代码文件在发送前已变更或被撤销授权：{cand.rel_path}"
                    )


def build_context(*args: Any, **kwargs: Any) -> ContextBuildResult:
    """函数式快捷入口。"""
    if len(args) == 1 and isinstance(args[0], ContextBuildRequest) and not kwargs:
        return ContextBuilder.from_env().build_request(args[0])
    return ContextBuilder.from_env().build(*args, **kwargs)
