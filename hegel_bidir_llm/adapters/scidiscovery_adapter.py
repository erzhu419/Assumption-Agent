"""Anonymous equation proposals and transferable, evidence-based search guidance."""
from __future__ import annotations

import ast
import hashlib
import re

from ..core.types import CandidateArtifact, EvalFeedback, FailureClassNode, PrincipleCard, TaskSpec
from .scidiscovery_eval import MAX_AST_NODES, MAX_EXPRESSION_CHARS, analyze_expression, fit_and_evaluate


_HINTS = {
    "caret_power": "Write powers with **.",
    "disallowed_name": "Use only the listed variables, coefficients and functions.",
    "oob_var": "Check all variable and coefficient indices.",
    "unguarded_log_nonpos": "Give log a strictly positive argument.",
    "unguarded_sqrt_neg": "Keep the square root argument nonnegative.",
    "unguarded_div_zero_risk": "Keep the denominator away from zero.",
    "unguarded_rational_denom": "Guard the denominator with 1 + abs(...) or 1 + (...)**2.",
    "exp_high_degree_arg": "Scale or bound the polynomial inside exp.",
    "redundant_const_product": "Replace the product of two free scales with one.",
    "pure_poly_on_periodic": "Try a periodic basis for the remaining variation.",
    "pure_additive_missing_cross": "Allow a slope to depend on another input.",
    "pure_poly_saturation_miss": "Try a bounded response with a fitted scale.",
    "pure_linear_on_nonlinear": "Add a nonlinear term to capture the remaining variation.",
}

_RESIDUAL_RULES = {
    "underfit_periodic_residual": ("pure_poly_on_periodic", "has_periodic_signal"),
    "underfit_saturation_residual": ("pure_poly_saturation_miss", "has_saturation_signal"),
    "underfit_interaction_residual": ("pure_additive_missing_cross", "has_interaction_signal"),
    "underfit_linear_on_nonlinear": ("pure_linear_on_nonlinear", "nonlinear_residual"),
}


def _name_key(name: str) -> str:
    # A generated identifier can contain arbitrary text. Only echo known math terms
    # in the negative tree, whose signatures are included in future prompts.
    if name in {"pow", "ln", "log10", "log1p", "sign", "min", "max", "pi", "np", "math"}:
        return name
    return hashlib.sha256(name.encode()).hexdigest()[:16]


def _patterns(info: dict, stats: dict) -> list[tuple[str, str]]:
    """Match local AST hazards using only the current training domain."""
    found = []
    if info["has_caret"]:
        found.append(("caret_power", ""))
    found.extend(("disallowed_name", _name_key(name)) for name in info["disallowed_names"])
    if info["oob_vars"] or info["oob_params"]:
        found.append(("oob_var", ""))
    if not info["valid"]:
        return found
    if any(stats["x_has_nonpos"][i] for i in info["unguarded_log_vars"]):
        found.append(("unguarded_log_nonpos", ""))
    if any(stats["x_has_neg"][i] for i in info["unguarded_sqrt_vars"]):
        found.append(("unguarded_sqrt_neg", ""))
    if info["definite_zero_divisor"] or any(
        stats["x_min"][i] <= 0 <= stats["x_max"][i] for i in info["unguarded_div_vars"]
    ):
        found.append(("unguarded_div_zero_risk", ""))
    if info["exp_high_degree"]:
        found.append(("exp_high_degree_arg", ""))
    if info["redundant_const_product"]:
        found.append(("redundant_const_product", ""))
    return found


def _missing_basis(kind: str, info: dict) -> bool:
    if kind == "pure_additive_missing_cross":
        return not info["has_cross_term"]
    if kind == "pure_linear_on_nonlinear":
        return info["is_pure_poly"] and info["max_poly_degree"] <= 1
    return info["is_pure_poly"]


class SciDiscoveryAdapter:
    name = "scidiscovery"
    objective_label = "loss"
    one_shot_example = "c0 + c1 * x0 / (1.0 + abs(c2 * x1))"

    def __init__(self) -> None:
        self.details_by_job: dict[str, dict] = {}
        self.last_details: dict = {}

    def extract_code(self, raw_text: str) -> tuple[str | None, str | None]:
        text = raw_text.strip()
        error = "Return only one complete fenced code block containing the expression."
        if "```" in text:
            if text.count("```") != 2:
                return None, error
            block = re.search(
                r"^[ \t]*```(?:expr|python|text)?[ \t]*\r?\n(.*?)^[ \t]*```[ \t]*\r?$",
                text, re.IGNORECASE | re.MULTILINE | re.DOTALL,
            )
            if not block:
                return None, error
            # Keep invalid operators in complete proposals for the executable verifier.
            code = re.sub(r"^(?:y\s*=|return\b|expr\s*:)\s*", "", block[1].strip()).strip()
        else:
            line = re.fullmatch(r"(?:y[ \t]*=|expr[ \t]*:|return[ \t]+)[ \t]*(.+)", text)
            if not line:
                return None, error
            code = line[1].strip()
        if not code or "#" in code or len(code) > MAX_EXPRESSION_CHARS:
            return None, error
        try:
            body = ast.parse(code, mode="eval").body
        except (SyntaxError, ValueError, RecursionError, OverflowError, SyntaxWarning):
            return None, error
        # A word or even a sentence can parse as a Python expression. Require
        # a numerical operand, leaving the precise grammar to lint and evaluation.
        if not any((isinstance(node, ast.Name) and re.fullmatch(r"[xc]\d+", node.id))
                   or (isinstance(node, ast.Constant) and type(node.value) in (int, float))
                   for node in ast.walk(body)):
            return None, error
        return code, None

    def generic_lint(self, code: str, task: TaskSpec) -> list[str]:
        stats = task.metadata["train_stats"]
        info = analyze_expression(code, stats["n_vars"])
        errors = [f"{kind}: {_HINTS[kind]}" for kind, _ in _patterns(info, stats)
                  if kind not in {"unguarded_div_zero_risk", "exp_high_degree_arg"}]
        if info["ast_nodes"] > MAX_AST_NODES:
            errors.append(f"ast_too_large: Use at most {MAX_AST_NODES} AST nodes.")
        if not info["valid"] and not errors:
            errors.append("invalid_syntax_or_operator: Use a single expression from the allowed grammar.")
        return errors

    def extract_failure_rule(
        self, code: str | None, feedback: EvalFeedback, task: TaskSpec,
    ) -> FailureClassNode | None:
        if not code or feedback.edge_qualified or feedback.is_infra_error or feedback.prescreen_skipped:
            return None
        stats = task.metadata["train_stats"]
        info = analyze_expression(code, stats["n_vars"])
        failure = feedback.failure_class.removeprefix("lint/")
        if failure in _RESIDUAL_RULES:
            kind, _ = _RESIDUAL_RULES[failure]
            if not info["valid"] or not _missing_basis(kind, info):
                return None
            if kind == "pure_linear_on_nonlinear" and not stats["nonlinear_residual"]:
                return None
            value = ""
        elif info["valid"] and info["has_unguarded_denom"] and (
            failure == "extrapolation_blowup"
            or (failure == "domain_nan_or_inf" and feedback.normalized_signature == "unguarded_div_zero")
        ):
            kind, value = "unguarded_rational_denom", ""
        else:
            # Learn the observed defect only. Another risky subexpression may be harmless.
            causes = {
                "invalid_syntax_or_operator": ("caret_power", "disallowed_name"),
                "oob_variable_or_param": ("oob_var",),
                "parameter_degeneracy": ("redundant_const_product",),
                "extrapolation_blowup": ("exp_high_degree_arg",),
                "domain_nan_or_inf": ("unguarded_log_nonpos", "unguarded_sqrt_neg",
                                      "unguarded_div_zero_risk", "exp_high_degree_arg"),
            }
            culprits = {
                "unguarded_log_nonpositive": "unguarded_log_nonpos",
                "unguarded_sqrt_negative": "unguarded_sqrt_neg",
                "unguarded_div_zero": "unguarded_div_zero_risk",
                "unguarded_exp_overflow": "exp_high_degree_arg",
            }
            # Lint reports the pattern itself. Verify it against the parsed expression.
            allowed = causes.get(failure, (failure,))
            if failure == "domain_nan_or_inf" and feedback.normalized_signature:
                allowed = (culprits.get(feedback.normalized_signature),)
            match = next((p for p in _patterns(info, stats) if p[0] in allowed), None)
            if match is None:
                return None
            kind, value = match
        signature = f"{kind}:{value}" if value else kind
        return FailureClassNode(
            rule_id=f"{failure}/{signature}", failure_class=failure, signature=signature,
            pattern_kind=kind, pattern_value=value, fix_hint=_HINTS[kind],
        )

    def prescreen_with_t_minus(
        self, code: str, learned_nodes: list[FailureClassNode], task: TaskSpec,
    ) -> list[tuple[FailureClassNode, str]]:
        if not learned_nodes:
            return []
        stats = task.metadata["train_stats"]
        info = analyze_expression(code, stats["n_vars"])
        matches = set(_patterns(info, stats))
        if info["valid"]:
            if info["has_unguarded_denom"]:
                matches.add(("unguarded_rational_denom", ""))
            for kind, property_name in _RESIDUAL_RULES.values():
                if stats.get(property_name) and _missing_basis(kind, info):
                    matches.add((kind, ""))
        return [(node, node.fix_hint) for node in learned_nodes
                if (node.pattern_kind, node.pattern_value) in matches]

    def extract_gap_class(
        self, feedback: EvalFeedback | None, best_feedback: EvalFeedback | None,
        task: TaskSpec, stall_state: dict,
    ) -> str:
        current = feedback or best_feedback
        if stall_state.get("perf_stall_detected") or (current and current.edge_qualified):
            return "parsimony"
        if current is None:
            return "general"
        failure = current.failure_class.removeprefix("lint/")
        if failure in {"parameter_degeneracy", "redundant_const_product", "ast_too_large"}:
            return "parsimony"
        if failure in {"domain_nan_or_inf", "unguarded_log_nonpos", "unguarded_sqrt_neg"}:
            return "domain"
        if failure in {"extrapolation_blowup", "param_instability"}:
            return "extrapolation"
        if failure == "underfit_linear_on_nonlinear":
            stats = task.metadata["train_stats"]
            if stats["has_interaction_signal"]:
                return "interaction"
            return "saturation" if stats["has_saturation_signal"] else "general"
        if failure in _RESIDUAL_RULES:
            return failure.split("_")[1]
        if (current.lint_skipped or failure in {"invalid_syntax_or_operator", "oob_variable_or_param",
                                                "llm_parse_or_truncation"}):
            return "syntax"
        return "general"

    @staticmethod
    def get_principles() -> list[PrincipleCard]:
        return [
            PrincipleCard("S01", "Expression grammar", ("syntax",),
                          "Use ** for powers. Check variable indices and use only listed functions."),
            PrincipleCard("S02", "Finite domains", ("domain",),
                          "Guard roots and logs, e.g. log(abs(x0)+1e-6). Keep denominators positive."),
            PrincipleCard("S03", "Bounded extrapolation", ("extrapolation", "domain"),
                          "Rescale large inputs. Avoid exp of an unscaled quadratic or higher power."),
            PrincipleCard("S04", "Periodic response", ("periodic",),
                          "Fit frequency and phase. Consider damping or coupling the amplitude to another input."),
            PrincipleCard("S05", "Saturation", ("saturation",),
                          "Model a plateau with a bounded rational response or tanh with a fitted scale."),
            PrincipleCard("S06", "Interactions", ("interaction",),
                          "Let one input modulate another through a product such as x0*x1."),
            PrincipleCard("S07", "Identifiability", ("parsimony", "syntax"),
                          "Collapse c0*c1 to a single scale. Remove redundant parameters and terms."),
            PrincipleCard("S08", "Asymptotic scaling", ("extrapolation", "saturation"),
                          "Check signs and limiting behavior at both ends of the observed range."),
            PrincipleCard("S09", "Residual decomposition", ("general", "interaction", "periodic"),
                          "Start with an offset and trend. Add a nonlinear term for structured residuals."),
            PrincipleCard("S10", "Structural change", ("general", "parsimony"),
                          "If local edits stall, change the functional basis while retaining useful constraints."),
            PrincipleCard("S11", "Single expression", ("syntax",),
                          "Write multiplication explicitly. Call each function with one positional argument."),
            PrincipleCard("S12", "Fractional powers", ("syntax", "domain"),
                          "Parenthesize compound exponents. Keep bases nonnegative for fractional powers."),
            PrincipleCard("S13", "Pole avoidance", ("domain", "extrapolation"),
                          "A fixed positive offset plus a square keeps a denominator positive beyond the sample."),
            PrincipleCard("S14", "Parameter sensitivity", ("general", "extrapolation"),
                          "Avoid subtracting large, nearly equal terms. Small coefficient changes can break cancellation."),
            PrincipleCard("S15", "Shared frequency", ("periodic", "parsimony"),
                          "Use one frequency for sine and cosine terms that describe the same cycle."),
            PrincipleCard("S16", "Variable frequency", ("periodic", "interaction"),
                          "If peak spacing varies with another input, let that input modulate the frequency."),
            PrincipleCard("S17", "Transition location", ("saturation", "general"),
                          "If the steepest slope occurs away from zero, fit a shift in the transition point."),
            PrincipleCard("S18", "Conditional plateau", ("saturation", "interaction"),
                          "If the plateau height varies with another input, let that input set the amplitude."),
            PrincipleCard("S19", "Term removal", ("parsimony", "general"),
                          "Drop one weak term at a time. Retain it only if its gain offsets the complexity cost."),
            PrincipleCard("S20", "Symmetry", ("interaction", "parsimony"),
                          "If swapping two inputs preserves the response, share coefficients across their terms."),
        ]

    def format_incumbent_code(
        self, best_artifact: CandidateArtifact | None, best_feedback: EvalFeedback | None,
        stock_artifact: CandidateArtifact | None, stock_feedback: EvalFeedback | None,
        max_chars: int = 220,
    ) -> str:
        for artifact, label in ((best_artifact, "Best verified equation: "),
                                (stock_artifact, "Best candidate so far: ")):
            if artifact is None or not artifact.code:
                continue
            code = " ".join(artifact.code.split())
            if not code:
                continue
            line = label + code
            if len(line) <= max_chars:
                return line
            if max_chars <= len(label) + 3:
                return ""
            return line[:max_chars - 3].rstrip() + "..."
        return ""

    def build_task_header(self, task: TaskSpec) -> str:
        return "Discover a compact equation for y from these training observations.\n" + task.code

    def build_rules_block(self, task: TaskSpec) -> str:
        variables = ", ".join(f"x{i}" for i in range(task.metadata["train_stats"]["n_vars"]))
        return (
            "Output ONLY one fenced code block containing the expression, "
            "with zero prose or step-by-step explanation. "
            f"Use inputs {variables}, fitted coefficients c0..c9, "
            "decimal numbers, + - * / ** and sin cos tan exp log sqrt abs tanh sinh cosh arctan. "
            f"Limit {MAX_AST_NODES} AST nodes. The example illustrates syntax only. "
            "Coefficients are fitted on training rows. Minimize validation NRMSE times "
            "(1 + 0.03 per coefficient + 0.005 per AST node). "
            "History labels this penalized validation loss 'loss'. "
            "Aim for NRMSE <= 0.35, finite bounded extrapolation and stability under 1% coefficient changes."
        )

    def evaluate(self, code: str, task: TaskSpec, job_id: str) -> EvalFeedback:
        feedback, details = fit_and_evaluate(code, task.metadata["problem"])
        self.details_by_job[job_id] = self.last_details = details
        return feedback
