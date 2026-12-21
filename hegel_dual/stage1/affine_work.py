"""Dispatch nested checks in the frozen Arena A verifier on the caller's ledger."""

from types import FunctionType

from ..stage0 import arena_a_v2_models as frozen

verify_arena_a_v2_transition = frozen.verify_arena_a_v2_transition
reconstruct_linear_system = frozen.reconstruct_linear_system


def _with_metered_dependencies(checker):
    """Keep the original checker body and bind only its three priced dependencies.

    The historical API has no prepayment hook. Each call gets private globals
    so nested searches and replays use the current arm, including on failures.
    No shared verifier state or historical module globals are modified.
    """
    def run(*args, ledger, **kwargs):
        def search(*args, **kwargs):
            ledger.charge("minimization", detail="design Farkas search")
            return find_farkas_certificate(*args, ledger=ledger, **kwargs)

        def verify(*args, **kwargs):
            ledger.charge("verification", detail="check nested Farkas certificate")
            return verify_farkas_certificate(*args, ledger=ledger, **kwargs)

        def compile_system(*args, **kwargs):
            ledger.charge("compilation", detail="reconstruct Farkas linear system")
            return reconstruct_linear_system(*args, **kwargs)

        scope = dict(checker.__globals__, find_farkas_certificate=search,
                     verify_farkas_certificate=verify, reconstruct_linear_system=compile_system)
        bound = FunctionType(checker.__code__, scope, checker.__name__,
                             checker.__defaults__, checker.__closure__)
        bound.__kwdefaults__ = checker.__kwdefaults__
        return bound(*args, **kwargs)

    return run


verify_design_separation = _with_metered_dependencies(frozen.verify_design_separation)
find_farkas_certificate = _with_metered_dependencies(frozen.find_farkas_certificate)
verify_farkas_certificate = _with_metered_dependencies(frozen.verify_farkas_certificate)
source_model_refutation = _with_metered_dependencies(frozen.source_model_refutation)
