"""Isolated CPU reference for historical scope reuse. No model dependencies."""

from .env import NeutralV3Env, parse_command
from .generator import generate_worlds
from .memory import GraphCurrentMemory, GraphGenericHistMemory, HegelScopeMemory, render_v3_prompt
from .types import Split

__all__ = [
    "GraphCurrentMemory", "GraphGenericHistMemory", "HegelScopeMemory", "NeutralV3Env",
    "Split", "generate_worlds", "parse_command", "render_v3_prompt",
]

from .generator import WorldRecord, generate_lineage_stress_worlds, generate_neural_worlds
from .memory import DemandAwareGenericMemory, decode_demand_record, encode_demand_record
from .policies import GenericRecordTeacher
from .neural_protocol import G2aV3NeuralSession, NEURAL_ARMS, render_v3_neural_prompt

__all__ += [
    "DemandAwareGenericMemory", "G2aV3NeuralSession", "GenericRecordTeacher",
    "NEURAL_ARMS", "WorldRecord", "decode_demand_record", "encode_demand_record",
    "generate_lineage_stress_worlds", "generate_neural_worlds", "render_v3_neural_prompt",
]
