"""cognition.ng_engine — engram dynamics: a deterministic spectral memory that consolidates
and forgets. Use `application.run_job` to execute a fold.

One operator — the plasticity-weighted graph Laplacian of the exp-node bond graph — governs
formation, salience, and forgetting:

  exp-nodes  (contract.py)   arrive → novelty gate (novelty.py): droplet | spark | founder
  bonds      (plasticity.py) semantic backbone × bounded Hebbian plasticity; decay + prune
  membranes  (membrane.py)   metastable low-permeability regions extracted by the spectral
                             core (_kernel/membrane_topology.py)
  heat       (heat.py)       salience = conserved measure diffusing across bonds, leaking out
                             of a membrane wall at exactly that wall's permeability, decaying
                             with wall-clock recency
  engrams    (engram.py)     t-class engrams with LINEAGE identity + changelog
  forgetting (forgetting.py) bonds break → nodes detach (cold storage) → membranes dissolve
  pipeline   (pipeline.py)   replay(exp_nodes, activations, t_now) — pure, deterministic in
                             (content, ordered usage history, time)
  chronicle  (interpret.py)  every stage emits a human-readable profile

The skill and role ledgers are available for checkpoint restoration even when
`evolve_skills_roles=False` disables their evolution.
"""
from cognition.at_classifier import class_posterior, trajectory_class

from .agents import (AgentRole, RoleInductionConfig, RoleLedger, approve_roles,
                     induce_agent_roles, induce_role_for_task, refine_role_with_llm,
                     role_competency)
from .contract import Activation, ExpNode, HydrationMiss, PassthroughEmbedder, normalize_embedding
from .engram import Engram, EngramLedger
from .heat import HeatField, HeatKernel, membrane_heat, membrane_retention
from .interpret import Chronicle
from .membrane import (DEFAULT_MIN_CLUSTER, Membrane, MembraneNode, MembraneSet,
                       MembraneTree, flatten_membrane_tree, form_membranes,
                       form_membranes_recursive, form_membranes_recursive_flat,
                       gap_prominence_of)
from .novelty import assess as assess_novelty
from .persistence import (embedding_source_from, load_snapshot, resume, restore, snapshot,
                          snapshot_parts)
from .pipeline import NGConfig, NGState, replay
from .plasticity import Bond, BondGraph
from .quality import (EngramQuality, QualityConfig, client_facing, contradiction, engram_quality,
                      find_redundant, score_ledger, split_contradiction)
from .skills import (Skill, SkillInductionConfig, SkillLedger, approve_skills, induce_skills,
                     skill_quality)
from .synthesize import compose_summary

__all__ = [
    "Activation", "ExpNode", "PassthroughEmbedder", "HydrationMiss", "normalize_embedding",
    "class_posterior", "trajectory_class", "compose_summary",
    "Engram", "EngramLedger",
    "HeatField", "HeatKernel", "membrane_heat", "membrane_retention",
    "Chronicle",
    "Membrane", "MembraneSet", "form_membranes",
    "MembraneNode", "MembraneTree", "form_membranes_recursive", "gap_prominence_of",
    "flatten_membrane_tree", "form_membranes_recursive_flat",
    "DEFAULT_MIN_CLUSTER",
    "assess_novelty",
    "NGConfig", "NGState", "replay",
    "snapshot", "restore", "resume", "snapshot_parts", "load_snapshot", "embedding_source_from",
    "Bond", "BondGraph",
    "EngramQuality", "QualityConfig", "client_facing", "contradiction", "engram_quality",
    "find_redundant", "score_ledger", "split_contradiction",
    "Skill", "SkillInductionConfig", "induce_skills", "approve_skills",
    "SkillLedger", "skill_quality",
    "AgentRole", "RoleInductionConfig", "induce_agent_roles", "induce_role_for_task",
    "approve_roles", "refine_role_with_llm",
    "RoleLedger", "role_competency",
]
