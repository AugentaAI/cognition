"""Optional input validation for documents and trajectories.

The processor accepts prevalidated inputs. Call the appropriate validator
first to check the envelope version and consistency of the routing fields.
"""
from __future__ import annotations

SUPPORTED_VERSION = 2
#: The experience type AT-WPC-P segments; an absent ``type`` means trajectory.
TRAJECTORY_TYPE = "trajectory"

DOCUMENT_TYPES = frozenset({"doc", "document"})


def is_document_type(etype: object) -> bool:
    """True for a type the document path reads. An absent ``type`` is a TRAJECTORY (the wire
    contract's default), never a document, so this is deliberately strict about ``None``."""
    return isinstance(etype, str) and etype in DOCUMENT_TYPES


def _validate_common(experience: dict) -> dict:
    """The checks every landed envelope must pass whatever it carries: the shape, the version,
    and the routing snapshot agreeing with the flat attribution.

    The routing check is the one worth naming: the landed envelope carries its attribution
    BOTH flat (``org``/``workspace``/``connectorId``/``connectorRevision``) and inside the
    immutable ``routing`` snapshot, and an envelope whose two copies disagree is either
    corrupt or forged. Nothing downstream re-derives it -- ``core.process_experience`` reads
    the flat keys straight onto every node's ``metadata`` -- so this is the only place the
    contradiction can be caught.
    """
    if not isinstance(experience, dict):
        raise ValueError("experience must be a JSON object")
    v = experience.get("v")
    if v != SUPPORTED_VERSION:
        raise ValueError(
            f"unsupported experience (v={v!r}) -- this processor reads v={SUPPORTED_VERSION}")
    routing = experience.get("routing")
    if not isinstance(routing, dict):
        raise ValueError("experience has no immutable routing snapshot")
    if (
        not isinstance(experience.get("connectorId"), str)
        or experience.get("connectorId") != routing.get("connectorId")
        or experience.get("connectorRevision") != routing.get("revision")
        or experience.get("org") != routing.get("orgId")
        or experience.get("workspace") != routing.get("workspaceId")
    ):
        raise ValueError("experience attribution does not match its routing snapshot")
    source_type = routing.get("sourceType")
    direct_caller = routing.get("caller")
    if source_type is not None and (
        not isinstance(direct_caller, dict) or source_type != "api-key" or direct_caller.get("type") != "api-key"
        or direct_caller.get("apiKeyId") != routing.get("connectorId")
    ):
        raise ValueError("invalid direct API-key attribution")
    return experience


def validate_document_experience(experience: dict) -> dict:
    """Validate the document envelope. Payload decoding is a separate step."""
    _validate_common(experience)
    etype = experience.get("type")
    if not is_document_type(etype):
        raise ValueError(
            f"unsupported experience type ({etype!r}) -- the document path reads "
            f"{sorted(DOCUMENT_TYPES)}")
    if experience.get("events") is not None:
        raise ValueError(
            "a document carries no events -- 'events' is the trajectory step channel and the "
            "ingest door forbids it on a non-trajectory type")
    if experience.get("data") is None:
        raise ValueError("a document carries its payload in 'data', which is absent")
    return experience


def validate_experience(experience: dict) -> dict:
    """Validate one landed ``Experience`` and return it UNCHANGED (no renames, no copies --
    ``core.process_experience`` consumes it natively).

    Raises ``ValueError`` on an unsupported or malformed experience: ``v != 2``, a missing or
    contradictory routing snapshot, a non-trajectory ``type``, or ``events`` that is not a
    non-empty list. Callers log + skip (the drain's poison discipline) or map it to a 4xx.

    The shared shape/version/routing checks are ``_validate_common``; see its docstring for
    why the routing agreement is the one worth naming. A DOCUMENT type is refused here exactly
    as before -- the caller picks the gate, and picking this one for a document is a bug in the
    caller, not an input to tolerate.
    """
    _validate_common(experience)
    etype = experience.get("type")
    if etype is not None and etype != TRAJECTORY_TYPE:
        raise ValueError(
            f"unsupported experience type ({etype!r}) -- AT-WPC-P segments {TRAJECTORY_TYPE!r}")
    events = experience.get("events")
    if not isinstance(events, list) or not events:
        raise ValueError("experience has no events (a trajectory carries a non-empty step list)")
    return experience


def document_writer(experience: dict) -> str:
    """Use the user identity for personal writes and the connector for service writes.

    A directly attributed API key retains its own identity.
    """
    routing = experience.get("routing") if isinstance(experience, dict) else None
    caller = routing.get("caller") if isinstance(routing, dict) else None
    if isinstance(caller, dict) and caller.get("type") == "user":
        user_id = caller.get("userId")
        if isinstance(user_id, str) and user_id.strip():
            return f"user:{user_id}"
    if isinstance(routing, dict) and routing.get("sourceType") == "api-key":
        return f"api-key:{routing['caller']['apiKeyId']}"
    return f"connector:{experience.get('connectorId')}"


DEFAULT_WORKSPACE = "ws-default"


def scope_of(experience: dict) -> str:
    """Get the organization and workspace scope used by the embedder."""
    org = experience.get("org") if isinstance(experience, dict) else None
    if not isinstance(org, str) or not org.strip():
        raise ValueError("experience has no 'org' -- cannot derive a scope coordinate")
    workspace = experience.get("workspace") or DEFAULT_WORKSPACE
    return f"{org.strip()}:{str(workspace).strip()}"
