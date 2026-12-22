"""Assemble publishable coordinates independently of verification execution status."""

from .contracts import spans
from .rules import strict


def assemble_location(requirement, mapping, *, verified_candidate=None):
    """Use a valid Agent mapping unless the formal selector supplies a verified change.

    The original mapping remains in the caller's audit record, including failed
    or partial mappings. This function does not grant candidate eligibility.
    """
    roots = ()
    if isinstance(requirement, str) and isinstance(mapping, dict) and mapping.get("mapping_status") == "success":
        try:
            roots = spans(mapping.get("spans"), requirement)
        except ValueError:
            pass
    if not roots:
        return dict(final_spans=[], final_trigger_quotes=[], location_update_status="unchanged",
                    location_output_status="agent_failed")

    current, status = roots, "agent_preserved"
    if verified_candidate is not None:
        selected = spans(verified_candidate["source_spans"], requirement)
        if not selected:
            raise ValueError("Selected location is empty")
        kind = verified_candidate["kind"]
        if kind == "root" and selected == roots:
            pass
        elif ((kind == "subset" and strict(selected, roots))
              or (kind == "expansion" and strict(roots, selected))):
            current, status = selected, "m123_improved"
        else:
            raise ValueError("Selected location does not match a legal change from the Agent root")
    return dict(final_spans=[list(span) for span in current],
                final_trigger_quotes=[requirement[a:b] for a, b in current],
                location_update_status="updated" if status == "m123_improved" else "unchanged",
                location_output_status=status)
