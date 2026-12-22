from dataclasses import dataclass

@dataclass(frozen=True)
class Config:
    preprocessing: bool = True
    pattern_matching: bool = True
    include_preprocessing: bool = True
    include_pattern_candidates: bool = True
    localization: bool = True
    postprocessing: bool = True
    revision: bool = True
    revision_mode: str = "template"
    model: str = "deepseek-flash"
    mechanism_one: bool = False
    mechanism_two: bool = False
    mechanism_three: bool = False

    semantic_agent_version: str = "v6"
    mechanism_one_version: str = "v2"
    mechanism_two_version: str = "v2"
    mechanism_three_version: str = "v2"

    ambiguity_localizer_version: str = "v4"
    localizer_failure_policy: str = "agent"

    def __post_init__(self):
        if self.ambiguity_localizer_version != "v4" or any((self.mechanism_one, self.mechanism_two, self.mechanism_three)):
            raise ValueError("This reproduction package supports only the frozen v4 route")
        if self.localizer_failure_policy not in {"agent", "error"}:
            raise ValueError("Unknown localizer_failure_policy")
        if self.semantic_agent_version not in ("v5", "v6"):
            raise ValueError(f"Unknown semantic Agent version {self.semantic_agent_version!r}")
        for value, allowed in ((self.mechanism_one_version, ("v2","strict")),
                               (self.mechanism_two_version, ("v2","legacy","guided")),
                               (self.mechanism_three_version, ("v2","legacy"))):
            if value not in allowed:
                raise ValueError(f"Unknown mechanism version {value!r}")
        if self.mechanism_two and self.mechanism_three and (self.mechanism_two_version=="v2") != (self.mechanism_three_version=="v2"):
            raise ValueError("Batch M2 and M3 v2 must be paired when both are enabled")
        if self.model != "deepseek-flash" or self.revision_mode != "template":
            raise ValueError("Only the unchanged Flash agents and template revision are implemented")
        for field in ("preprocessing", "pattern_matching", "include_preprocessing",
                      "include_pattern_candidates", "localization", "postprocessing", "revision", "mechanism_one", "mechanism_two", "mechanism_three"):
            if type(getattr(self, field)) is not bool:
                raise ValueError(f"{field} must be boolean")
