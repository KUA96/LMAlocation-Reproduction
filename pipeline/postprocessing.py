from .schemas import locations

def finish(sample,agent,trigger,patterns):
    final,note=trigger,""
    if sample.ambiguity_type=="syntactic" and patterns:
        final,note=agent["PatternAwarePostProcessor"]().process(trigger,sample.requirement,patterns["syntactic_patterns"])
    return dict(before=trigger,after=final,reason=note,possible_locations=locations(sample.requirement,final))

