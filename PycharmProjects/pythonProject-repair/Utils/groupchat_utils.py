# -*- coding: utf-8 -*-
""" Group chat utils."""
import re
from typing import Sequence


def select_next_one(agents: Sequence, rnd: int) -> Sequence:
    """
    Select next agent.
    """
    return agents[rnd % len(agents)]


def filter_agents(string: str, agents: Sequence) -> Sequence:  #找语句中的名称
    """
    This function filters the input string for occurrences of the given names
    prefixed with '@' and returns a list of the found names.
    """
    if len(agents) == 0:
        return []

    # Create a pattern that matches @ followed by any of the candidate names
    pattern = (
        r"@(" + "|".join(re.escape(agent.name) for agent in agents) + r")\b"  #每个代理名字前都有一个@符号，并且名字后面跟着一个单词边界\b以确保完整的匹配,模式以@开头，\b结尾
    )

    # Find all occurrences of the pattern in the string
    matches = re.findall(pattern, string)

    # Create a dictionary mapping agent names to agent objects for quick lookup
    agent_dict = {agent.name: agent for agent in agents}   #agent_dict = {'Alice': Agent('Alice'),'Bob': Agent('Bob'),'Charlie': Agent('Charlie')}

    # Return the list of matched agent objects preserving the order
    ordered_agents = [
        agent_dict[name] for name in matches if name in agent_dict
    ]

    return ordered_agents   #被@三个则返回：[Agent('Alice'),Agent('Bob'),Agent('Charlie')]   这里Agent是指类，Agent('Alice')是代表Agent类的对象Alice，这是gpt回答的，所以这样表示。
                                        #实际是[Agent_obj1,Agent_obj2....]