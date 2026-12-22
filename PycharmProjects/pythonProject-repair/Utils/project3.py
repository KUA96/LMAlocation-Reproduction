from loguru import logger
from Utils.groupchat_utils import (
    select_next_one,
    filter_agents
)

import agentscope
import pandas as pd
from agentscope.agents import UserAgent
from agentscope.message import Msg
from agentscope.msghub import msghub

USER_TIME_TO_SPEAK = 1  # 增加用户输入的超时时间
DEFAULT_TOPIC = """
This is a chat room and you can speak freely and briefly. 来讨论list中所给的需求语句是否有需求异味，并将其分类。
"""

SYS_PROMPT = """
You can designate a member to reply to your message, you can use the @ symbol.
This means including the @ symbol in your message, followed by
that person's name, and leaving a space after the name.
【按序讨论‘file_list'里面的需求语句，判断需求异味并分类。数字是它们的序号，后面是需求语句的内容。】
【第一大类：模糊的异味
这类异味通常指的是需求文档中存在模糊、不明确或含糊不清的需求描述，使得需求难以理解和解释，无法准确地确定所需的功能或行为。
子类1：Subjective Language (主观语言)
描述：指使用了语义上没有客观定义的词语，例如“用户友好型”、“易于使用”、“成本效益型”等。
示例：架构以及编程必须确保简单的高效可维护性。
解释：这类异味出现在需求中使用了诸如“简单”、“高效”这样的形容词，这些词具有主观性，没有明确定义其具体含义或衡量标准。
子类2：Ambiguous Adverbs and Adjectives (模棱两可的副词和形容词)
描述：指某些副词和形容词性质不明确，如“几乎”、“相对”等。
子类3：Open-ended, Non-verifiable Terms (开放式、不可验证的条款)
描述：这类条款很难验证，因为它们提供了多种可能性，例如为开发人员提供了选择。
示例：系统只有在所有必需的传感器工作时具有足够的测量精度的情况下才能激活。
解释：这类异味出现在需求中使用了像“足够测量精度”这样没有明确定义具体要求的描述。
子类4：Superlatives 和 Comparatives (最高级和比较级)
描述：这类异味通常涉及使用了最高级或比较级的形容词或副词，而这些词往往没有明确定义的标准。】
【第二大类：歧义的异味
这类异味是指需求文档中存在多义性或多重解释的需求描述，导致开发团队无法确定应该如何解释和实现需求，可能导致功能缺陷或不一致性。
子类1：Lexical ambiguity (词汇歧义)
描述：当一个词有多种含义时会出现这种情况，例如“bank”可以指银行也可以指河岸。
示例：系统应在用户界面显示一个“bank”。
子类2：Grammar Ambiguity (语法歧义)
描述：如果句子结构复杂或存在多义性，导致句子结构本身可以有不同的解析。
子类3：Syntax Ambiguity (句法歧义)
描述：如果句子是以被动语态形式写的且用户元素未在句中指定，或者句子没有以句号结尾，则可能出现此类歧义。
示例：学生记录应当被记录。
子类4：Semantic ambiguity (语义歧义)
描述：语义上的歧义意味着一句话可能有不止一种解释。
子类5：Pragmatic ambiguity (语用歧义)
描述：这类歧义涉及到语境或意图方面的不确定性。】
【第三大类：冗余的异味
这类异味指的是需求文档中存在重复、冗余或多余的信息，这可能导致需求不清晰，增加了理解和解释的困难性。
子类1：Redundant Requirement Descriptions (冗余需求描述)
描述：多个需求描述了相同的功能或特性，但表述方式略有不同。
示例：用户应具备上传个人资料图片的能力；平台应允许用户上传个人资料图片。
子类2：Redundant Functionality (冗余功能)
描述：多个功能或操作可能是重复的或不必要的，导致系统的复杂性增加，并增加了开发和测试的工作量。
示例：用户必须登录使用用户名和密码；登录过程应包括用户输入有效的用户名和密码。】 
    工作顺序：1.RSDetector 2.RSClassifier 3.RSLocalizer 4.RSRemediator,第一个agent应该是RSDetector，然后再按顺序来，每4个agent都发言一次后，算结束一轮。
每一轮都要按照这个顺序。


All participants are: {agent_names}
"""

def main() -> None:  #搭建群聊环境   #自己打开ollama服务即可连接本地大模型，使用本地api接口
    """group chat"""
    npc_agents = agentscope.init(
        model_configs="D:/PycharmProjects/pythonProject8/conversation_with_metions/configs/model_configs.json",
        # 里面的class就是agent的类型，这里用了DialogAgent
        agent_configs="D:/PycharmProjects/pythonProject8/conversation_with_metions/configs/agent_configs.json",
    )

    user = UserAgent()

    agents = list(npc_agents) + [user]
    data = pd.read_csv('D:/smell_data/data1.csv', encoding='utf-8', sep='\t')
    file = data.values.tolist()
    length = len(file)
    file_list = ''
    while length > 0:
        file_list += str(length) + str(file[length-1][0]) + '--'
        length -= 1
    print(file_list)

    hint = Msg(  #初始消息
        name="Host",
        content=DEFAULT_TOPIC + 'file_list:' + file_list
        + SYS_PROMPT.format(
            agent_names=[agent.name for agent in agents],
        ),
        role="assistant",
    )

    rnd = 0
    speak_list = []
    length = len(file)
    rounds = 4*length

    with msghub(agents, announcement=hint):  #创建群聊，msghub共享消息池
        while rounds > 0:
            try:
                x = user(timeout=USER_TIME_TO_SPEAK)
                if x.content == "exit":
                    break
            except TimeoutError:
                length -= 1
                x = {"content": ""}
                logger.info(
                    f"User has not typed text for "
                    f"{USER_TIME_TO_SPEAK} seconds, skip.",
                )

            speak_list += filter_agents(x.get("content", ""), npc_agents)

            if len(speak_list) > 0:
                next_agent = speak_list.pop(0)
                x = next_agent()

            else:
                next_agent = select_next_one(npc_agents, rnd)
                x = next_agent()      #调用下一个agent，自动执行说话，可以是x = DialogAgent(name='xxx')

            speak_list += filter_agents(x.content, npc_agents)

            rnd += 1

            # 处理结果并传递给下一个agent
            if "no requirement smell" in x.content:
                print(f"需求例子 {file[length-1]} 没有需求异味")
                rounds -= 1
            else:
                if "ambiguous smell" in x.content or "redundant smell" in x.content or "vague smell" in x.content:
                    next_agent = filter_agents("@RSClassifier", npc_agents)[0]
                    x = next_agent()
                    speak_list += filter_agents(x.content, npc_agents)
                elif "Lexical ambiguity" in x.content or "Redundant Functionality" in x.content or "Subjective Language" in x.content:
                    next_agent = filter_agents("@RSLocalizer", npc_agents)[0]
                    x = next_agent()
                    speak_list += filter_agents(x.content, npc_agents)
                elif "需求异味定位结果" in x.content:
                    next_agent = filter_agents("@RSRemediator", npc_agents)[0]
                    x = next_agent()
                    speak_list += filter_agents(x.content, npc_agents)
                elif "给出修复方案" in x.content:
                    next_agent = filter_agents("@RSDetector", npc_agents)[0]
                    x = next_agent()
                    speak_list += filter_agents(x.content, npc_agents)
                rounds -= 1
if __name__ == "__main__":
    main()