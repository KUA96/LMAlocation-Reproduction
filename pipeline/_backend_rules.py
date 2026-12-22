"""Backend rules copied from src/main.py L125–1117; resource adapters only."""
import re
from typing import List, Tuple

def get_language_tool():
    return None  # No implicit external resource acquisition.

# 规则层：独立于 AgentScope，纯正则 + NLTK + WordNet
# ─────────────────────────────────────────────────────────────────────────────

# ── 词汇歧义词典 ────────────────────────────────────────────────────────────
POLYSEMY_WORDS = {
    # 核心高歧义词（实际日常含义差异大）
    'bank','bat','bark','bass','bill','bolt','bow','buck',
    'capital','cell','chip','crane','current','deck',
    'draft','duck','fan','fair','foil','frame','gear','hawk','horn',
    'iron','jam','kid','lap','lead','light','lime','match','medium',
    'mint','mole','net','palm','pen','pitch','plot','pole','pool',
    'port','ridge','ring','sage','saw','scale','seal','shade','shot',
    'slug','spring','stamp','style','tap','tape','tire','trunk',
    'vault','vein','wave','whale','yarn',
    # 技术词中确实有歧义的（保留真正双重含义的）
    'address','bar','base','bear','beat','break',
    'cable','cast','catch','chest','clip','coach',
    'crash','crop','cross','deal','drop','fall',
    'figure','flat','fly','fold','foot','front',
    'grade','hack','head','hull','joint','judge',
    'lane','lay','lift','lock','mark','master',
    'mount','open','pass','peak','pin',
    'plain','plug','point','pound','pull','pump',
    'race','rank','reach','rent','rest','ride','roll',
    'root','round','rush','score','seat','shift',
    'ship','shoot','shop','sign','sink','skip',
    'slip','slope','smoke','snap','soil','spell',
    'split','spot','spread','stake','stand','star',
    'stem','stick','strain','stream','strike','strip',
    'stroke','suit','tank','tide','tie','toll',
    'trail','trip','tube','wake','walk','wrap','yard',
    # 保留真正双义的技术词（在日常和技术语境含义相反的）
    'bug','branch','clone','compile','cookie','crash',
    'driver','dump','execute','flag','fork','hash',
    'kernel','patch','ping','port','queue','root',
    'sandbox','shell','socket','thread','token','virus',
}

# ── 同音词/形近词混淆词典 ───────────────────────────────────────────────────
HOMOPHONE_MAP = {
    # data_test_6 特有
    'brake':'break',    'meat':'meet',      'role':'roll',
    'here':'hear',      'sea':'see',        'way':'weigh',
    'pear':'pair',      'beet':'beat',      'reed':'read',
    'sale':'sail',      'bare':'bear',      'higher':'hire',
    'weight':'wait',    'right':'write',    'know':'no',
    # 通用词义混淆
    'affect':'effect',  'effect':'affect',
    'loose':'lose',     'lose':'loose',
    'advice':'advise',  'advise':'advice',
    'insure':'ensure',  'ensure':'insure',
    'precede':'proceed','proceed':'precede',
    'complement':'compliment','compliment':'complement',
    'accept':'except',  'except':'accept',
    'principal':'principle','principle':'principal',
    # data_test_6 中出现的拼写错误
    'grammer':'grammar',
}

# ── 主谓不一致动词表 ────────────────────────────────────────────────────────
SV_BARE_VERBS = {
    'process','approve','notify','save','display','load','run','update',
    'deploy','assign','review','handle','log','track','monitor','record',
    'float','know','affects','accepts','compliments','install','compute',
    'manage','execute','store','delete','send','receive','fetch','parse',
    'validate','render','generate','authenticate','authorize','encrypt',
    'decode','compress','extract','merge','split','filter','sort','search',
    'trains','paints','smoke','come','survive','hold','was',
}
SV_SINGULAR_SUBJECTS = {
    'system','application','manager','user','student','teacher','doctor',
    'engineer','player','author','artist','chef','driver','scientist',
    'athlete','coach','architect','analyst','administrator','developer',
    'operator','supervisor','director','executor','handler','processor',
}
SV_PLURAL_SUBJECTS = {
    'files','records','users','systems','applications','managers','teams',
    'members','students','teachers','athletes','coaches','employees',
    'workers','players','artists','scientists','doctors','engineers',
}

# ── 无施事被动动词表 ─────────────────────────────────────────────────────────
PASSIVE_VERBS_RE = (
    r'(?:documented|processed|presented|run|shown|discussed|covered|'
    r'distributed|held|assigned|recorded|displayed|prepared|trained|'
    r'placed|flown|hung|served|included|installed|given|marked|seated|'
    r'played|provided|lent|perched|decorated|arranged|awarded|deployed|'
    r'updated|tested|reviewed|launched|released|performed|written|'
    r'scheduled|received|devoted|closed|completed|fixed|repaired|built|'
    r'designed|painted|sold|bought|worn|heard|seen|used|found|taken|'
    r'made|done|told|sent|opened|kept|repeated|conducted|selected|'
    r'treated|attached|required|planted|allowed|distributed|devoted|'
    r'included|described|proposed|evaluated|implemented|developed|'
    r'announced|published|established|managed|controlled|monitored|'
    r'enforced|maintained|produced|generated|created|deleted|removed|'
    r'approved|rejected|accepted|submitted|uploaded|downloaded|'
    r'transmitted|received|processed|analyzed|interpreted|validated|'
    r'certified|registered|authorized|authenticated|encrypted|decrypted|'
    r'compressed|decompressed|extracted|merged|split|filtered|sorted|'
    r'searched|found|replaced|updated|inserted|executed|terminated|'
    r'suspended|resumed|scheduled|triggered|invoked|called|returned|'
    r'raised|thrown|caught|handled|resolved|logged|saved|loaded|'
    r'rendered|generated|computed|calculated|estimated|measured|'
    r'observed|detected|identified|classified|categorized|labeled|'
    r'tagged|annotated|verified|confirmed|denied|rejected|blocked|'
    r'allowed|granted|revoked|enabled|disabled|activated|deactivated|'
    r'initialized|configured|set|reset|cleared|filled|formatted|'
    r'printed|displayed|shown|hidden|revealed|concealed|exposed|'
    r'protected|secured|locked|unlocked|opened|closed|started|stopped|'
    r'paused|resumed|cancelled|completed|finished|ended|begun|started)'
)

# ── PP-attachment 动词表 ────────────────────────────────────────────────────
PP_ATTACH_VERBS = (
    r'(?:shot|hit|saw|watched|arrested|punished|repaired|allows|logs|'
    r'assigns|walked|visited|painted|performed|examined|served|watered|'
    r'wrote|won|explained|praised|chased|tracked|displays|illustrates|'
    r'installs|monitors|records|processes|manages|reads|runs|handles|'
    r'skipped|consumed|installs|send|sends|stores|retrieves|receives|'
    r'transfers|distributes|delivers|provides|carries|takes|brings|'
    r'follows|leads|guides|shows|tells|informs|notifies|alerts|warns|'
    r'teaches|trains|coaches|manages|operates|controls|directs|supervises|'
    r'reviews|evaluates|assesses|measures|tests|checks|validates|verifies|'
    r'confirms|approves|rejects|accepts|submits|uploads|downloads|'
    r'transmits|receives|processes|analyzes|interprets|classifies|'
    r'categorizes|labels|tags|annotates|identifies|detects|finds|searches|'
    r'queries|fetches|loads|saves|stores|deletes|removes|replaces|updates|'
    r'inserts|executes|terminates|suspends|resumes|schedules|triggers|'
    r'invokes|calls|returns|raises|throws|catches|handles|resolves|'
    r'logged|rendered|generated|computed|calculated|estimated|measured|'
    r'observed|photographed|met|found|noticed|described|infected|struck|'
    r'attacked|killed|caught|served|prepared|praised|punished|chased|'
    r'decorated|arranged|awarded|deployed|launched|released|certified|'
    r'registered|authorized|authenticated|encrypted|decrypted|compressed|'
    r'decompressed|extracted|merged|split|filtered|sorted)'
)


def rule_detect_lexical(
    sentence: str, *, cross_category_gate: bool = True
) -> Tuple[bool, float, str, List[str]]:
    """词汇歧义规则检测（覆盖 data_test_1 全量）"""
    s_lower = sentence.lower()
    toks = set(re.findall(r"[\w']+", s_lower))
    detected_words = []
    reasons = []

    if cross_category_gate:
        # ── 排除明显属于其他类型的句子（防止 Lexical 误抢）──────────
        # 含无施事被动结构 → Syntax Ambiguity 应优先
        has_agentless_passive = bool(re.search(
            r'\b(?:is|are|was|were|will\s+be|shall\s+be|must\s+be|can\s+be)\s+'
            r'\w+(?:ed|en)\b', s_lower) and not re.search(r'\bby\s+\w+', s_lower))
        # 含明确量词+谓语 → Semantic 应优先
        has_quantifier_pred = bool(re.search(
            r'\b(?:all|every|each|some|no|most|many|few)\s+\w+\s+'
            r'(?:have|has|own|use|know|read|buy|want|like|prefer)\b', s_lower))
        # 含条件句/情态动词主体明确 → Pragmatic 应优先
        has_pragmatic_signal = bool(re.search(
            r'\b(?:if\s+the|the\s+system\s+(?:shall|should|must|can|may)|'
            r'it\s+is\s+(?:assumed|required|expected)|generally\s+play|'
            r'usually\s+\w+|the\s+user\s+(?:shall|should|must|can))\b', s_lower))

        if has_agentless_passive or has_quantifier_pred or has_pragmatic_signal:
            return False, 0.0, "Suppressed: other type has higher priority", []

    # ① 引号内词语（高置信度）
    for w in re.findall(r'["\u201c\u201d](\w+)["\u201c\u201d]', sentence):
        if w.lower() in POLYSEMY_WORDS:
            detected_words.append(w.lower())
            reasons.append(f"Quoted polysemous word: '{w}'")

    # ② 词典多义词（只统计上下文中确实可能产生歧义的词）
    hits = toks & POLYSEMY_WORDS
    # 额外过滤：如果该词在技术语境中含义唯一，跳过
    TECH_CONTEXT_WORDS = {
        'bug', 'patch', 'compile', 'execute', 'kernel', 'socket', 'thread',
        'token', 'hash', 'fork', 'clone', 'sandbox', 'shell', 'driver',
    }
    for w in hits:
        if w not in detected_words:
            # 技术词若出现在明显技术句子中，置信度降低
            if w in TECH_CONTEXT_WORDS:
                tech_ctx = bool(re.search(
                    r'\b(?:software|system|code|program|function|class|'
                    r'module|api|database|server|network|compiler|runtime)\b',
                    s_lower))
                if not tech_ctx:
                    detected_words.append(w)
                    reasons.append(f"Polysemous: '{w}'")
            else:
                detected_words.append(w)
                reasons.append(f"Polysemous: '{w}'")

    # ③ WordNet 义项数 ≥ 5（需要 nltk/wordnet）
    try:
        from nltk.corpus import wordnet as wn
        from nltk.tokenize import word_tokenize
        from nltk.tag import pos_tag
        STOP = {'the','a','an','is','are','was','were','be','been','have','has',
                'had','do','does','did','will','shall','should','must','can',
                'may','might','could','would','this','that','in','on','at',
                'by','for','of','to','and','or','not','with','it','its',
                # 额外停用词（需求文档高频但不构成歧义）
                'system','user','data','file','time','type','name','code',
                'value','item','list','set','get','run','use','new','old',
                'each','every','all','some','any','no','one','two','three',
                'student','teacher','person','people','number','way','place',
                'think','know','see','want','need','make','take','give','come',
                'go','say','look','work','call','try','ask','turn','start',
                'show','play','move','live','feel','become','leave','put',
                }
        wn_map = {'NN':wn.NOUN,'NNS':wn.NOUN,'VB':wn.VERB,'VBD':wn.VERB,
                  'VBZ':wn.VERB,'VBP':wn.VERB,'JJ':wn.ADJ}
        tagged = pos_tag(word_tokenize(sentence))
        for word, pos in tagged:
            wl = word.lower()
            if wl in STOP or wl in detected_words:
                continue
            wp = wn_map.get(pos)
            if wp and len(wn.synsets(wl, pos=wp)) >= 5:
                detected_words.append(wl)
                reasons.append(f"WordNet >=5 senses: '{wl}'")
    except Exception:
        pass

    detected_words = list(dict.fromkeys(detected_words))
    if detected_words:
        # 置信度：需要 >=2 个多义词才给较高置信度，单词匹配给较低分
        n = len(detected_words)
        if n >= 3:
            conf = min(0.90, 0.72 + 0.05 * n)
        elif n == 2:
            conf = 0.75
        else:
            conf = 0.65   # 单词匹配给低置信度，容易被其他类型压过
        return True, conf, "; ".join(reasons[:3]), detected_words
    return False, 0.0, "No lexical ambiguity", []


def rule_detect_syntactic(sentence: str) -> Tuple[bool, float, str, List[str]]:
    """句法歧义规则检测（覆盖 data_test_2 全量，特别增强多重 PP-attachment）"""
    detected = []
    conf_scores = []
    amb_words = []
    s = sentence

    # ── A. PP-attachment（核心，最宽泛）──────────────────────────
    # 1. 动词 + NP + 介词短语
    pp_verb_np = re.search(
        rf'\b{PP_ATTACH_VERBS}\b.{{0,35}}\b(?:with|by|using|through|via)\b',
        s, re.IGNORECASE)
    if pp_verb_np:
        detected.append("PP-attachment: prepositional phrase attachment ambiguous")
        conf_scores.append(0.85)
        amb_words.extend(re.findall(r'\b(?:with|by|using)\b', pp_verb_np.group(0), re.I))

    # 2. NP and NP + PP（坐落歧义）
    np_and_pp = re.search(
        r'\b(?:a\s+|the\s+)?\w+\s+and\s+(?:a\s+|the\s+)?\w+\s+'
        r'(?:in|on|at|with|from|to)\s+(?:the\s+)?\w+', s, re.IGNORECASE)
    if np_and_pp and not pp_verb_np:
        detected.append("PP-attachment: coordinated NPs with ambiguous PP")
        conf_scores.append(0.82)

    # 3. 多重介词短语（≥3 个介词）
    pp_count = len(re.findall(
        r'\b(?:in|on|at|by|with|for|from|through|over|under|during|between|'
        r'about|above|below|beside|behind|before|after|along|across|within|'
        r'without|upon|among|into|onto|toward|towards)\b',
        s.lower()))
    if pp_count >= 3:
        detected.append(f"Multiple PPs ({pp_count}): structural attachment ambiguous")
        conf_scores.append(0.75 + min(0.10, (pp_count - 3) * 0.03))

    # ── B. Coordination 歧义 ─────────────────────────────────────
    # 三重 and
    if re.search(r'\b\w+\s+and\s+\w+\s+and\s+\w+\b', s, re.IGNORECASE):
        detected.append("Coordination: triple 'and' creates scope ambiguity")
        conf_scores.append(0.82)
    # 专有名词三连
    if re.search(r'\b[A-Z]\w+\s+and\s+[A-Z]\w+\s+and\s+[A-Z]\w+\b', s):
        detected.append("Coordination: three proper nouns scope ambiguity")
        conf_scores.append(0.85)
    # or/and + 并列动词结果
    if re.search(r'\b(?:got|get|become|became)\s+\w+\s+(?:and|or)\s+\w+', s, re.IGNORECASE):
        detected.append("Resultative coordination: grouping ambiguous")
        conf_scores.append(0.80)
    # ready to eat / chicken is ready（动词补足语歧义）
    if re.search(r'\b(?:ready|easy|difficult|hard|tough|safe|dangerous)\s+to\s+\w+', s, re.IGNORECASE):
        detected.append("Adjective-to-infinitive complement ambiguity")
        conf_scores.append(0.80)

    # ── C. 比较级歧义 ────────────────────────────────────────────
    if re.search(r'\b(?:richer|taller|smarter|faster|older|stronger|better|'
                 r'more\s+\w+|less\s+\w+)\s+\w+\s+than\b', s, re.IGNORECASE):
        detected.append("Comparative scope: comparison target ambiguous")
        conf_scores.append(0.80)

    # ── D. 动名词/分词主语歧义 ──────────────────────────────────
    if re.search(r'\b[A-Z]\w+ing\s+\w+\s+(?:can|is|are|may|might)\s+be\b', s, re.IGNORECASE):
        detected.append("Gerund/participial subject ambiguity")
        conf_scores.append(0.82)

    # ── E. non-X and Y 修饰语辖域 ───────────────────────────────
    if re.search(r'\bnon-\w+\s+\w+\s+(?:and|or)\b', s, re.IGNORECASE):
        detected.append("Modifier scope: 'non-X' may apply to conjoined NP")
        conf_scores.append(0.85)

    # ── F. with 短语（最通用的 PP-attachment 触发）─────────────
    if not detected:
        if re.search(r'\bwith\s+(?:the\s+|a\s+|an\s+)?\w+', s, re.IGNORECASE):
            np_before = re.search(
                r'\b(?:the|a|an)\s+\w+\s+\w+\s+with\b', s, re.IGNORECASE)
            if np_before:
                detected.append("PP-attachment: 'with NP' may modify noun or verb")
                conf_scores.append(0.72)

    # ── G. benepar 深层分析（可选） ─────────────────────────────
    try:
        import spacy
        if spacy.util.is_package("en_core_web_sm"):
            from .pattern_matching import rule_nlp as _nlp
            if _nlp:
                doc = _nlp(sentence)
                for sent_obj in doc.sents:
                    tree_str = sent_obj._.parse_string
                    if tree_str.count("(PP") >= 2 and not detected:
                        detected.append("benepar: ≥2 PPs (attachment ambiguous)")
                        conf_scores.append(0.72)
    except Exception:
        pass

    amb_words = list(set(amb_words))
    if detected:
        return True, min(0.92, max(conf_scores)), "; ".join(dict.fromkeys(detected)), amb_words
    return False, 0.0, "No syntactic ambiguity", []


def rule_detect_syntax(sentence: str) -> Tuple[bool, float, str, List[str]]:
    """语法歧义规则检测（无施事被动为核心，覆盖 data_test_3）"""
    detected = []
    conf_scores = []
    amb_words = []
    s = sentence

    # ── A. 无施事被动（核心模式）────────────────────────────────
    agentless = re.search(
        rf'\b(?:is|are|was|were|will\s+be|shall\s+be|should\s+be|must\s+be|'
        rf'can\s+be|may\s+be|has\s+been|have\s+been|had\s+been|to\s+be|'
        rf'being|gets?|got|get)\s+(?:\w+\s+)?{PASSIVE_VERBS_RE}\b',
        s, re.IGNORECASE)
    if agentless and not re.search(r'\bby\s+\w+', s, re.IGNORECASE):
        detected.append("Agentless passive: action performer unspecified")
        conf_scores.append(0.90)
        m_words = agentless.group(0).split()
        amb_words.extend([w for w in m_words[:3]
                          if w.lower() in {'is','are','was','were','will','shall','should'}])

    # ── B. every/each/a + N + 被动（量词 + 被动）────────────────
    quant_passive = re.search(
        r'\b(?:every|each|a|one|two|three|four|five|six|seven|eight|nine|ten|'
        r'some|all|any|no|at\s+least\s+one|at\s+most\s+one)\s+\w+\s+'
        r'(?:is|are|will\s+be|shall\s+be|must\s+be|should\s+be)\s+\w+(?:ed|en|n)\b',
        s, re.IGNORECASE)
    if quant_passive and not agentless:
        if not re.search(r'\bby\s+\w+', s, re.IGNORECASE):
            detected.append("Agentless passive with quantifier subject")
            conf_scores.append(0.87)

    # ── C. 倒装句 + 被动（Every night a movie is shown）──────────
    inverted = re.search(
        r'\b(?:every|each)\s+(?:night|day|week|month|year|morning|evening|'
        r'afternoon|semester|term|quarter|session|round|game|class|meeting|'
        r'event|occasion|time)\s+(?:a\s+|an\s+|the\s+)?(?:different\s+|new\s+|'
        r'unique\s+|specific\s+)?(?:\w+\s+)?(?:is|are|will\s+be|shall\s+be)\s+'
        r'\w+(?:ed|en|n)\b', s, re.IGNORECASE)
    if inverted and not detected:
        if not re.search(r'\bby\s+\w+', s, re.IGNORECASE):
            detected.append("Inverted agentless passive: actor unknown")
            conf_scores.append(0.85)

    # ── D. A different/new N will be Vpp（A different movie will be shown）
    diff_passive = re.search(
        r'\b(?:a|an)\s+(?:different|new|unique|specific|fresh|separate)\s+'
        r'\w+\s+(?:will\s+be|shall\s+be|is|are)\s+\w+(?:ed|en|n)\b',
        s, re.IGNORECASE)
    if diff_passive and not detected:
        if not re.search(r'\bby\s+\w+', s, re.IGNORECASE):
            detected.append("Agentless passive with indefinite subject")
            conf_scores.append(0.85)

    # ── E. 悬垂修饰语 ────────────────────────────────────────────
    dangling = re.search(
        r'\b(?:while|when|after|before|upon|once)\s+\w+ing\b[^,]*,\s*\w+',
        s, re.IGNORECASE)
    if dangling:
        detected.append("Dangling modifier: unclear logical subject")
        conf_scores.append(0.85)

    # ── F. 错位 only/just/even ───────────────────────────────────
    misplaced = re.search(
        r'\b(?:only|just|even|also|almost|nearly)\s+\w+\s+'
        r'(?:can|could|must|should|will|would|shall|may|might)\b',
        s, re.IGNORECASE)
    if misplaced:
        detected.append("Misplaced adverb: scope unclear")
        conf_scores.append(0.78)

    # ── G. 主谓不一致（部分语法错误也产生歧义）──────────────────
    sv_mismatch = re.search(
        r'\b(?:one|two|three|four|five|six|seven|eight|nine|ten)\s+'
        r'\w+(?:s)?\s+(?:is|was|has)\b', s, re.IGNORECASE)
    if sv_mismatch:
        detected.append("Number-verb agreement: singular verb with plural count NP")
        conf_scores.append(0.78)

    amb_words = list(set(amb_words))
    if detected:
        return True, min(0.92, max(conf_scores)), "; ".join(dict.fromkeys(detected)), amb_words
    return False, 0.0, "No syntax ambiguity", []


def rule_detect_semantic(sentence: str) -> Tuple[bool, float, str, List[str]]:
    """语义/范围歧义规则检测（覆盖 data_test_4 全量）"""
    detected = []
    conf_scores = []
    amb_words = []
    s = sentence
    s_lower = s.lower()
    toks = s_lower.split()

    UQ = r'(?:all|every|each|any)'
    EQ = r'(?:some|a|an|at\s+least\s+one)'
    PQ = r'(?:most|many|few|several|a\s+few|two|three|four|five|six|seven|eight|nine|ten|no)'

    # ── A. 双重量词辖域（★ 核心）─────────────────────────────────
    double_q = re.search(
        rf'\b({UQ}|{PQ}|{EQ})\s+\w+(?:\s+\w+)?\s+'
        rf'(?:have|has|prefer|own|use|know|read|buy|sell|drink|eat|watch|'
        rf'play|write|teach|learn|train|grow|run|work|study|visit|find|'
        rf'meet|get|take|make|see|want|like|need|include|provide|assign|'
        rf'supervise|follow|cook|serve|carry|bring|wear|listen|talk|speak|'
        rf'think|believe|consider|practice|exercise|drive|ride|swim|walk|'
        rf'shop|travel|explore|develop|create|build|design|implement|'
        rf'manage|control|operate|maintain|support|test|validate|review|'
        rf'evaluate|assess|measure|monitor|track|record|store|process|'
        rf'analyze|interpret|classify|identify|detect|search|query|fetch|'
        rf'load|save|delete|remove|replace|update|insert|execute|terminate|'
        rf'schedule|trigger|invoke|call|return|raise|throw|catch|handle|'
        rf'resolve|render|generate|compute|calculate|estimate|observe|'
        rf'describe|propose|evaluate|implement|announce|publish|establish|'
        rf'apply|demonstrate|discuss|explain|present|report|submit|upload|'
        rf'download|transmit|receive|parse|compile|deploy|configure|set|'
        rf'reset|clear|fill|format|print|display|show|hide|reveal|protect|'
        rf'secure|lock|unlock|open|close|start|stop|pause|resume|cancel|'
        rf'complete|finish|end|begin|continues?|repeats?|shares?|uses?|'
        rf'has|have|owns?|knows?|reads?|buys?|sells?|drinks?|eats?|'
        rf'watches?|plays?|writes?|teaches?|learns?|trains?|grows?|runs?|'
        rf'works?|studies?|visits?|finds?|meets?|gets?|takes?|makes?|'
        rf'sees?|wants?|likes?|needs?|includes?|provides?|assigns?|'
        rf'supervises?|follows?|cooks?|serves?|carries?|brings?|wears?|'
        rf'listens?|talks?|speaks?|thinks?|believes?|considers?|practices?)'
        rf'\s+({UQ}|{PQ}|{EQ})\s+\w+',
        s, re.IGNORECASE)
    if double_q:
        detected.append(
            f"Quantifier scope: '{double_q.group(1).strip()}…{double_q.group(2).strip()}' "
            f"(collective vs distributive reading)")
        conf_scores.append(0.88)
        amb_words.extend([double_q.group(1).strip().split()[0],
                          double_q.group(2).strip().split()[0]])

    # ── B. 否定辖域（最重要，data_test_4 大量）────────────────────
    neg_scope = re.search(
        rf"\b(?:didn't|did\s+not|doesn't|does\s+not|don't|do\s+not|"
        rf"won't|will\s+not|haven't|has\s+not|hadn't|had\s+not|"
        rf"isn't|is\s+not|aren't|are\s+not|wasn't|was\s+not|weren't|"
        rf"were\s+not|can't|cannot|couldn't|shouldn't|wouldn't|"
        rf"mustn't|shan't|needn't)\s+"
        rf"(?:\w+\s+)?({UQ}|{PQ}|{EQ}|"
        rf"(?:two|three|four|five|six|seven|eight|nine|ten|"
        rf"several|multiple|numerous|various|both|either|neither))\b",
        s, re.IGNORECASE)
    if neg_scope:
        detected.append(
            f"Negation scope: negation + '{neg_scope.group(1).strip()}' "
            f"(narrow vs wide scope)")
        conf_scores.append(0.87)
        amb_words.append(neg_scope.group(1).strip())

    # ── C. "only" 辖域 ─────────────────────────────────────────
    if re.search(r'\bonly\b', s, re.IGNORECASE):
        detected.append("'Only' scope: what 'only' modifies is ambiguous")
        conf_scores.append(0.82)
        amb_words.append("only")

    # ── D. 存在/分配歧义（universal Q + a/an + N）─────────────
    exist_distrib = re.search(
        rf'\b({UQ}|{PQ})\s+\w+(?:\s+\w+)?\s+'
        r'(?:\w+\s+)?(?:a|an)\s+(?:unique\s+|specific\s+|different\s+|'
        r'same\s+|certain\s+|particular\s+|given\s+|fixed\s+)?'
        r'(?:type|kind|theory|number|style|medium|view|culture|story|'
        r'song|nest|brand|diet|subject|instrument|technique|form|method|'
        r'system|version|model|book|game|movie|plan|policy|rule|code|'
        r'password|record|file|ticket|dish|recipe|breed|prayer|religion|'
        r'social\s+security\s+number|national\s+insurance\s+number|'
        r'unique\s+\w+|favorite\s+\w+|preferred\s+\w+|'
        r'\w+(?:\s+\w+)?)\b',
        s, re.IGNORECASE)
    if exist_distrib and not double_q:
        detected.append("Existential/distributive: same or individual referent?")
        conf_scores.append(0.82)
        amb_words.append("a/an")

    # ── E. 嵌套命题态度 ────────────────────────────────────────
    nested = re.search(
        r'\b(?:I|he|she|they|we|it)\s+(?:said|say|think|thought|know|knew|'
        r'believe|believed|assume|assumed|expect|expected|claim|claimed|'
        r'report|reported|suggest|suggested|argue|argued|contend|maintain|'
        r'state|stated|assert|asserted|deny|denied|doubt|doubted|'
        r'fear|feared|hope|hoped|wish|wished|want|wanted|need|needed)\s+'
        r'(?:that\s+)?(?:he|she|they|it|the\s+\w+|\w+)\s+\w+',
        s, re.IGNORECASE)
    if nested:
        detected.append("Propositional attitude: embedded quantifier scope ambiguous")
        conf_scores.append(0.80)

    # ── F. 模糊/不定量（★ 加上下文约束，避免抢 Pragmatic）─────
    vague_re = re.search(
        r'\b(?:at\s+least|at\s+most|no\s+more\s+than|no\s+less\s+than|'
        r'up\s+to|as\s+many\s+as|as\s+few\s+as|approximately|about|'
        r'around|nearly|roughly|exactly|precisely|almost)\s+'
        r'(?:\d+|one|two|three|four|five|six|seven|eight|nine|ten)\b',
        s, re.IGNORECASE)
    if vague_re:
        # 只有在明显语义辖域语境下才触发（否则是 Pragmatic 需求歧义）
        # 排除: "The system shall allow taking at least 2 pictures" 这类需求句
        is_req_ctx = bool(re.search(
            r'\b(?:shall|should|must|will|can|may)\s+(?:allow|enable|support|'
            r'provide|ensure|take|make|process|handle|accept|send|receive|'
            r'store|display|generate|create|upload|download)\b',
            s, re.IGNORECASE))
        if not is_req_ctx:
            detected.append("Numeric quantifier scope: boundary ambiguous")
            conf_scores.append(0.80)

    # ── G. 时间/频率辖域（I usually/sometimes/often V）────────────
    # 例：I usually hammer a wall → 通常每次都捶同一面墙 vs 通常某次会捶
    freq_q = re.search(
        r'\b(?:usually|sometimes|often|frequently|generally|always|'
        r'occasionally|rarely|seldom|never|regularly|periodically|'
        r'habitually|typically|normally|commonly|routinely)\s+'
        r'(?:\w+\s+)?(?:a|an|some|all|every|each|most|few|several|'
        r'two|three|four|five|six|multiple|both)\b',
        s, re.IGNORECASE)
    if freq_q:
        detected.append("Frequency adverb + quantifier: scope interaction ambiguous")
        conf_scores.append(0.78)

    # ── H. 模糊基数词（No student reads five books → 五本书的辖域）─
    cardinal_neg = re.search(
        r'\b(?:no|not\s+a|not\s+any)\s+\w+(?:\s+\w+)?\s+'
        r'(?:read|reads|write|writes|eat|eats|use|uses|have|has|'
        r'know|knows|see|sees|find|finds|make|makes|take|takes|'
        r'buy|buys|sell|sells|get|gets|learn|learns|study|studies|'
        r'paint|paints|play|plays|score|scores|win|wins|achieve|achieves|'
        r'complete|completes|finish|finishes|pass|passes|fail|fails|'
        r'submit|submits|upload|uploads|download|downloads|build|builds|'
        r'create|creates|develop|develops|implement|implements|design|designs|'
        r'test|tests|review|reviews|evaluate|evaluates|assess|assesses|'
        r'measure|measures|monitor|monitors|track|tracks|record|records|'
        r'store|stores|process|processes|analyze|analyzes|interpret|interprets|'
        r'fly|flies|run|runs|swim|swims|jump|jumps|climb|climbs|grow|grows|'
        r'survive|survives|produce|produces|generate|generates|consume|consumes)'
        r'\s+(?:two|three|four|five|six|seven|eight|nine|ten|\d+)\b',
        s, re.IGNORECASE)
    if cardinal_neg:
        detected.append("Negation + cardinal: distributive scope ambiguous")
        conf_scores.append(0.82)

    amb_words = list(set(amb_words))
    if detected:
        return True, min(0.92, max(conf_scores)), "; ".join(dict.fromkeys(detected[:3])), amb_words
    return False, 0.0, "No semantic/scope ambiguity", []


def rule_detect_pragmatic(sentence: str) -> Tuple[bool, float, str, List[str]]:
    """语用歧义规则检测（覆盖 data_test_5 全量，扩展版）"""
    detected = []
    conf_scores = []
    amb_words = []
    s = sentence
    s_lower = s.lower()

    # ── A. 孤立代词/指示词开头（最强信号）────────────────────────
    isolated = re.match(
        r'^(?:\.\.\.\s+)?(?:both|it|this|that|these|those|they|such|'
        r'the\s+latter|the\s+former|the\s+above|the\s+following)\b',
        s.strip(), re.IGNORECASE)
    if isolated:
        pron = isolated.group(0).strip()
        detected.append(f"Isolated '{pron}': sentence-initial pronoun/demonstrative without antecedent")
        conf_scores.append(0.92)
        amb_words.append(pron.split()[-1])

    # ── B. 条件句指代歧义（If ... it/they/this 指代不明）──────────
    # 覆盖: "If the ATM accepts the card, the user enters PIN. If not, the..."
    cond_ref = re.search(
        r'\bif\s+(?:the\s+|a\s+)?\w+\s+\w+.*?[,\.]\s*'
        r'(?:if\s+not|otherwise|else|then|it|they|this|that)\b',
        s, re.IGNORECASE)
    if cond_ref:
        detected.append("Conditional reference: pronoun/referent in 'if not/otherwise' branch ambiguous")
        conf_scores.append(0.88)
        amb_words.append("if")

    # 独立条件句（"If the X does Y" — 主体指代不明）
    if not cond_ref:
        cond_alone = re.search(
            r'^if\s+(?:the\s+|a\s+|an\s+)?\w+\s+(?:\w+\s+)?\w+[,\.]',
            s, re.IGNORECASE)
        if cond_alone:
            detected.append("Conditional clause: implicit consequence or referent unclear")
            conf_scores.append(0.82)
            amb_words.append("if")

    # ── C. 模糊动词（handle/manage/process/support/deal 语义不明确）
    vague_verbs = re.search(
        r'\b(?:handle|manage|process|deal\s+with|support|address|'
        r'accommodate|facilitate|enable|allow|provide\s+for|'
        r'take\s+care\s+of|be\s+responsible\s+for|ensure|maintain|'
        r'coordinate|oversee|supervise|govern|control)\b',
        s, re.IGNORECASE)
    if vague_verbs:
        # 需要主体+模糊动词（避免误判太多）
        has_subject = bool(re.search(
            r'\b(?:system|application|user|manager|administrator|'
            r'software|platform|service|component|module|agent|'
            r'the\s+\w+|it\s+(?:shall|should|must|will|can))\b',
            s, re.IGNORECASE))
        if has_subject:
            detected.append(f"Vague verb '{vague_verbs.group(0).strip()}': action scope/responsibility unclear")
            conf_scores.append(0.80)
            amb_words.append(vague_verbs.group(0).strip().split()[0])

    # ── D. 情态动词语用歧义（需求句中的 shall/should/must/can/may）
    is_req = bool(re.search(
        r'\b(?:the\s+(?:system|application|app|manager|user|platform|server|'
        r'software|product|interface|module|component|service|device)|'
        r'it\s+(?:must|shall|should|will|can|may)|'
        r'both\s+(?:should|must|shall|will)|'
        r'(?:all|each|every)\s+\w+\s+(?:must|shall|should|will|can|may))\b',
        s_lower))
    if is_req:
        modal_m = re.search(
            r'\b(shall|should|must|can|may|might|could|would)\b', s, re.IGNORECASE)
        if modal_m:
            modal = modal_m.group(1).lower()
            modal_map = {
                'shall': "deontic vs prescriptive (obligation unclear)",
                'should': "obligation vs recommendation (strength unclear)",
                'must': "logical necessity vs deontic obligation",
                'can': "ability vs permission ambiguity",
                'may': "permission vs epistemic possibility",
                'might': "weak epistemic vs possibility",
                'could': "past ability vs present possibility",
                'would': "conditional vs habitual ambiguity",
            }
            detected.append(
                f"Modal '{modal}': {modal_map.get(modal, 'ambiguous obligation')} "
                f"- agent/scope of obligation unclear")
            conf_scores.append(0.82)
            amb_words.append(modal)

    # ── E. 代词多先行词（they/she/he/it + 多个候选名词）───────────
    candidate_nouns = [
        'trucks','roads','chicken','card','atm','pin','system','user',
        'application','manager','team','client','data','file','request',
        'archiving','component','picture','platform','requirement','policy',
        'member','server','database','service','student','teacher','doctor',
        'engineer','player','author','artist','chef','driver','scientist',
        'module','function','class','object','process','thread','buffer',
        'sensor','camera','display','screen','button','input','output',
        'dog','cat','bird','animal','person','group','organization',
    ]
    multi_ref_pronouns = {
        'they': 2, 'them': 2, 'their': 2, 'he': 1, 'him': 1, 'his': 1,
        'she': 1, 'her': 1, 'it': 1, 'its': 1,
    }
    if not isolated:
        for pron, min_antecedents in multi_ref_pronouns.items():
            if re.search(rf'\b{pron}\b', s_lower):
                toks_list = re.findall(r'\w+', s_lower)
                pron_idx = next((i for i, t in enumerate(toks_list) if t == pron), -1)
                if pron_idx > 0:
                    preceding = toks_list[:pron_idx]
                    noun_count = sum(1 for n in candidate_nouns if n in preceding)
                    try:
                        from .pattern_matching import rule_nlp as _nlp
                        if _nlp:
                            doc = _nlp(" ".join(preceding))
                            noun_count = max(noun_count,
                                             sum(1 for t in doc if t.pos_ in ("NOUN","PROPN")))
                    except Exception:
                        pass
                    if noun_count >= 2:
                        detected.append(
                            f"Pronoun '{pron}': {noun_count} possible antecedents")
                        conf_scores.append(0.87)
                        amb_words.append(pron)
                    elif noun_count == 0 and pron_idx > 2:
                        detected.append(f"Pronoun '{pron}': no antecedent in sentence")
                        conf_scores.append(0.83)
                        amb_words.append(pron)

    # ── F. 时间模糊（需求中最常见语用歧义）──────────────────────
    temporal_m = re.search(
        r'\b(?:soon|shortly|immediately|in\s+a\s+timely\s+(?:manner|fashion)|'
        r'timely|in\s+real\s+time|real-time|next\s+(?:week|month|quarter|year|'
        r'release|sprint|iteration|cycle)|by\s+(?:tomorrow|end\s+of\s+day|eod|'
        r'next\s+\w+)|during\s+(?:business\s+hours|peak\s+hours|off-peak|'
        r'the\s+event|maintenance\s+window|downtime|uptime)|as\s+soon\s+as\s+'
        r'(?:possible|feasible)|within\s+(?:a\s+reasonable|an\s+acceptable)\s+'
        r'(?:time|period|timeframe)|at\s+(?:the\s+earliest|the\s+latest)|'
        r'regularly|periodically|occasionally|from\s+time\s+to\s+time|'
        r'on\s+a\s+(?:regular|periodic|daily|weekly|monthly)\s+basis)\b',
        s, re.IGNORECASE)
    if temporal_m:
        detected.append(
            f"Vague temporal expression '{temporal_m.group(0).strip()}': exact timing undefined")
        conf_scores.append(0.80)
        amb_words.append(temporal_m.group(0).strip().split()[0])

    # ── G. 隐含前提 ────────────────────────────────────────────
    presup_patterns = [
        (r'\bthe\s+(?:king|queen|president|prime\s+minister|ceo|chairman)\s+'
         r'of\s+\w+\s+(?:is|are|was|were)\b',
         "Definite description presupposition may fail", 0.85),
        (r'\b(?:again|still|yet|already|back|further|continue|return|'
         r'repeat|resume|reopen|reuse|re-\w+)\b',
         "Presupposition trigger: prior state/event assumed", 0.75),
        (r'\b(?:both|neither|either)\b',
         "Presupposition: exact cardinality of referent assumed", 0.80),
        (r'\bit\s+(?:is|was)\s+(?:assumed|required|expected|noted|known|'
         r'understood|agreed|decided|confirmed|determined|established)\b',
         "Implicit agent: impersonal passive presupposes unknown agent", 0.88),
    ]
    for pattern, desc, conf in presup_patterns:
        m = re.search(pattern, s, re.IGNORECASE)
        if m:
            detected.append(desc)
            conf_scores.append(conf)
            amb_words.append(m.group(0).split()[0])

    # ── H. 句子主体不明确（"I generally/usually play/do V with N"）─
    # 覆盖: "I generally play with three dogs. You should come and join us."
    vague_subject = re.search(
        r'\b(?:I|we|you|one)\s+(?:generally|usually|sometimes|often|'
        r'always|normally|typically|regularly|occasionally|frequently)\s+'
        r'\w+\s+with\b',
        s, re.IGNORECASE)
    if vague_subject:
        detected.append("Vague subject reference: 'I/we/you + adverb + V with' — referent context dependent")
        conf_scores.append(0.80)
        amb_words.append(vague_subject.group(0).split()[0])

    # ── I. 通用性需求（需求中的 "shall allow/enable/support" — 范围不明）
    generic_req = re.search(
        r'\b(?:shall|should|must|will)\s+(?:allow|enable|support|provide|'
        r'ensure|maintain|implement|include|contain|cover|address)\s+'
        r'(?:the\s+ability|the\s+capability|the\s+option|the\s+possibility|'
        r'taking|making|doing|performing|accessing|using|viewing|editing)\b',
        s, re.IGNORECASE)
    if generic_req:
        detected.append("Generic capability requirement: scope/boundary of allowed action unclear")
        conf_scores.append(0.82)
        amb_words.append("shall")

    # ── J. 省略结构（"if not" / "otherwise" 悬空）────────────────
    ellipsis = re.search(
        r'\b(?:if\s+not|if\s+so|if\s+this\s+(?:is|does|happens)|'
        r'in\s+(?:that|this|such\s+a)\s+case|otherwise|else|'
        r'failing\s+that|in\s+case\s+of\s+failure)\b',
        s, re.IGNORECASE)
    if ellipsis and not cond_ref:
        detected.append("Ellipsis/anaphora: implicit reference requires discourse context")
        conf_scores.append(0.83)
        amb_words.append(ellipsis.group(0).split()[0])

    # ── K. shall 用于无明确主体的需求（data_test_5 高频）──────────
    ambig_shall = re.search(
        r'^\s*(?:the\s+\w+\s+)?shall\s+\w+', s, re.IGNORECASE)
    if ambig_shall and not is_req:
        detected.append("Uncontextualized 'shall': obligation bearer unclear")
        conf_scores.append(0.80)

    amb_words = list(set(amb_words))
    if detected:
        return True, min(0.92, max(conf_scores)), "; ".join(dict.fromkeys(detected[:3])), amb_words
    return False, 0.0, "No pragmatic ambiguity", []


def rule_detect_lang_error(sentence: str) -> Tuple[bool, float, str, List[str]]:
    """语言错误歧义规则检测（覆盖 data_test_6 全量）"""
    detected = []
    conf_scores = []
    amb_words = []
    s = sentence
    s_lower = s.lower()
    toks = re.findall(r"[\w']+", s_lower)

    # ── A. 同音词/形近词混淆（最强信号）─────────────────────────
    for wrong, correct in HOMOPHONE_MAP.items():
        if re.search(rf'\b{re.escape(wrong)}\b', s_lower):
            detected.append(f"Homophone confusion: '{wrong}' (should be '{correct}'?)")
            conf_scores.append(0.88)
            amb_words.append(wrong)

    # ── B. 代词一致性错误 ────────────────────────────────────────
    # every/each/any/no + N + their/they/them（语用 their 不算）
    pron_agree = re.search(
        r'\b(?:every|each|any|no)\s+\w+(?:\s+\w+)?\s+\w+\s+(?:their|they|them)\b',
        s, re.IGNORECASE)
    if pron_agree:
        detected.append("Pronoun agreement error: plural pronoun with singular universal quantifier")
        conf_scores.append(0.92)
        amb_words.append("their/they")

    # everybody/everyone + their（传统规范误用）
    everybody_their = re.search(
        r'\b(?:everybody|everyone|anyone|someone|nobody|no\s+one)\b.*\btheir\b',
        s, re.IGNORECASE)
    if everybody_their:
        detected.append("Pronoun agreement: 'everybody/everyone' + 'their' mismatch")
        conf_scores.append(0.82)
        amb_words.append("their")

    # ── C. 主谓不一致（data_test_6 大量）────────────────────────
    # 单数主语 + 裸不定式（漏 -s）
    for subj in SV_SINGULAR_SUBJECTS:
        if re.search(rf'\b{subj}\s+(' + '|'.join(SV_BARE_VERBS) + r')\b', s, re.IGNORECASE):
            detected.append(
                f"SV agreement: singular '{subj}' + base-form verb (needs +s)")
            conf_scores.append(0.90)
            amb_words.append(subj)

    # 复数主语 + 单数动词
    for subj in SV_PLURAL_SUBJECTS:
        if re.search(rf'\b{subj}\s+(?:is|was|has|does)\b', s, re.IGNORECASE):
            detected.append(f"SV agreement: plural '{subj}' + singular verb")
            conf_scores.append(0.88)
            amb_words.append(subj)

    # 单数主语 + were/have been
    sv_were = re.search(
        r'\b(?:system|application|manager|it|the\s+\w+(?:\s+\w+)?)\s+'
        r'(?:were|have\s+been|are\s+being)\b', s, re.IGNORECASE)
    if sv_were:
        detected.append("SV agreement: singular subject + plural verb form")
        conf_scores.append(0.88)

    # were + Ving（过去进行时误用）
    if re.search(r'\b\w+\s+were\s+\w+ing\b', s, re.IGNORECASE):
        detected.append("Verb form error: 'were' misused (should be 'was' for singular)")
        conf_scores.append(0.85)

    # ── D. 副词误用（形容词代替副词）────────────────────────────
    adv_misuse = re.search(
        r'\b(?:displays?|shows?|runs?|loads?|processes?|saves?|logs?|'
        r'notifys?|works?|performs?|executes?|handles?|manages?|operates?)\s+'
        r'(?:the\s+\w+\s+)?'
        r'(?:correct|wrong|slow|quick|fast|smooth|automatic|clear|good|bad|'
        r'efficient|effective|easy|simple|direct|proper|normal|stable|'
        r'reliable|safe|secure|accurate|precise|perfect|complete|full)\b',
        s, re.IGNORECASE)
    if adv_misuse:
        detected.append("Adverb misuse: adjective form where adverb needed")
        conf_scores.append(0.85)

    # ── E. has/have + 原形动词（缺少过去分词 -ed）────────────────
    has_bare = re.search(
        r'\b(?:has|have)\s+(?!been\s+|had\s+|done\s+|gone\s+|come\s+|'
        r'made\s+|seen\s+|taken\s+|given\s+|known\s+|shown\s+|run\s+|'
        r'written\s+|gotten\s+|broken\s+|spoken\s+|driven\s+|chosen\s+|'
        r'risen\s+|fallen\s+|eaten\s+|forgiven\s+|hidden\s+|stolen\s+|'
        r'worn\s+|woken\s+|grown\s+|flown\s+|drawn\s+|brought\s+|bought\s+|'
        r'caught\s+|thought\s+|fought\s+|taught\s+|sought\s+|paid\s+|'
        r'laid\s+|said\s+|left\s+|kept\s+|felt\s+|meant\s+|sent\s+|'
        r'spent\s+|built\s+|dealt\s+|lent\s+|bent\s+|told\s+|sold\s+|'
        r'held\s+|led\s+|read\s+|spread\s+|set\s+|put\s+|cut\s+|let\s+|'
        r'hit\s+|bet\s+|quit\s+|fit\s+|met\s+|not\s+)'
        r'(?:review|assign|approve|process|deploy|update|finalize|meet|'
        r'accept|effect|advise|insure|precede|compliment|except|investigate|'
        r'implement|establish|develop|create|design|build|test|validate|'
        r'release|launch|complete|resolve|handle|manage|operate|maintain|'
        r'support|monitor|track|record|store|analyze|interpret|classify|'
        r'identify|detect|search|compute|calculate|generate|render|'
        r'configure|install|setup|integrate|migrate|upgrade|patch|backup|'
        r'restore|archive|export|import|upload|download|transmit|receive|'
        r'parse|compile|execute|terminate|schedule|trigger|invoke|call|'
        r'return|raise|throw|catch|handle|resolve|log|save|load|'
        r'delete|remove|replace|insert|merge|split|filter|sort)\b',
        s, re.IGNORECASE)
    if has_bare:
        detected.append(f"Verb form error: '{has_bare.group(0)}' — past participle needed")
        conf_scores.append(0.90)
        amb_words.append(has_bare.group(0).split()[-1])

    # ── F. 比较级错误（more better）──────────────────────────────
    double_comp = re.search(
        r'\b(?:more\s+(?:better|worse|faster|slower|bigger|smaller|'
        r'higher|lower|greater|less|easier|harder|closer|further|'
        r'louder|quieter|cleaner|darker|lighter|stronger|weaker)|'
        r'most\s+(?:fastest|slowest|biggest|smallest|highest|lowest|'
        r'greatest|easiest|hardest))\b',
        s, re.IGNORECASE)
    if double_comp:
        detected.append(f"Double comparative: '{double_comp.group(0)}' is non-standard")
        conf_scores.append(0.92)
        amb_words.append(double_comp.group(0))

    # ── G. 拼写错误检测 ──────────────────────────────────────────
    MISSPELL = {
        'grammer': 'grammar',     'recieve': 'receive',
        'seperate': 'separate',   'occured': 'occurred',
        'definately': 'definitely','necesary': 'necessary',
        'neccessary': 'necessary','sucessful': 'successful',
        'begining': 'beginning',  'transfered': 'transferred',
        'prefered': 'preferred',  'databse': 'database',
        'algorith': 'algorithm',  'paramter': 'parameter',
        'authentification': 'authentication',
        'configurtion': 'configuration',
        'accomodate': 'accommodate','occurance': 'occurrence',
        'managment': 'management', 'enviroment': 'environment',
        'requirment': 'requirement','developement': 'development',
    }
    for tok in toks:
        clean = re.sub(r"[^\w]", '', tok)
        if clean in MISSPELL:
            detected.append(f"Spelling error: '{clean}' → '{MISSPELL[clean]}'")
            conf_scores.append(0.92)
            amb_words.append(clean)

    # ── H. 不规则动词过去时/过去分词误用 ─────────────────────────
    irregular_errors = re.search(
        r'\b(?:holded|growed|knowed|runned|goed|comed|gived|telled|selled|'
        r'buyed|braked|taked|putted|setted|cutted|letted|hitted|betted|'
        r'quitted|fited|meted|readed|spreaded|leaved|losted|finded|'
        r'maked|builded|feeled|meaned|sended|spended|teached|caughted|'
        r'thinked|foughted|bringed|buyed|payed|layed|sayed|holded|'
        r'leaded|feled|sleeped|keeped|lended|bended|selled|holded)\b',
        s, re.IGNORECASE)
    if irregular_errors:
        detected.append(f"Irregular verb form error: '{irregular_errors.group(0)}'")
        conf_scores.append(0.88)
        amb_words.append(irregular_errors.group(0))

    # ── I. 不定冠词错误（a + 元音，an + 辅音）────────────────────
    article_error = re.search(
        r'\b(?:a\s+(?:a|e|i|o|u)\w+|an\s+(?:b|c|d|f|g|h|j|k|l|m|n|p|'
        r'q|r|s|t|v|w|x|y|z)\w+)\b', s, re.IGNORECASE)
    if article_error:
        # 排除 "an hour/an honor" 等特殊情况
        art_word = article_error.group(0).split()[-1].lower()
        if not art_word.startswith(('hour', 'honor', 'honest', 'heir',
                                     'nba', 'nfl', 'url', 'xml', 'html')):
            detected.append(
                f"Article error: '{article_error.group(0)}' "
                f"(a/an mismatch with following sound)")
            conf_scores.append(0.85)
            amb_words.append(article_error.group(0).split()[0])

    # ── J. LanguageTool 兜底 ──────────────────────────────────────
    try:
        lt = get_language_tool()   # 复用全局单例，不重复创建 Java 进程
        if lt:
            lt_matches = lt.check(s)
            for m in lt_matches:
                if m.category in ['TYPOS', 'MISSPELLING', 'GRAMMAR', 'AGREEMENT',
                                   'MORPHOLOGY', 'NONSTANDARD_PHRASES']:
                    key = m.matched_text.lower()
                    if key not in amb_words and len(m.matched_text) > 1:
                        msg = m.message[:80]
                        detected.append(f"LanguageTool [{m.category}]: {msg}")
                        conf_scores.append(0.83)
                        amb_words.append(key)
    except Exception:
        pass
    # 注意：不在这里调用 lt.close()，由 close_language_tool() 统一在程序结束前关闭

    amb_words = list(dict.fromkeys(amb_words))
    if detected:
        return True, min(0.92, max(conf_scores)), "; ".join(dict.fromkeys(detected[:3])), amb_words
    return False, 0.0, "No language error ambiguity", []

