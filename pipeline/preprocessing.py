from functools import lru_cache
from pathlib import Path
import os
import shutil
import tempfile
from unittest.mock import patch

RESOURCES = Path(os.environ.get("LMA_NLTK_DATA", Path(__file__).resolve().parents[1] / "resources/nltk_data"))

@lru_cache(maxsize=1)
def model():
    import spacy
    return spacy.load("en_core_web_sm")

@lru_cache(maxsize=1)
def constituency():
    local=RESOURCES / "models/benepar_en3"
    if not all((local/x).is_file() for x in ("config.json","benepar_model.bin")):
        raise FileNotFoundError("Local benepar files unavailable")
    # The historical release stages SentencePiece files at an ASCII path.
    with tempfile.TemporaryDirectory(prefix="lma-benepar-") as tmp:
        staged=Path(tmp)/"model"
        if not str(staged).isascii():
            raise ValueError("An ASCII temporary path is required for local SentencePiece")
        shutil.copytree(local,staged)
        with patch.dict("os.environ",{"HF_HUB_OFFLINE":"1","TRANSFORMERS_OFFLINE":"1","HF_HOME":str(Path(tmp)/"hf")}):
            from benepar.integrations.spacy_plugin import BeneparComponent
            return BeneparComponent(str(staged), disable_tagger=True)

def preprocess(text):
    steps={k:"unavailable" for k in ("tokenize","segment","pos","lemma","constituency")}
    result=dict(text=text, sentences=[], tokens=[], steps=steps, errors={},
                tools=dict(tokenizer="spaCy/en_core_web_sm", constituency="local benepar_en3"))
    try:
        doc=model()(text)
    except Exception as exc:
        result["errors"]["spacy"]=str(exc)
        return result,None
    for t in doc:
        result["tokens"].append(dict(text=t.text,start=t.idx,end=t.idx+len(t.text),
                                     pos=t.pos_ or None,lemma=t.lemma_ or None))
    steps["tokenize"]="ok"
    steps["pos"]="ok" if doc.has_annotation("POS") else "unavailable"
    steps["lemma"]="ok" if doc.has_annotation("LEMMA") else "unavailable"
    try:
        sentences=list(doc.sents)
        result["sentences"]=[dict(text=s.text,start=s.start_char,end=s.end_char,tree=None) for s in sentences]
        steps["segment"]="ok"
    except Exception as exc:
        result["errors"]["segment"]=str(exc)
        return result,doc
    try:
        enriched=constituency()(doc)
        for row,s in zip(result["sentences"],enriched.sents,strict=True):
            row["tree"]=s._.parse_string
        steps["constituency"]="ok"
        doc=enriched
    except Exception as exc:
        result["errors"]["constituency"]=str(exc)
    return result,doc

def configure_nltk():
    import nltk
    if str(RESOURCES) not in nltk.data.path:
        nltk.data.path.insert(0,str(RESOURCES))

