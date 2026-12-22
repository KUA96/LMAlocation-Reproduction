
import json
import os
import re

_TITLES=("INPUT","NLP PREPROCESSING","PATTERN MATCHING","PROMPT CONSTRUCTION",
         "LLM INVOCATION","PARSING","POSTPROCESSING","REVISION")
_FIELDS={
    "lexical":("Ambiguous Token Category","Sense Candidates","Impact on Requirement"),
    "syntactic":("Structural Conflict Node","Structure Explanation"),
    "semantic":("Scope Trigger Category","Readings","Logic Sketch A","Logic Sketch B","Impact on Requirement"),
    "pragmatic":("Contextual Uncertainty Type","Possible Contexts","Interpretation Difference",
                 "Missing Context Information","Reference Term"),
    "syntax":("Syntax Ambiguity Category","Pattern Readings","Grouping/Mapping","Impact on Requirement"),
    "language_error":("Error Category","Observed Issue","Fix Candidates","Impact on Requirement"),
}

def redact(value):
    if isinstance(value,dict):
        return {redact(k):"[REDACTED]" if str(k).casefold().replace("-","_") in
                ("authorization","api_key","openai_api_key","lma_api_key","token","access_token","headers")
                else redact(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)):
        return [redact(x) for x in value]
    if isinstance(value,str):
        secret=os.getenv("LMA_API_KEY")
        if secret:
            value=value.replace(secret,"[REDACTED]")
        value=re.sub(r"(?i)\bauthorization\s*[:=]\s*[^\r\n]+","[REDACTED]",value)
        value=re.sub(r"\bsk-[A-Za-z0-9_-]{12,}","[REDACTED]",value)
        return value
    return value

def display(number,payload,entry,elapsed):
    data=redact(payload)
    total = entry.get("stage_total", 8)
    mechanisms = entry.get("mechanism_stages", ())
    titles = (*_TITLES[:6], *mechanisms, *_TITLES[6:])
    print("="*50+f"\n[Stage {number}/{total}] {titles[number-1]}\n"+"="*50,flush=True)
    def show(label,value):
        text=value if isinstance(value,str) else json.dumps(value,ensure_ascii=False,indent=2)
        print(f"{label}: {text}",flush=True)
    if number==2 and data:
        tokens=data["tokens"]
        show("Tokenization",[{k:t[k] for k in ("text","start","end")} for t in tokens])
        show("Sentence Segmentation",[{k:s[k] for k in ("text","start","end")} for s in data["sentences"]])
        for label,key in (("POS Tagging","pos"),("Lemmatization","lemma")):
            show(label,[[t["text"],t[key]] for t in tokens])
        show("Constituency Parsing",[s["tree"] for s in data["sentences"]])
        show("Tools, step status and errors",{k:data[k] for k in ("tools","steps","errors")})
    elif number==4 and data:
        for label,key in (("Original System Prompt","original_system"),("Original User Prompt (legacy builder)","original_user"),
                          ("Legacy syntactic hints","syntactic_injection"),
                          ("NLP injection","nlp_injection"),("Rule injection","pattern_injection"),
                          ("Final System Prompt","system"),("Final User Prompt","user")):
            show(label,data[key])
    elif number==5:
        show("Request configuration",data["metadata"])
        envelope=data["envelope"] or {}
        choices=envelope.get("choices") or [{}]
        show("Returned model",envelope.get("model"))
        show("Finish Reason",choices[0].get("finish_reason"))
        show("Token Usage",data["usage"])
        show("Raw Response",data["raw"])
        if envelope:
            show("Full response envelope",envelope)
    elif number==6:
        parsed=data.get("parsed") or {}
        fields=parsed.get("parsed",{})
        extracted=parsed.get("candidate_interpretations",{}).get("extracted",[])
        for field in ("Minimal Trigger Span",*_FIELDS[data["category"]],"Reason Analysis"):
            value=fields.get(field)
            if data["category"]=="semantic" and not value and field.startswith("Logic Sketch") and len(extracted)==4:
                value=extracted[1 if field.endswith("A") else 3]
            show(field,value or "[missing]")
        show("Original parser fields",fields)
        show("Raw Response",data["raw"])
    elif titles[number-1] == "MECHANISM ONE":
        show("Mechanism one", data)
    elif titles[number-1] == "MECHANISM TWO":
        show("Mechanism two", data)
    elif titles[number-1] == "MECHANISM THREE":
        show("Mechanism three", data)
    elif number == total - 1:
        show("Postprocessing",data)
        show("Modification","changed" if data["final"]!=data["raw"] else "unchanged")
    else:
        for key,value in (data or {}).items():
            show(key,value)
    show("Status",entry.get("status","ok"))
    if entry.get("error_type"):
        show("Error",redact([entry["error_type"],entry.get("error")]))
    if elapsed is not None:
        show("Elapsed (seconds)",elapsed)

