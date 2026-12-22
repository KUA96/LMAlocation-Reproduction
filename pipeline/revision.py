def template(trigger):
    return {"mode":"template","suggestion":f"请明确 [{trigger}] 的具体含义或结构"} if trigger else None

