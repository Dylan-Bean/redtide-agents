"""Conservative task scope; explicit scope overrides heuristic routing."""
import re

SCOPES = ("general", "event", "observation", "forecast")

def infer_scope(question, images=(), series=(), requested="auto"):
    if requested != "auto":
        if requested not in SCOPES:
            raise ValueError("invalid task scope")
        return requested
    if re.search(r"预测|预报|未来.{0,8}(天|周)|forecast|predict|tomorrow|明天", question, re.I):
        return "forecast"
    if images or series:
        return "observation"
    if re.search(r"20\d{2}|本次|此次|当地|现场|具体事件|this event|this site|today|yesterday|last night|this morning|昨晚|这次|今日|昨天|今天", question, re.I):
        return "event"
    if re.search(r"为什么|机制|原理|如何形成|一般|通常|what causes|mechanism|why|how (?:can|do|does)|what is", question, re.I):
        return "general"
    return "event"

def scope_instruction(scope):
    return {
        "general": "一般机制解释：优先直接回答。可运用通用科学知识并标注为通用推理；检索证据仅作为支持，不要求现场数据才能解释一般机制。区分可能性与已证实事实。",
        "event": "具体事件诊断：区分已观测事实、检索证据、候选假设和缺失观测；不得将通用知识当作该事件的事实。",
        "observation": "观测解读：只从实际输入推导测量结果；通用知识用于解释。不可从单幅图推断真实浓度、毒性或因果。",
        "forecast": "预测辅助：说明可用观测和可用时间；未有独立验证的预测模型时只给条件情景，不给伪造概率或预警等级。",
    }[scope]
