"""Shopping GUI prompts and the memory shown before each recorded step."""

from .action_utils import normalize_text


# Display names are independent of the IDs assigned by an inference server.
MODEL_REGISTRY = {
    **{f"Qwen3-VL-{size}B-Instruct": "qwen3vl" for size in (2, 4, 8, 32)},
    **{f"GUI-Owl-1.5-{size}B-Instruct": "guiowl15" for size in (2, 4, 8, 32)},
    "InternVL3.5-8B": "generic",
    "UI-TARS-1.5-7B": "uitars",
    "MAI-UI-2B": "maiui",
    "MAI-UI-8B": "maiui",
    "UI-Venus-2-9B": "generic",
    "Qwen3.8-27B": "generic",
    "Gemini-2.5-Pro": "generic",
    "Gemini-3.1-Pro-Preview": "generic",
}


def infer_profile_name(model_name):
    basename = model_name.split("/")[-1]
    if basename in MODEL_REGISTRY:
        return MODEL_REGISTRY[basename]
    name = basename.lower().replace("-", "").replace("_", "")
    if "guiowl" in name:
        return "guiowl15"
    if "qwen3vl" in name:
        return "qwen3vl"
    if "uitars" in name:
        return "uitars"
    if "maiui" in name:
        return "maiui"
    return "generic"


def spatial_model_name(model):
    """Map hosted checkpoint IDs to the names used in the frame table."""
    if model.split("/")[-1].lower() == "ui-tars-1.5-7b":
        return "UI-TARS-1.5-7B"
    return model


UITARS_SYSTEM_PROMPT = """You are a GUI agent. You are given a task, action history, and screenshots. Predict exactly one next action to complete the task.

## Output Format
```
Thought: ...
Action: ...
```

## Action Space
click(point='<point>x y</point>')
long_press(point='<point>x y</point>')
type(content='') # If you want to submit input, put "\\n" at the end.
scroll(point='<point>x y</point>', direction='down or up or right or left')
drag(start_point='<point>x1 y1</point>', end_point='<point>x2 y2</point>')
press_home()
press_back()
press_enter()
finished(content='xxx')

Coordinates are normalized to a 1000x1000 screen. Output one action only.

## User Instruction
{instruction}
"""


TOOL_CALL_SYSTEM_PROMPT = """You are a helpful assistant that can operate a mobile GUI from screenshots.

Return exactly:
<thinking>one short sentence</thinking>
<tool_call>{{"name":"mobile_use","arguments":{{...}}}}</tool_call>
<conclusion>one short sentence</conclusion>

The mobile_use arguments support:
- {{"action":"click","coordinate":[x,y]}}
- {{"action":"long_press","coordinate":[x,y]}}
- {{"action":"swipe","coordinate":[x1,y1],"coordinate2":[x2,y2]}}
- {{"action":"type","text":"..."}}
- {{"action":"system_button","button":"Back|Home|Enter"}}
- {{"action":"terminate","status":"success","text":"..."}}

Coordinates are normalized to a 1000x1000 screen. Output one action only.

Task:
{instruction}
"""


GENERIC_SYSTEM_PROMPT = """You are a mobile GUI agent. Given the task, previous action history, and screenshots, predict exactly one next action.

Use this format:
Thought: ...
Action: ...

Allowed actions:
click(point='<point>x y</point>')
type(content='...')
scroll(point='<point>x y</point>', direction='down or up or right or left')
press_back()
press_home()
press_enter()
finished(content='...')

Coordinates are normalized to a 1000x1000 screen.

Task:
{instruction}
"""


STRICT_ACTION_JSON_SYSTEM_PROMPT = """You are a mobile shopping GUI agent. Given the task, previous action history, and screenshots, predict exactly one next action.

Output only valid JSON in this exact shape:
{{
  "action": {{
    "type": "click|type|scroll|press_back|press_home|press_enter|finished|wait",
    "point": [x, y],
    "text": null,
    "direction": null
  }},
  "reason": "one short sentence"
}}

Use normalized 1000x1000 screen coordinates. Use null for fields that do not apply. Do not output Thought/Action text or markdown.

Task:
{instruction}
"""


STRUCTURED_JSON_SYSTEM_PROMPT = """You are a mobile shopping GUI agent. Given the task, previous action history, and screenshots, predict exactly one next action and record decision-relevant evidence if it is visible.

Output only valid JSON:
{{
  "action": {{
    "type": "click|long_press|type|scroll|press_back|press_home|press_enter|finished|wait",
    "point": [x, y],
    "bbox": null,
    "text": null,
    "direction": null
  }},
  "evidence": [
    {{
      "content": "visible decision-relevant text, such as price/spec/shop type",
      "bbox": [x1, y1, x2, y2],
      "memory_worthy": true
    }}
  ],
  "memory_update": [
    {{
      "content": "fact to remember for later comparison",
      "source_step": null
    }}
  ],
  "reason": "one short sentence"
}}

Coordinates are normalized to a 1000x1000 screen. Output one action only. If there is no decision-relevant evidence, use empty lists for evidence and memory_update.

Task:
{instruction}
"""



def build_system_prompt(profile_name, goal, history_text="", interface="joint"):
    instruction = f"Goal: {goal}".strip()
    if history_text:
        instruction += f"\n\nAction history:\n{history_text}"
    if interface == "joint":
        template = STRUCTURED_JSON_SYSTEM_PROMPT
    elif interface == "action_only":
        template = {
            "uitars": UITARS_SYSTEM_PROMPT,
            "maiui": STRICT_ACTION_JSON_SYSTEM_PROMPT,
            "guiowl15": TOOL_CALL_SYSTEM_PROMPT,
            "qwen3vl": TOOL_CALL_SYSTEM_PROMPT,
        }.get(profile_name, GENERIC_SYSTEM_PROMPT)
    else:
        raise ValueError(f"Unknown interface {interface!r}")
    return template.format(instruction=instruction)


def build_user_prompt(profile_name, interface="joint"):
    if interface == "joint":
        return "Return the next action plus any visible decision-relevant evidence and memory update as JSON."
    if interface != "action_only":
        raise ValueError(f"Unknown interface {interface!r}")
    if profile_name == "maiui":
        return "Return only the next action JSON for the current screenshot."
    if profile_name in {"qwen3vl", "guiowl15"}:
        return "Predict the next mobile_use call for the current screenshot."
    return "Please perform the next action."


def append_memory_context(history_text, notes):
    if not notes:
        return history_text
    lines = ["Agent memory state:"]
    for note in notes:
        step = note.get("source_step")
        prefix = f"- Step {step}: " if step is not None else "- "
        lines.append(prefix + note["content"])
    return "\n\n".join(filter(None, (history_text, "\n".join(lines))))


def trim_memory_content(content):
    text = str(content or "").strip()
    return text if len(text) <= 240 else text[:237] + "..."


def append_note(state, content, source_step, source, max_items):
    text = trim_memory_content(content)
    key = normalize_text(text)
    if not key or any(normalize_text(note["content"]) == key for note in state):
        return
    state.append({"content": text, "source_step": source_step, "source": source})
    if len(state) > max_items:
        del state[:len(state) - max_items]


def update_memory(state, parsed, step_id, max_items=50):
    """Append distinct emitted notes in order and retain the most recent entries."""
    for field, source in (("memory_update", "pred_memory_update"), ("evidence", "pred_evidence")):
        for item in parsed.get(field) or []:
            if field == "evidence" and str(item.get("memory_worthy")).lower() not in {"1", "true", "yes", "y"}:
                continue
            content = item.get("content") or item.get("value") or item.get("text")
            source_step = (item.get("source_step") or step_id) if field == "memory_update" else step_id
            append_note(state, content, source_step, source, max_items)
