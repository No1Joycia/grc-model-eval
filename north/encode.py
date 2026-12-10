"""Instrument North's native template without changing its rendered bytes."""
import copy
import json
import re

from north.common import identity

BRANCH = "{%- elif msg_role_downcased == 'assistant' or msg_role_downcased == 'chatbot' -%}"
END = "{%- elif msg_role_downcased == 'tool' and message.tool_call_id not in tool_ids_seen.value -%}"
HEADER = "<|START_OF_TURN_TOKEN|><|CHATBOT_TOKEN|>"


def normalise(record):
    record = copy.deepcopy(record)
    for message in record["messages"]:
        # North's tool-call branch renders tool_plan/thinking, not content.
        # Preserve the dataset's existing visible tool plan in that native field.
        if (message.get("role") == "assistant" and message.get("tool_calls")
                and message.get("content") and not message.get("tool_plan")
                and not any(message.get(k) for k in ("reasoning", "reasoning_content", "thinking"))):
            message["tool_plan"] = message["content"]
        for call in message.get("tool_calls", []):
            args = call["function"]["arguments"]
            if isinstance(args, str):
                call["function"]["arguments"] = json.loads(args)
    return record


def encode(record, metadata, tokenizer, template):
    record = normalise(record)
    if template.count(BRANCH) != 1 or template.count(END) != 1:
        raise ValueError("Pinned North template branches changed")
    options = dict(tools=record["tools"], add_generation_prompt=False, tokenize=False,
                   reasoning=True, regen_tool_call_ids=True)
    plain = tokenizer.apply_chat_template(record["messages"], chat_template=template, **options)
    marker = "\ue000" + identity(record) + "\ue001"
    if marker in plain:
        raise ValueError("Span marker collision")
    marked = template.replace(BRANCH, BRANCH + "{{- span_marker ~ 'S' ~ loop.index0 ~ span_marker -}}").replace(
        END, "{{- span_marker ~ 'E' ~ span_marker -}}" + END)
    # The end marker executes only inside the assistant branch, irrespective of
    # the following message's role.
    annotated = tokenizer.apply_chat_template(
        record["messages"], chat_template=marked, span_marker=marker, **options)
    parts, spans, position, cursor, opened = [], [], 0, 0, None
    for match in re.finditer(re.escape(marker) + r"(S\d+|E)" + re.escape(marker), annotated):
        part = annotated[cursor:match.start()]
        parts.append(part)
        position += len(part)
        if match.group(1).startswith("S"):
            if opened is not None:
                raise ValueError("Nested assistant span")
            opened = (int(match.group(1)[1:]), position)
        else:
            if opened is None:
                raise ValueError("Unpaired assistant span")
            spans.append((*opened, position))
            opened = None
        cursor = match.end()
    parts.append(annotated[cursor:])
    expected = [i for i, m in enumerate(record["messages"]) if m["role"] == "assistant"]
    if opened or "".join(parts) != plain or [i for i, _, _ in spans] != expected:
        raise ValueError("Assistant spans or rendered native template changed")
    mask = metadata["assistant_loss_mask"]
    if len(mask) != len(record["messages"]):
        raise ValueError("Message loss mask length changed")
    encoded = tokenizer(plain, add_special_tokens=False, return_offsets_mapping=True)
    labels = [-100] * len(encoded["input_ids"])
    for index, start, end in spans:
        if not plain[start:end].startswith(HEADER):
            raise ValueError("Unexpected North assistant header")
        start += len(HEADER)
        positions = [i for i, (left, right) in enumerate(encoded["offset_mapping"])
                     if right > left and left >= start and right <= end]
        if mask[index]:
            if not positions:
                raise ValueError("Positive assistant turn has no targets")
            for i in positions:
                labels[i] = encoded["input_ids"][i]
    if all(value == -100 for value in labels[1:]):
        raise ValueError("No supervised next-token targets")
    return dict(id=record["id"], kind=metadata["kind"], group_id=metadata["group_id"],
                input_ids=encoded["input_ids"], labels=labels, split=metadata["split"])
