"""Native-template assistant spans; full-render equality is a hard invariant."""
import copy
import re

from .common import identity


def encode(record, meta, tokenizer, profile, template):
    from jinja2 import nodes
    from jinja2.visitor import NodeTransformer
    from transformers.utils.chat_template_utils import _compile_jinja_template
    record = copy.deepcopy(record)
    if profile['backend'] == 'north':
        for message in record['messages']:
            if message['role'] == 'assistant' and message.get('tool_calls') and message.get('content') and not any(message.get(k) for k in ('tool_plan', 'reasoning', 'reasoning_content', 'thinking')):
                message['tool_plan'] = message['content']
    options = dict(profile['template_options'], tools=record['tools'], add_generation_prompt=False, tokenize=False)
    messages = record['messages']
    plain = tokenizer.apply_chat_template(messages, chat_template=template, **options)
    marker = '\ue000' + identity(record) + '\ue001'
    if marker in plain:
        raise ValueError('Span marker collision')
    indices = {id(message): i for i, message in enumerate(messages)}
    def mark(message, tag):
        if message.get('role') != 'assistant':
            return ''
        if id(message) not in indices:
            raise ValueError('Template copies/transforms messages; adapter needs review')
        return marker + tag + str(indices[id(message)]) + marker
    compiled = _compile_jinja_template(template)
    environment = compiled.environment
    class Instrument(NodeTransformer):
        loops = 0
        def visit_For(self, node, *args, **kwargs):
            self.generic_visit(node, *args, **kwargs)
            # All five pinned templates iterate native messages (Llama slices its
            # system message first). Preparatory empty spans are ignored below.
            if isinstance(node.target, nodes.Name) and isinstance(node.iter, nodes.Name) and node.iter.name == 'messages':
                self.loops += 1
                def call(tag):
                    return nodes.Output([nodes.Call(nodes.Name('_ft_mark', 'load'),
                        [nodes.Name(node.target.name, 'load'), nodes.Const(tag)], [], None, None)])
                node.body = [call('S'), *node.body, call('E')]
            return node
    transform = Instrument()
    tree = transform.visit(environment.parse(template))
    if not transform.loops:
        raise ValueError('Native message loop unsupported; add a reviewed serializer')
    instrumented = environment.template_class.from_code(environment, environment.compile(tree), environment.globals, None)
    kwargs = dict(tokenizer.special_tokens_map)
    kwargs.update(options)
    kwargs.pop('tokenize')
    if profile['backend'] in ('north', 'nanbeige'):
        # These templates also group tool turns using mutable Jinja namespaces;
        # branch instrumentation is the audited serializer for those families.
        if profile['backend'] == 'north':
            branch = "{%- elif msg_role_downcased == 'assistant' or msg_role_downcased == 'chatbot' -%}"
            end = "{%- elif msg_role_downcased == 'tool' and message.tool_call_id not in tool_ids_seen.value -%}"
        else:
            branch = '{%- elif message.get(\'role\', \'\') == "assistant" %}'
            end = '{%- elif message.get(\'role\', \'\') == "tool" %}'
        if template.count(branch) != 1 or template.count(end) != 1:
            raise ValueError('Pinned assistant branches changed')
        marked = template.replace(branch, branch + "{{- span_marker ~ 'S' ~ loop.index0 ~ span_marker -}}").replace(
            end, "{{- span_marker ~ 'E' ~ loop.index0 ~ span_marker -}}" + end)
        annotated = tokenizer.apply_chat_template(messages, chat_template=marked, span_marker=marker, **options)
    else:
        annotated = instrumented.render(messages=messages, _ft_mark=mark, **kwargs)
    parts, spans, opened, cursor, position = [], [], None, 0, 0
    for match in re.finditer(re.escape(marker) + r'([SE])(\d+)' + re.escape(marker), annotated):
        part = annotated[cursor:match.start()]
        parts.append(part)
        position += len(part)
        tag, index = match.group(1), int(match.group(2))
        if tag == 'S':
            if opened is not None:
                raise ValueError('Nested native message span')
            opened = index, position
        else:
            if opened is None or index != opened[0]:
                raise ValueError('Unpaired native message span')
            if position > opened[1]:
                spans.append((index, opened[1], position))
            opened = None
        cursor = match.end()
    parts.append(annotated[cursor:])
    if opened or ''.join(parts) != plain or [i for i, _, _ in spans] != [i for i, m in enumerate(messages) if m['role'] == 'assistant']:
        raise ValueError('Native template render or assistant span coverage changed')
    encoded = tokenizer(plain, add_special_tokens=False, return_offsets_mapping=True)
    labels = [-100] * len(encoded['input_ids'])
    for index, start, end in spans:
        # Some native loops emit a newline before the assistant header.
        prefix = plain[start:end]
        stripped = prefix.lstrip('\n')
        if not stripped.startswith(profile['header']):
            raise ValueError('Unexpected native assistant header')
        start += len(prefix) - len(stripped) + len(profile['header'])
        if meta['assistant_loss_mask'][index]:
            positions = [n for n, (a, b) in enumerate(encoded['offset_mapping']) if b > a and a >= start and b <= end]
            if not positions:
                raise ValueError('Positive assistant has no tokens')
            for n in positions:
                labels[n] = encoded['input_ids'][n]
    if not any(x != -100 for x in labels[1:]):
        raise ValueError('No supervised next-token targets')
    return dict(id=record['id'], kind=meta['kind'], group_id=meta['group_id'], split=meta['split'],
                input_ids=encoded['input_ids'], labels=labels)
