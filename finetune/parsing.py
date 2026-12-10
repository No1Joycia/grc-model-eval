"""Conservative native tool-call parsing for a synthetic functionality probe."""
import json
import re


def calls(text, p, tools):
    result = []
    schemas = {t['function']['name']: t['function']['parameters'] for t in tools}
    if p['backend'] == 'north':
        if text.count('<|START_ACTION|>') != text.count('<|END_ACTION|>'):
            raise ValueError('Incomplete North action block')
        ids = set()
        for block in re.findall(r'<\|START_ACTION\|>(.*?)<\|END_ACTION\|>', text, re.S):
            values = json.loads(block)
            if not isinstance(values, list):
                raise ValueError('North action must be a list')
            for value in values:
                if not isinstance(value, dict) or not isinstance(value.get('tool_call_id'), str) or not value['tool_call_id'] or value['tool_call_id'] in ids:
                    raise ValueError('North calls require unique string tool_call_id values')
                ids.add(value['tool_call_id'])
                result.append(dict(name=value.get('tool_name'), arguments=value.get('parameters')))
    elif p['backend'] == 'nanbeige':
        if text.count('<tool_call>') != text.count('</tool_call>'):
            raise ValueError('Incomplete native tool call')
        for block in re.findall(r'<tool_call>(.*?)</tool_call>', text, re.S):
            match = re.fullmatch(r'\s*<function=([\w-]+)>\s*(.*?)\s*</function>\s*', block, re.S)
            if not match:
                raise ValueError('Malformed native Nanbeige function block')
            arguments, cursor = {}, 0
            for parameter in re.finditer(r'<parameter=([\w-]+)>\s*(.*?)\s*</parameter>', match[2], re.S):
                if match[2][cursor:parameter.start()].strip() or parameter[1] in arguments:
                    raise ValueError('Unparsed/duplicate native parameter')
                value = parameter[2]
                schema = schemas.get(match[1], {}).get('properties', {}).get(parameter[1], {})
                types = schema.get('type', [])
                if types != 'string' and 'string' not in types:
                    try:
                        value = json.loads(value)
                    except ValueError:
                        pass
                arguments[parameter[1]] = value
                cursor = parameter.end()
            if match[2][cursor:].strip():
                raise ValueError('Unparsed native parameter text')
            result.append(dict(name=match[1], arguments=arguments))
    elif p['name'].startswith('qwen'):
        if text.count('<tool_call>') != text.count('</tool_call>'):
            raise ValueError('Incomplete native tool call')
        result = [json.loads(block) for block in re.findall(r'<tool_call>(.*?)</tool_call>', text, re.S)]
    else:
        payload = text.replace('<|python_tag|>', '').strip()
        value, end = json.JSONDecoder().raw_decode(payload)
        tail = payload[end:].strip()
        if tail not in ('', '<|eot_id|>', '<|eom_id|>', '<|end_of_text|>'):
            raise ValueError('Unparsed native Llama JSON tail')
        if not isinstance(value, dict):
            raise ValueError('Llama tool call must be a JSON object')
        result = [dict(name=value.get('name'), arguments=value.get('parameters', value.get('arguments')))]
    if not result:
        raise ValueError('No complete native tool call generated')
    from jsonschema import Draft202012Validator
    from jsonschema.exceptions import ValidationError
    for call in result:
        if not isinstance(call, dict) or not isinstance(call.get('name'), str) or call.get('name') not in schemas or not isinstance(call.get('arguments'), dict):
            raise ValueError('Unknown tool or non-object arguments')
        try:
            Draft202012Validator(schemas[call['name']]).validate(call['arguments'])
        except ValidationError as error:
            raise ValueError(error.message) from error
    return result
