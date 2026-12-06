"""One conservative representation repair shared by delivery and supplemental scoring."""
import ast
import json
import re
from .wire_json import DECODER, _object_spans


def normalize_structured_text(text):
    if not isinstance(text,str) or not re.match(r'^\s*(?:\[\s*)?\{\\"',text):
        return text,[]
    try:
        decoded=json.loads('"'+text.replace('\n',r'\n')+'"')
        spans=list(_object_spans(decoded))
        if not spans:return text,[]
        end=0
        for start,stop in spans:
            if decoded[end:start].strip(' \r\n\t;,'):return text,[]
            raw=decoded[start:stop]
            try:DECODER.decode(raw)
            except ValueError:
                tree=ast.parse(raw,mode='eval')
                for node in ast.walk(tree):
                    if isinstance(node,ast.Dict):
                        keys=[ast.literal_eval(k) for k in node.keys]
                        if len(keys)!=len(set(keys)):raise ValueError('duplicate keys')
                ast.literal_eval(tree)
            end=stop
        if decoded[end:].strip():return text,[]
        return decoded,['decode_one_extra_structured_escape_layer']
    except (ValueError,SyntaxError,TypeError):
        return text,[]
