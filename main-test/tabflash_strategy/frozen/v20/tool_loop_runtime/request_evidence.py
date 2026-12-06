"""Small factual manifests derived from the request actually sent, not role names."""
import base64
from hashlib import sha256
import json
from . import transport

def describe(request, row, context):
    known={a.get('sha256'):a.get('evidence_ref') for a in context.get('_image_attachments',[])}
    original=False;crops=[];unknown=0;fields=set();refs=set();count=0
    for message in request.get('messages',[]):
        content=message.get('content',[])
        chunks=content if isinstance(content,list) else [{'type':'text','text':content}]
        for item in chunks:
            if item.get('type')=='image_url':
                count+=1;url=item.get('image_url',{}).get('url','')
                try:digest=sha256(base64.b64decode(url.split(';base64,',1)[1],validate=True)).hexdigest()
                except (ValueError,IndexError):unknown+=1;continue
                if digest==row.get('image_sha256'):original=True
                elif digest in known:crops.append(known[digest])
                else:unknown+=1
            elif item.get('type')=='text':
                try:data=json.loads(item.get('text',''))
                except (ValueError,TypeError):continue
                if isinstance(data,dict):
                    fields.update(k for k in ('tables','subtables','current_evidence','additional_evidence_pages','candidate','repair_feedback') if k in data)
                    if isinstance(data.get('primary_evidence_ref'),str):refs.add(data['primary_evidence_ref'])
    return {'source':'actual_sent_request','image_count':count,'original_image_attached':original,
            'crop_refs':sorted(set(crops)),'unclassified_image_count':unknown,
            'text_evidence_fields':sorted(fields),'primary_evidence_refs':sorted(refs),
            'meaning':'sent_to_role; does_not_prove_model_inspected_or_understood'}

def history(folder):
    grouped={}
    for path in sorted((folder/'attempts').glob('*.json')):
        a=transport.read_json(path)
        if a.get('stage')=='strategy_maintenance':continue
        evidence=a.get('request_evidence')
        if evidence is None:
            evidence={'source':'legacy_record','image_count':a.get('image_count'),
                      'original_image_attached':'unknown','crop_refs':'unknown',
                      'meaning':'legacy count does not establish image identity'}
        key=(a.get('role'),a.get('stage'),json.dumps(evidence,sort_keys=True))
        if key not in grouped:grouped[key]={'role':a.get('role'),'stage':a.get('stage'),'request_count':0,'evidence':evidence}
        grouped[key]['request_count']+=1
    return list(grouped.values())
