"""Conservative bilingual audit of explicitly labelled facts, never inferred values."""
from collections import defaultdict
from decimal import Decimal, InvalidOperation
import re
from engine import clean

LABELS = {
    'invoice_id': r'invoice (?:id|no\.?|number)|شماره فاکتور|شناسه فاکتور',
    'contract_id': r'contract (?:id|no\.?|number)|شماره قرارداد|شناسه قرارداد',
    'seller': r'seller|supplier|vendor|فروشنده|تامین کننده',
    'buyer': r'buyer|customer|client|خریدار|مشتری',
    'date': r'(?:invoice|contract|issue) date|date|تاریخ(?: صدور| قرارداد| فاکتور)?',
    'due_date': r'(?:payment )?due date|تاریخ سررسید|سررسید',
    'total': r'(?:invoice |grand )?total|amount due|جمع کل|مبلغ کل|مبلغ قابل پرداخت',
    'contract_value': r'contract (?:value|amount)|مبلغ قرارداد',
    'subtotal': r'subtotal|جمع اقلام',
}
ALIASES = re.compile(r'^\s*('+'|'.join(f'(?:{v})' for v in LABELS.values())+r')\s*[:：]\s*(.+?)\s*$')
MONEY = re.compile(r'^\s*([0-9]+(?:[,٬][0-9]{3})*(?:[.٫][0-9]{1,6})?)\s*(usd|eur|gbp|irr|irt|toman|rial|تومان|ریال|دلار|یورو)\s*$')
LINE = re.compile(r'^(?:line|ردیف)\s+\d+\s*:\s*(.*?)\s*;\s*(?:qty|quantity|تعداد)\s*[:=]\s*(\d+(?:\.\d+)?)\s*;\s*(?:unit price|قیمت واحد)\s*[:=]\s*([^;]+);\s*(?:line total|جمع ردیف)\s*[:=]\s*(.+)$')
CURRENCY = {'تومان':'IRT','toman':'IRT','ریال':'IRR','rial':'IRR','دلار':'USD','یورو':'EUR'}

def money(value):
    m=MONEY.fullmatch(clean(value))
    if not m:return None
    try:
        n=Decimal(m[1].replace(',','').replace('٬','').replace('٫','.'))
        if n<0 or n>Decimal('1000000000000000'):return None
        return n,CURRENCY.get(m[2],m[2].upper())
    except InvalidOperation:return None

def citation(c, line):
    return {'source':c.source,'page':c.page,'chunk':c.number,'id':c.id,'quote':line}

def audit(chunks):
    documents={}
    flags=[]
    def flag(kind, message, refs):
        flags.append({'type':kind,'message':message,'evidence':refs})
    for c in chunks:
        doc=documents.setdefault(c.source,{'source':c.source,'fields':defaultdict(list),'lines':[]})
        for original in c.text.splitlines():
            raw=original.strip()
            normalized=clean(raw)
            m=ALIASES.fullmatch(normalized)
            if m:
                name=next(k for k,v in LABELS.items() if re.fullmatch(v,m[1]))
                value=raw.split(':',1)[-1].strip() if ':' in raw else raw.split('：',1)[-1].strip()
                item={'value':value,'evidence':citation(c,raw)}
                if name in ('total','contract_value','subtotal'):
                    amount=money(value)
                    if amount is None:continue
                    item.update(amount=str(amount[0]),currency=amount[1])
                elif name.endswith('_id') and not re.fullmatch(r'[\w-]{2,64}',clean(value)):continue
                elif name in ('date','due_date') and not re.fullmatch(r'\d{4}[-/]\d{1,2}[-/]\d{1,2}',clean(value)):continue
                elif len(value)>180:continue
                if not any(x['value']==value for x in doc['fields'][name]):doc['fields'][name].append(item)
            line=LINE.fullmatch(normalized)
            if line:
                unit, total=money(line[3]),money(line[4])
                if unit is None or total is None or unit[1]!=total[1]:continue
                qty=Decimal(line[2])
                if qty>Decimal('1000000000'):continue
                expected=qty*unit[0]
                ref=citation(c,raw)
                doc['lines'].append({'item':line[1],'quantity':str(qty),'unit_price':str(unit[0]),'stated_total':str(total[0]),'expected_total':str(expected),'currency':unit[1],'status':'match' if expected==total[0] else 'mismatch','evidence':ref})
                if expected!=total[0]:flag('line_arithmetic',f'{c.source}: quantity × unit price is {expected} {unit[1]}, not {total[0]} {unit[1]}.',[ref])
    def unique(doc,key):
        x=doc['fields'].get(key,[])
        return x[0] if len(x)==1 else None
    def equal(a,b):
        if 'amount' in a and 'amount' in b:
            return Decimal(a['amount'])==Decimal(b['amount']) and a['currency']==b['currency']
        return clean(a['value'])==clean(b['value'])
    for doc in documents.values():
        for key,items in doc['fields'].items():
            if len(items)>1 and any(not equal(items[0],x) for x in items[1:]):
                flag('ambiguous_field',f"{doc['source']}: multiple different values for {key.replace('_',' ')}.",[x['evidence'] for x in items])
    docs=list(documents.values())
    for i,a in enumerate(docs):
        for b in docs[i+1:]:
            ai,bi=unique(a,'invoice_id'),unique(b,'invoice_id')
            ac,bc=unique(a,'contract_id'),unique(b,'contract_id')
            same_invoice=ai and bi and equal(ai,bi)
            same_contract=ac and bc and equal(ac,bc)
            if same_invoice:
                flag('duplicate_invoice_id',f"{a['source']} and {b['source']}: same invoice ID {ai['value']}; review duplicate copies.",[ai['evidence'],bi['evidence']])
            for key in (('seller','buyer','total','date','due_date') if same_invoice else (('seller','buyer','contract_value') if same_contract else ())):
                av,bv=unique(a,key),unique(b,key)
                if av and bv and not equal(av,bv):
                    # Dates may use different calendars, and different currencies require conversion.
                    if key in ('date','due_date'):continue
                    flag('field_mismatch',f"{a['source']} vs {b['source']}: {key.replace('_',' ')} values differ.",[av['evidence'],bv['evidence']])
    for doc in docs:
        for key in LABELS:doc['fields'].setdefault(key,[])
        doc['fields']=dict(doc['fields'])
    return {'documents':docs,'flags':flags,'summary':{'documents':len(docs),'fields':sum(len(v) for d in docs for v in d['fields'].values()),'line_checks':sum(len(d['lines']) for d in docs),'flags':len(flags)},'note':'Only explicit, labelled values and exact quantity × unit-price checks. Missing/ambiguous fields are not inferred. Flags are review signals, not proof of fraud. No tax, exchange-rate, legal or OCR interpretation.'}
