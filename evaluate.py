"""Reproducible, small synthetic retrieval smoke benchmark (not a general benchmark)."""
import json
from app import demo_chunks
from engine import EvidenceIndex

# Expected passages use stable source substring + page + required phrase in quote.
# Questions were written separately from source text and include natural paraphrases.
CASES = [
 ('How quickly should we notify the engineer on call about a production outage?', 'IT Service Operations.md', 1, '15 minutes'),
 ('How long should the security team keep audit records?', 'IT Service Operations.md', 2, '365 days'),
 ('When can an unopened device be returned?', 'Device Return Policy.md', 1, '14 calendar days'),
 ('Does liquid damage qualify for the device warranty?', 'Device Return Policy.md', 2, 'liquid damage'),
 ('What is needed to reserve a study room?', 'Learning Center Handbook.md', 1, 'identification card'),
 ('How many library books can I borrow?', 'Learning Center Handbook.md', 2, 'four books'),
 ('کالای بازنشده را تا چند روز می‌توان مرجوع کرد؟', 'راهنمای خدمات مشتری.txt', 1, '۱۴ روز'),
 ('آیا آسیب ناشی از ضربه شامل گارانتی می‌شود؟', 'راهنمای خدمات مشتری.txt', 2, 'آسیب ناشی از ضربه'),
 ('مهلت اعلام گزارش اختلال سرویس به مهندس کشیک چیست؟', 'دستورالعمل فناوری اطلاعات.md', 1, '۱۵ دقیقه'),
 ('سوابق حسابرسی چند روز نگهداری می‌شوند؟', 'دستورالعمل فناوری اطلاعات.md', 2, '۳۶۵ روز'),
 ('اگر تکلیف دیر تحویل داده شود نمره چقدر کم می‌شود؟', 'آیین‌نامه مرکز آموزشی.md', 1, 'پنج درصد'),
 ('برای پایان دوره چه چیزهایی لازم است؟', 'آیین‌نامه مرکز آموزشی.md', 2, 'ارائه پروژه'),
]
UNANSWERABLE = ['What is the salary of the CEO?', 'Who won the Olympic marathon?', 'Where is the nearest airport?', 'قیمت بلیت هواپیما به شیراز چیست؟','نام وزیر امور خارجه چیست؟','ساعت حرکت قطار تهران مشهد چیست؟', 'What is the exact phone number of the service desk?', 'How much does a replacement device cost?', 'هزینه تعمیر گارانتی چقدر است؟','شماره تلفن مرکز خدمات چیست؟','برای رزرو اتاق مطالعه چند تومان باید پرداخت کنم؟']

def run():
    index = EvidenceIndex(demo_chunks())
    found = top = 0
    details=[]
    for question, source, page, phrase in CASES:
        result=index.search(question)
        hits=[e['source']==source and e['page']==page and phrase in e['quote'] for e in result['evidence']]
        ok=any(hits); first=bool(hits and hits[0]); found+=ok; top+=first
        details.append({'query':question,'type':'answerable','top_1':first,'recall_4':ok,'citation':result['evidence'][0]['id'] if result['evidence'] else None})
    abstain=0
    for question in UNANSWERABLE:
        result=index.search(question)
        ok=result['status']=='insufficient_evidence';abstain+=ok
        details.append({'query':question,'type':'unanswerable','abstained':ok})
    print(json.dumps({'mode':index.mode,'answerable_count':len(CASES),'top_1':f'{top}/{len(CASES)}','recall_at_4':f'{found}/{len(CASES)}','unanswerable_count':len(UNANSWERABLE),'correct_abstentions':f'{abstain}/{len(UNANSWERABLE)}','cases':details}, ensure_ascii=False, indent=2))

if __name__=='__main__': run()
