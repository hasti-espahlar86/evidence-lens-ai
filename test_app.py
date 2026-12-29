import io
import unittest
from fastapi.testclient import TestClient
from pypdf import PdfWriter
from app import app, demo_chunks
from engine import EvidenceIndex, parse_document, segment_pages, tokens

class EvidenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client=TestClient(app)
        cls.index=EvidenceIndex(demo_chunks())
    def test_exact_quote_and_citations(self):
        r=self.index.search('How long are audit records retained?')
        self.assertEqual(r['status'],'supported')
        self.assertIn('365 days',r['answer'])
        self.assertTrue(all(any(c.text==e['quote'] and c.id==e['id'] for c in self.index.chunks) for e in r['evidence']))
    def test_persian_normalization(self):
        self.assertEqual(tokens('نگهداري كد ورود'),tokens('نگهداری کد ورود'))
        r=self.index.search('مدت اعتبار كد ورود موقت چقدر است؟')
        self.assertIn('۱۰ دقیقه',r['answer'])
        self.assertEqual(r['evidence'][0]['page'],1)
    def test_unrelated_abstains(self):
        self.assertEqual(self.index.search('Who won the Olympic marathon?')['status'],'insufficient_evidence')
    def test_nearby_but_missing_value(self):
        for q in ['How much does a replacement device cost?','شماره تلفن مرکز خدمات چیست؟']:
            self.assertEqual(self.index.search(q)['status'],'insufficient_evidence')
    def test_text_source_preserved(self):
        c=parse_document('policy.txt','A renewal is valid for 21 days.\n\nSecond policy line.'.encode())
        self.assertEqual(c[0].text,'A renewal is valid for 21 days.')
        self.assertEqual(c[1].number,2)
    def test_pdf_validation(self):
        with self.assertRaises(ValueError):parse_document('fake.pdf',b'no pdf')
        writer=PdfWriter();writer.add_blank_page(width=100,height=100);buf=io.BytesIO();writer.write(buf)
        with self.assertRaisesRegex(ValueError,'No searchable text'):parse_document('scanned.pdf',buf.getvalue())
    def test_upload_and_isolation(self):
        u=self.client.post('/api/workspaces',files=[('files',('sample.txt',b'Ceramics workshop bookings close at noon.','text/plain'))]);self.assertEqual(u.status_code,200)
        key=u.json()['workspace_id']
        r=self.client.post('/api/query',json={'workspace_id':key,'question':'When do ceramics workshop bookings close?'})
        self.assertEqual(r.json()['status'],'supported');self.assertIn('noon',r.json()['answer']);self.assertEqual(r.json()['evidence'][0]['source'],'sample.txt')
        r=self.client.post('/api/query',json={'workspace_id':'not-a-valid-key','question':'Ceramics workshop'})
        self.assertEqual(r.status_code,404)
        self.client.delete('/api/workspaces/'+key)
        self.assertEqual(self.client.post('/api/query',json={'workspace_id':key,'question':'Ceramics workshop'}).status_code,404)
    def test_demo_endpoint(self):
        x=self.client.post('/api/demo');self.assertEqual(x.status_code,200);self.assertEqual(x.json()['sources'],6)
        self.assertEqual(x.json()['chunks'],24)
        self.assertEqual(self.client.post('/api/query',json={'workspace_id':x.json()['workspace_id'],'question':'How many library books can I borrow?'}).json()['status'],'supported')
    def test_reject_duplicate_and_unknown_formats(self):
        files=[('files',('a.txt',b'test sample','text/plain')),('files',('a.txt',b'test sample','text/plain'))]
        self.assertEqual(self.client.post('/api/workspaces',files=files).status_code,400)
        self.assertEqual(self.client.post('/api/workspaces',files=[('files',('x.exe',b'hello','application/octet-stream'))]).status_code,400)
    def test_home_security_headers(self):
        r=self.client.get('/');self.assertEqual(r.status_code,200);self.assertIn('EvidenceLens',r.text);self.assertEqual(r.headers['x-content-type-options'],'nosniff')

class AuditTests(unittest.TestCase):
    def setUp(self):
        self.client=TestClient(app)
    def audit_files(self,files):
        u=self.client.post('/api/workspaces',files=[('files',(name,content.encode(),'text/plain')) for name,content in files])
        self.assertEqual(u.status_code,200)
        return u.json()['workspace_id'],self.client.post('/api/audit',json={'workspace_id':u.json()['workspace_id']}).json()
    def test_audit_demo(self):
        key=self.client.post('/api/audit-demo').json()['workspace_id']
        result=self.client.post('/api/audit',json={'workspace_id':key}).json()
        self.assertEqual(result['summary']['documents'],4)
        self.assertEqual(result['summary']['line_checks'],5)
        self.assertEqual(result['summary']['flags'],4)
        self.assertTrue({'duplicate_invoice_id','field_mismatch','line_arithmetic'}<=set(x['type'] for x in result['flags']))
        self.assertTrue(all(x['evidence'] and all(e['quote'] and e['page']==1 for e in x['evidence']) for x in result['flags']))
        fa=next(d for d in result['documents'] if d['source'].startswith('04-'))
        self.assertEqual(fa['fields']['total'][0]['amount'],'2000000')
        self.assertEqual(fa['lines'][0]['status'],'match')
    def test_no_invented_metadata(self):
        _,r=self.audit_files([('notes.txt','The price might change. This is not an invoice.')])
        self.assertEqual(r['summary']['fields'],0)
        self.assertEqual(r['flags'],[])
        self.assertEqual(r['documents'][0]['fields']['total'],[])
    def test_exact_decimal_and_missing_currency(self):
        _,r=self.audit_files([('i.txt','Invoice ID: I-44\nTotal: 7\nLine 1: widgets; Qty: 3; Unit price: 0.1 USD; Line total: 0.3 USD')])
        self.assertEqual(r['documents'][0]['lines'][0]['status'],'match')
        self.assertEqual(r['documents'][0]['fields']['total'],[])
        self.assertEqual(r['flags'],[])
    def test_persian_conflict_and_session_isolation(self):
        first='شماره فاکتور: A-۱۱\nجمع کل: ۱۰۰۰ تومان'
        second='شماره فاکتور: A-۱۱\nجمع کل: ۲۰۰۰ تومان'
        one,r=self.audit_files([('الف.txt',first),('ب.txt',second)])
        self.assertEqual({f['type'] for f in r['flags']},{'duplicate_invoice_id','field_mismatch'})
        two,r2=self.audit_files([('ج.txt','شماره فاکتور: A-۱۱\nجمع کل: ۳۰۰۰ تومان')])
        self.assertEqual(r2['summary']['documents'],1)
        self.assertEqual(r2['flags'],[])
        self.assertNotEqual(one,two)
        self.assertEqual(self.client.post('/api/audit',json={'workspace_id':'not-a-valid-key'}).status_code,404)
        self.client.delete('/api/workspaces/'+one)
        self.assertEqual(self.client.post('/api/audit',json={'workspace_id':one}).status_code,404)
    def test_unrelated_ids_not_compared(self):
        _,r=self.audit_files([('a.txt','Invoice ID: A-1\nTotal: 100 USD'),('b.txt','Invoice ID: B-2\nTotal: 200 USD')])
        self.assertEqual(r['flags'],[])
    def test_ambiguous_values_flagged_not_used(self):
        _,r=self.audit_files([('a.txt','Invoice ID: A-1\nTotal: 100 USD\nTotal: 200 USD')])
        self.assertEqual(r['flags'][0]['type'],'ambiguous_field')

if __name__=='__main__':unittest.main()
