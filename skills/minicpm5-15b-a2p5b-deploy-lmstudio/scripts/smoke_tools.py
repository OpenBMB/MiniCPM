# Standard-library LM Studio tool-call integration fixtures; writes request/response evidence.
import argparse,json,pathlib,time,urllib.request,urllib.error
parser=argparse.ArgumentParser();parser.add_argument('--out',required=True);parser.add_argument('--model',default='MiniCPM5-15B-A2.5B');parser.add_argument('--url',default='http://127.0.0.1:1234/v1');args=parser.parse_args();out=pathlib.Path(args.out);out.mkdir(parents=True,exist_ok=True)
ADD={'type':'function','function':{'name':'add','description':'Add two integers.','parameters':{'type':'object','properties':{'a':{'type':'integer'},'b':{'type':'integer'}},'required':['a','b'],'additionalProperties':False}}}
ECHO={'type':'function','function':{'name':'record','description':'Record the exact supplied structured values.','parameters':{'type':'object','properties':{'label':{'type':'string'},'enabled':{'type':'boolean'},'values':{'type':'array','items':{'type':'integer'}},'meta':{'type':'object','properties':{'city':{'type':'string'}},'required':['city']}},'required':['label','enabled','values','meta'],'additionalProperties':False}}}
checks=[]
def request(name,body,stream=False):
 b={'model':args.model,'temperature':0,'max_tokens':512,**body,'stream':stream};start=time.monotonic()
 req=urllib.request.Request(args.url+'/chat/completions',data=json.dumps(b).encode(),headers={'Content-Type':'application/json'})
 try:
  with urllib.request.urlopen(req,timeout=240) as response:raw=response.read().decode()
 except urllib.error.HTTPError as e:raw=e.read().decode();(out/(name+'-error.txt')).write_text(raw);raise
 elapsed=time.monotonic()-start
 if not stream:r=json.loads(raw)
 else:
  (out/(name+'.sse')).write_text(raw);assert 'data: [DONE]' in raw;calls={};text='';reasoning='';finish=None
  for line in raw.splitlines():
   if not line.startswith('data: ') or line=='data: [DONE]':continue
   event=json.loads(line[6:])
   for ch in event.get('choices',[]):
    d=ch.get('delta',{});text+=d.get('content') or '';reasoning+=d.get('reasoning_content') or '';finish=ch.get('finish_reason') or finish
    for c in d.get('tool_calls',[]):
     v=calls.setdefault(c['index'],{'id':'','type':'function','function':{'name':'','arguments':''}})
     if c.get('id'):v['id']=c['id']
     if c.get('function',{}).get('name'):v['function']['name']+=c['function']['name']
     v['function']['arguments']+=c.get('function',{}).get('arguments') or ''
  r={'choices':[{'message':{'role':'assistant','content':text,'reasoning_content':reasoning,'tool_calls':[calls[k] for k in sorted(calls)]},'finish_reason':finish}]}
 (out/(name+'.json')).write_text(json.dumps({'request':b,'response':r,'elapsed_seconds':elapsed},ensure_ascii=False,indent=2));return r

def validate_call(name,r,tool,expected):
 c=r['choices'][0];assert c['finish_reason']=='tool_calls',c
 calls=c['message'].get('tool_calls');assert len(calls)==1,c
 call=calls[0];assert call['id'] and call['function']['name']==tool,call
 got=json.loads(call['function']['arguments']);assert got==expected,(got,expected)
 checks.append({'name':name,'passed':True,'arguments':got});return call,c['message']
for mode in ['required','auto','stream']:
 messages=[{'role':'user','content':'Use the add tool with a=17 and b=25. Do not calculate the answer yourself.'}]
 body={'messages':messages,'tools':[ADD],'tool_choice':'auto' if mode=='auto' else 'required'}
 r=request('add-'+mode,body,stream=mode=='stream');call,msg=validate_call('add-'+mode,r,'add',{'a':17,'b':25})
 follow=messages+[msg,{'role':'tool','tool_call_id':call['id'],'content':'42'},{'role':'user','content':'Return only the result reported by the tool.'}]
 r=request('return-'+mode,{'messages':follow,'tools':[ADD],'tool_choice':'none'},stream=mode=='stream')
 c=r['choices'][0];assert c['finish_reason']=='stop' and c['message']['content'].strip()=='42',c
 checks.append({'name':'return-'+mode,'passed':True,'content':c['message']['content']})
 print(mode,'call + return passed',flush=True)
expected={'label':'alpha','enabled':True,'values':[1,2,3],'meta':{'city':'Beijing'}}
r=request('schema-types',{'messages':[{'role':'user','content':'Call record exactly once with label="alpha", enabled=true, values=[1,2,3], meta={"city":"Beijing"}.'}],'tools':[ECHO],'tool_choice':'required'})
validate_call('schema-types',r,'record',expected)
(out/'summary.json').write_text(json.dumps({'status':'passed','checks':checks},ensure_ascii=False,indent=2));print('PASS',len(checks),flush=True)
