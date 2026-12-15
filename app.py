"""Streamlit replacement for the React demo UI."""
import io
import streamlit as st
import plotly.graph_objects as go
from rules_engine import ClaimInput, assess_claim, PLANS
import config

st.set_page_config(page_title='Health Insurance Claim Assistant', page_icon='🏥', layout='wide')
st.markdown('''<style>.block-container{max-width:1200px;padding-top:2rem} [data-testid="stSidebar"]{background:#eef5fa} [data-testid="stSidebar"] *{color:#17324d} div[data-testid="stMetric"]{border:1px solid #dce5ed;border-radius:12px;padding:14px}</style>''', unsafe_allow_html=True)

def money(n):
    return f'₹{n:,.2f}'

@st.cache_resource
def engine():
    from chat_engine import ChatEngine
    return ChatEngine()

def report(result):
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer
    from reportlab.lib.styles import getSampleStyleSheet
    from xml.sax.saxutils import escape
    buf = io.BytesIO(); styles = getSampleStyleSheet()
    lines = ['Synthetic data only. Preliminary estimate, not insurer approval.',
             f"Total bill: INR {result['total_bill']:,.2f}", f"Estimated payable: INR {result['estimated_payable']:,.2f}"]
    for key in ['denial_reasons','warnings','calculation_steps','missing_documents']:
        if result.get(key): lines += [key.replace('_',' ').title()] + result[key]
    story = [Paragraph('Health Insurance Claim Assessment', styles['Title'])]
    for line in lines:
        story += [Paragraph(escape(line.replace('₹','INR ').replace('→','to').replace('—','-')), styles['BodyText']), Spacer(1,8)]
    SimpleDocTemplate(buf).build(story)
    return buf.getvalue()

def show_result(r, key):
    if r['eligible']: st.success('Potentially eligible — subject to policy verification')
    else: st.error('Not eligible under the supplied details')
    a,b,c = st.columns(3)
    a.metric('Hospital bill',money(r['total_bill'])); b.metric('Estimated payable',money(r['estimated_payable'])); c.metric('Patient share',money(r['total_bill']-r['estimated_payable']))
    if r['eligible'] and r['total_bill'] > 0:
        # Reconcile to the bill, including any policy caps, without changing the rules engine.
        paid = max(0,min(r['total_bill'],r['estimated_payable']))
        fig = go.Figure(go.Pie(labels=['Insurer pays','Patient share'],values=[paid,r['total_bill']-paid],hole=.62,marker_colors=['#0e9f6e','#f59e0b']))
        fig.update_layout(height=280,margin=dict(t=15,b=15,l=15,r=15))
        st.plotly_chart(fig,use_container_width=True,key=f'chart_{key}')
    for reason in r.get('denial_reasons',[]): st.error(reason)
    for warning in r.get('warnings',[]): st.warning(warning)
    with st.expander('Calculation steps',expanded=True):
        for step in r.get('calculation_steps',[]): st.write(step)
    with st.expander('Required documents'):
        for doc in r.get('missing_documents',[]): st.write('• '+doc)
    st.download_button('Download assessment PDF',report(r),file_name='claim-assessment.pdf',mime='application/pdf',key=f'pdf_{key}')

st.title('🏥 Health Insurance Claim Assistant')
st.caption('Health Shield Plus · Azure OpenAI + RAG · MBA Proof of Concept')
st.warning('Synthetic data only. Do not enter real patient information. Estimates are preliminary and do not represent insurer approval.')
with st.sidebar:
    st.header('Health Shield Plus')
    st.caption('Synthetic Insurance Co.')
    for name,p in PLANS.items():
        st.markdown(f"**{name.title()}** — {money(p['sum_insured'])} cover · {p['copay_pct']:.0%} co-pay")
    st.divider()
    st.caption('Local FAISS vector store · Python rules engine')
    if st.button('Clear chat',use_container_width=True):
        st.session_state.messages=[]

chat, assessment, comparison = st.tabs(['AI Assistant','Quick Claim Assessment','Compare Plans'])
with comparison:
    st.subheader('Plan comparison')
    premiums=[8500,14000,25000,45000]
    rows={}
    for (name,p),premium in zip(PLANS.items(),premiums):
        rows[name.title()]={'Sum insured':money(p['sum_insured']),'Room rent/day':money(p['room_rent_limit']) if p['room_rent_limit'] else 'No limit','ICU/day':money(p['icu_limit']) if p['icu_limit'] else 'No limit','Co-payment':f"{p['copay_pct']:.0%}",'Deductible':money(p['deductible']),'Cataract limit':money(p['cataract_limit']) if p['cataract_limit'] else 'No limit','Maternity':'₹75,000 / ₹1,25,000' if p['maternity'] else 'Not covered','Ambulance':'₹2,500 + Air' if name=='diamond' else money(p['ambulance_limit']),'Annual premium':money(premium)}
    import pandas as pd
    st.table(pd.DataFrame(rows))
with assessment:
    st.subheader('Quick claim assessment')
    with st.form('claim'):
        a,b=st.columns(2)
        with a:
            plan=st.selectbox('Insurance plan',list(PLANS),index=1,format_func=str.title)
            bill=st.number_input('Total hospital bill (₹)',min_value=0.0,step=1000.0)
            room=st.number_input('Room rent / day (₹)',min_value=0.0,step=500.0)
            start=st.date_input('Policy start date',value=None)
            emergency=st.checkbox('Emergency admission')
        with b:
            treatment=st.selectbox('Treatment type',['General / Other','Cataract Surgery','Joint Replacement','Maternity — Normal Delivery','Maternity — C-Section','Dialysis (Day Care)','Appendectomy','Chemotherapy (Day Care)'])
            non=st.number_input('Non-admissible charges (₹)',min_value=0.0,step=500.0)
            days=st.number_input('Days hospitalised',min_value=0,step=1)
            claim_date=st.date_input('Claim / admission date',value=None)
            pre=st.checkbox('Pre-existing condition')
        submitted=st.form_submit_button('Assess claim',type='primary')
    if submitted:
        st.session_state.pop('assessment_result',None)
        if bill<=0 or non>bill: st.error('Enter a positive bill and non-admissible charges no greater than the bill.')
        elif not start or not claim_date or claim_date<start: st.error('Enter both policy and claim dates in chronological order to check waiting periods.')
        else:
            inp=ClaimInput(plan=plan,total_bill=bill,non_admissible=non,actual_room_rent_per_day=room,days_hospitalised=days,is_emergency=emergency,has_pre_existing=pre,is_day_care='Day Care' in treatment,is_cataract=treatment.startswith('Cataract'),is_maternity=treatment.startswith('Maternity'),maternity_type='c_section' if 'C-Section' in treatment else 'normal',is_specific_disease=treatment in ['Cataract Surgery','Joint Replacement'],treatment_description=treatment,policy_start_date=start.isoformat(),claim_date=claim_date.isoformat())
            st.session_state.assessment_result=assess_claim(inp).to_dict()
    if 'assessment_result' in st.session_state: show_result(st.session_state.assessment_result,'form')
with chat:
    st.subheader('Ask your insurance assistant')
    if 'messages' not in st.session_state: st.session_state.messages=[]
    ready=bool(config.AZURE_OPENAI_API_KEY and config.AZURE_OPENAI_ENDPOINT)
    if not ready: st.info('Configure Azure credentials in .env to enable AI chat. Claim assessment and plan comparison work without Azure.')
    examples=['What documents do I need for reimbursement?','What is the waiting period for pre-existing diseases?','Compare Gold and Platinum plans.']
    cols=st.columns(3); selected=None
    for i,q in enumerate(examples):
        if cols[i].button(q,key=f'example{i}',disabled=not ready,use_container_width=True): selected=q
    for i,msg in enumerate(st.session_state.messages):
        with st.chat_message(msg['role']):
            st.markdown(msg['content'])
            if msg.get('result'): show_result(msg['result'],f'chat{i}')
    typed=st.chat_input('Ask about your insurance claim...',disabled=not ready)
    prompt=typed or selected
    if prompt:
        history=[{k:m[k] for k in ('role','content')} for m in st.session_state.messages][-10:]
        st.session_state.messages.append({'role':'user','content':prompt})
        with st.chat_message('user'): st.markdown(prompt)
        with st.chat_message('assistant'):
            result={}; text=''
            def tokens():
                for kind,data in engine().stream_answer(prompt,history):
                    if kind=='token': yield data
                    elif kind=='done': result['value']=data
            try:
                text=st.write_stream(tokens())
                st.session_state.messages.append({'role':'assistant','content':text,'result':result.get('value')})
                if result.get('value'): show_result(result['value'],f'chat{len(st.session_state.messages)-1}')
            except Exception:
                st.error('Unable to complete the AI request. Check Azure configuration, network access and vector index compatibility.')
