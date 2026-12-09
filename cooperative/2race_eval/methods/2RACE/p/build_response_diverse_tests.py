from pathlib import Path
ROOT=Path(__file__).resolve().parent
s=(ROOT/'test_physical_decision.py').read_text('utf-8').replace('physical_decision','response_diverse').replace('PHYSICAL_DECISION','RESPONSE_DIVERSE')
s=s.replace("NAMES=('response_diverse_core.py'", "NAMES=('response_diverse_frontier.py','joint_temporal_cost.py','response_diverse_core.py'")
a=s.index('        # All recipient margins');b=s.index("        ms=S.install('RIAL')",a)
block='''        F=S.core.frontier
        p,obs=traffic_fixture('RIAL','priority');meters.append(p)
        states=[(0,2),(1,2),None,None,None];payload=np.full((5,2),.13,np.float32)
        xs=F.model_inputs('TJ-S',states,payload);before=Counter(p.meter.counts);base=F.query(p,xs)
        fees=Counter(p.meter.counts)-before
        assert fees['response_diverse_frontier_F']==5 and fees['response_diverse_frontier_B']==35
        # Native synthetic finite differences independently check all relative logits.
        for receiver,column in ((0,p.layout.physical),(1,p.layout.physical+2),(2,0)):
            plus=xs[receiver].copy();minus=plus.copy();plus[column]+=.001;minus[column]-=.001
            qp=p.native.get_action_logits(plus).detach().cpu().numpy();qm=p.native.get_action_logits(minus).detach().cpu().numpy()
            anchor=base['anchors'][receiver];d=((qp-qp[anchor])-(qm-qm[anchor]))/.002
            assert np.allclose(d,base['jacobian'][receiver,:,column],atol=.002,rtol=.01)
        checks.append('FULL_JOINT_RELATIVE_JACOBIAN_INDEPENDENT_FINITE_DIFFERENCES')
        signature=[(None,0)]*5
        programs=[dict(distance=d) for d in (.1,.2,.3,.4)]
        signatures=[[(None,1)]+signature[1:],[(None,1)]+signature[1:],signature[:1]+[(None,1)]+signature[2:],signature[:2]+[(None,1)]+signature[3:]]
        preds=[dict(signature=v) for v in signatures]
        assert F.diversify(programs,preds,signature)==[0,2,3]
        assert F.diversify(programs,[dict(signature=signature)]*4,signature)==[]
        checks.append('BEHAVIOR_DUPLICATES_NOT_SPENT_TWICE_STABLE_THREE_BRANCH_CAP')
        from test_joint_temporal import row
        p,obs=custom_fixture();meters.append(p);q=np.stack([p.native.get_action_logits(obs[a]).detach().cpu().numpy() for a in p.agents])
        normal={a:(int(v.argmax())%2,int(v.argmax())//2) for a,v in zip(p.agents,q)}
        first_actions=copy.deepcopy(normal);first_actions[p.agents[0]]=(1,1)
        first=dict(receiver=p.agents[0],point=obs[p.agents[0]].copy(),actions=first_actions)
        rows=[row(0,3,.01),row(1,2,.03),row(1,3,.4),row(2,5,.2),row(3,7,.001,eligible=False),row(2,0,.001)]
        before=Counter(p.meter.counts);model=S.core.predict(p,obs,normal,first,q,7,rows);fees=Counter(p.meter.counts)-before
        assert model['extra_F']==fees['synthetic_F_calls']<=60
        assert model['extra_B']==fees['response_diverse_frontier_B']==35
        assert model['frontier']['programs'] and 2<=len(model['programs'])<=4
        assert all(b[0]['cache_hits']==5 for b in model['branches'][:1])
        for pr,branch in zip(model['programs'],model['branches']):assert branch[0]['states_before']==pr['effect']['states']
        checks.append('OWN_SUCCESSOR_NATIVE_FEEDBACK_AND_REUSED_FIRST_GRAPH_F_B_ACCOUNTING')
        for t in (p.layout.horizon-1,p.layout.horizon-2):
            v=S.core.predict(p,obs,normal,first,q,t,rows)
            assert v['horizon']==p.layout.horizon-t-1 and all(len(b)==v['horizon'] for b in v['branches'])
            if not v['horizon']:assert v['extra_F']==v['extra_B']==0
        checks.append('HORIZON_AND_NO_QUERY_AT_LAST_STEP')
        p.private_state={}
        try:S.core.predict(p,obs,normal,first,q,7,rows)
        except ValueError:pass
        else:raise AssertionError('PRIVATE_DATA_ACCEPTED')
        del p.private_state;checks.append('PRIVATE_STATE_REJECTED')
'''
s=s[:a]+block+s[b:]
p=ROOT/'test_response_diverse.py';assert not p.exists();p.write_text(s,encoding='utf-8')
print('RESPONSE_DIVERSE_TEST_CREATED',flush=True)
