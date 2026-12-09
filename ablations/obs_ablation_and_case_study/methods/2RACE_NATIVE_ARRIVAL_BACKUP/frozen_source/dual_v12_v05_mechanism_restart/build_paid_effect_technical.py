import ast
from pathlib import Path
ROOT=Path(__file__).resolve().parent
def main():
    dest=ROOT/'check_paid_effect_program.py';assert not dest.exists()
    text=(ROOT/'check_arrival_value_program.py').read_text('utf-8')
    replacements=[
      ('arrival_value_program','paid_effect_program'),('arrival_value_choice','paid_effect_choice'),
      ('REALIZED_ARRIVAL_VALUE_CHOICE','PAID_EFFECT_COST_CONSISTENCY'),('ARRIVAL_VALUE','PAID_EFFECT'),
      ("'relaxed_arrival_regions.py',",''),
      ("for system in ('OBS','RIAL'):\n        first=saved['first'].get(system)","for alias in ('TJ-S','TJ-L'):\n        first=saved['first'].get(alias)"),
      ("task=first['task'];result=C.read(C.RUN/system/", "task=first['task'];system=task['system'];result=C.read(C.RUN/system/"),
      ('First original task/time changed selection of two saved actual responses per system', 'First original task/time changed selection of two saved actual responses per traffic layout'),
      ("support=S.nav.belief.Support()", "support=S.parent.age.AgeSupport(task['environment'])"),
      ("support.observe([x[:27] for x in inputs(raw,prior)],int(prior['t']))\n                    support.advance_delivered(list(map(int,delivered(system,prior)['env_actions'])))", "support.observe([x[:raw['layout']['physical']] for x in inputs(raw,prior)],int(prior['t']))\n                    support.advance(list(map(int,delivered(system,prior)['env_actions'])),int(prior['t']))"),
      ("setattr(p,S.nav.MEMORY,support)","history_before=copy.deepcopy(support);setattr(p,S.parent.MEMORY,support)"),
      ("expected=copy.deepcopy(support);expected.observe([x[:27] for x in inputs(raw,old)],t)\n                expected.advance_delivered([int(actions[a][0]) for a in p.agents])\n                assert equal(getattr(p,S.nav.MEMORY).mask,expected.mask) and getattr(p,S.nav.MEMORY).next_t==t+1", "expected=copy.deepcopy(history_before);expected.observe([x[:raw['layout']['physical']] for x in inputs(raw,old)],t)\n                expected.advance([int(actions[a][0]) for a in p.agents],t)\n                assert getattr(p,S.parent.MEMORY).supports==expected.supports and getattr(p,S.parent.MEMORY).next_t==t+1 and not getattr(p,S.parent.MEMORY).observed"),
    ]
    for old,new in replacements:
        assert old in text,old;text=text.replace(old,new)
    text=text.replace('Predeclared first changed Nav inputs','Predeclared first changed actual traffic inputs')
    text=text.replace("status='PREDECLARED_FIRST_ACTUAL_SELECTION_CHANGE_EACH_SYSTEM'","status='PREDECLARED_FIRST_ACTUAL_SELECTION_CHANGE_EACH_TRAFFIC_LAYOUT'")
    text=text.replace("'test_paid_effect_program.py','check_paid_effect_program.py')","'test_paid_effect_program.py','check_paid_effect_program.py')")
    assert 'S.nav' not in text and 'arrival_value' not in text
    ast.parse(text);dest.write_text(text,encoding='utf-8');print(dest.name,flush=True)
if __name__=='__main__':main()
